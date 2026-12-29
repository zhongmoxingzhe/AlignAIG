import os
import os.path as osp
import random
from typing import Any, Dict, List
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.utils import degree


def select_structured_mask(
    num_nodes: int,
    total_degree: torch.Tensor,
    key_node_mask: torch.Tensor,
    mask_ratio: float,
    degree_threshold: int = 4,
) -> torch.Tensor:
    """Protect key nodes and prioritize low-connectivity nodes up to mask_ratio."""
    mask = torch.zeros(num_nodes, dtype=torch.bool)
    if num_nodes == 0:
        return mask

    target_count = max(1, int(num_nodes * mask_ratio))
    remaining_idx = torch.where(~key_node_mask.bool())[0]
    if remaining_idx.numel() == 0:
        return mask

    if remaining_idx.numel() <= target_count:
        mask[remaining_idx] = True
        return mask

    low_deg_mask = total_degree[remaining_idx] <= degree_threshold
    low_deg_idx = remaining_idx[low_deg_mask]
    high_deg_idx = remaining_idx[~low_deg_mask]

    if low_deg_idx.numel() >= target_count:
        perm = torch.randperm(low_deg_idx.numel())[:target_count]
        selected = low_deg_idx[perm]
    else:
        needed = target_count - low_deg_idx.numel()
        perm = torch.randperm(high_deg_idx.numel())[:needed]
        selected = torch.cat([low_deg_idx, high_deg_idx[perm]])

    mask[selected] = True
    return mask


def _expand_not_edges(g) -> tuple:
    edge_index = g.edge_index
    if edge_index.dim() != 2 or edge_index.shape[0] != 2:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    if hasattr(g, "node_type"):
        node_type = g.node_type.view(-1, 1) if g.node_type.dim() == 1 else g.node_type[:, :1].view(-1, 1)
    else:
        num_nodes = g.x.shape[0] if hasattr(g, "x") else 0
        node_type = torch.zeros((num_nodes, 1), dtype=torch.long)

    num_nodes = node_type.shape[0]
    num_edges = edge_index.shape[1]

    if hasattr(g, "edge_type") and num_edges > 0 and g.edge_type.numel() > 0:
        edge_type = g.edge_type.reshape(-1)
        inv_mask = torch.zeros(num_edges, dtype=torch.bool)
        usable = min(num_edges, edge_type.numel())
        inv_mask[:usable] = edge_type[:usable] == 1
    else:
        inv_mask = torch.zeros(num_edges, dtype=torch.bool)

    inv_edges = edge_index[:, inv_mask]
    keep_edges = edge_index[:, ~inv_mask]
    num_inv = int(inv_mask.sum().item())

    if num_inv > 0:
        new_ids = num_nodes + torch.arange(num_inv, dtype=torch.long)
        u_new = torch.stack([inv_edges[0], new_ids], dim=0)
        v_new = torch.stack([new_ids, inv_edges[1]], dim=0)
        new_edges = torch.cat([keep_edges, u_new, v_new], dim=1)
        inv_nodes = torch.full((num_inv, 1), 3, dtype=torch.long)
        node_type = torch.cat([node_type, inv_nodes], dim=0)
    else:
        new_edges = keep_edges

    key_mask = None
    if hasattr(g, "key_node_mask") or hasattr(g, "key_node_mask_qor"):
        raw_km = getattr(g, "key_node_mask", None)
        if raw_km is None:
            raw_km = getattr(g, "key_node_mask_qor")
        raw_km = raw_km.view(-1).bool()
        if raw_km.numel() >= num_nodes:
            pad_inv = torch.zeros(num_inv, dtype=torch.bool)
            key_mask = torch.cat([raw_km[:num_nodes], pad_inv], dim=0)

    out = {"input_nodes": node_type, "input_edges": new_edges}
    if key_mask is not None:
        out["key_node_mask"] = key_mask
    return out


class CustomDataCollator:
    def __init__(
        self,
        mgm_mask_ratio: float = 0.3,
        align_mask_ratio: float = 0.7,
        cross_hidden_size: int = 3584,
        degree_threshold: int = 4,
        num_classes: int = 4,
    ):
        self.mgm_mask_ratio = mgm_mask_ratio
        self.align_mask_ratio = align_mask_ratio
        self.cross_hidden_size = cross_hidden_size
        self.degree_threshold = degree_threshold
        self.num_classes = num_classes

    def _collate_branch(self, graphs: List[dict], mask_ratio: float, prefix: str = "") -> Dict[str, torch.Tensor]:
        bsz = len(graphs)
        max_n = max((g["input_nodes"].shape[0] for g in graphs if "input_nodes" in g), default=0)
        max_e = max((g["input_edges"].shape[-1] for g in graphs if "input_edges" in g), default=0)

        nodes_t = torch.zeros((bsz, max_n), dtype=torch.long)
        edges_t = torch.full((bsz, 2, max_e), -1, dtype=torch.long)
        mask_t = torch.zeros((bsz, max_n), dtype=torch.bool)
        pad_t = torch.zeros((bsz, max_n), dtype=torch.bool)
        label_t = torch.zeros((bsz, max_n), dtype=torch.long)
        in_deg_t = torch.zeros((bsz, max_n), dtype=torch.long)
        out_deg_t = torch.zeros((bsz, max_n), dtype=torch.long)
        key_t = torch.zeros((bsz, max_n), dtype=torch.bool)

        for idx, g in enumerate(graphs):
            raw_nodes = g.get("input_nodes", torch.tensor([], dtype=torch.long)).view(-1)
            n = raw_nodes.numel()
            if n == 0:
                continue

            ei = g.get("input_edges", torch.empty((2, 0), dtype=torch.long))
            e = ei.shape[1] if ei.dim() == 2 and ei.shape[0] == 2 else 0
            if e > 0:
                edges_t[idx, 0, :e] = ei[0, :e].clamp(0, n - 1)
                edges_t[idx, 1, :e] = ei[1, :e].clamp(0, n - 1)
                out_deg = degree(edges_t[idx, 0, :e], num_nodes=n).long()
                in_deg = degree(edges_t[idx, 1, :e], num_nodes=n).long()
            else:
                in_deg = torch.zeros(n, dtype=torch.long)
                out_deg = torch.zeros(n, dtype=torch.long)

            safe_types = raw_nodes.clamp(0, self.num_classes - 1)
            nodes_t[idx, :n] = safe_types + 1  # shift by 1 for padding_idx=0
            pad_t[idx, :n] = True
            label_t[idx, :n] = safe_types
            in_deg_t[idx, :n] = in_deg
            out_deg_t[idx, :n] = out_deg

            km = g.get("key_node_mask", torch.zeros(n, dtype=torch.bool)).view(-1).bool()
            if km.numel() != n:
                km = torch.zeros(n, dtype=torch.bool)
            key_t[idx, :n] = km

            mask_t[idx, :n] = select_structured_mask(
                n, in_deg + out_deg, km, mask_ratio, self.degree_threshold
            )

        if prefix:
            return {
                f"input_{prefix}_nodes": nodes_t,
                f"input_{prefix}_edges": edges_t,
                f"{prefix}_node_mask": mask_t,
                f"{prefix}_padding_mask": pad_t,
                f"{prefix}_labels": label_t,
            }
        return {
            "input_nodes": nodes_t,
            "input_edges": edges_t,
            "node_mask": mask_t,
            "padding_mask": pad_t,
            "input_indegree": in_deg_t,
            "input_outdegree": out_deg_t,
            "labels": label_t,
            "key_node_mask": key_t,
        }

    def __call__(self, inputs) -> Dict[str, Any]:
        graphs = [x[0] for x in inputs]
        vgraphs = [x[1] for x in inputs]

        batch = self._collate_branch(graphs, self.mgm_mask_ratio)
        vg_batch = self._collate_branch(vgraphs, self.align_mask_ratio, prefix="vg")
        batch.update(vg_batch)

        verilogs = torch.zeros((len(vgraphs), self.cross_hidden_size), dtype=torch.float)
        for idx, vg in enumerate(vgraphs):
            vec = vg.get("input_verilogs", None)
            if vec is not None and vec.numel() == self.cross_hidden_size:
                verilogs[idx] = vec.view(-1)
        batch["input_vg_verilogs"] = verilogs
        return batch


class CustomDataset(Dataset):
    def __init__(self, datasets: List[Dataset]):
        self.ds_mgm, self.ds_vg = datasets[0], datasets[1]
        self.total_len = max(len(self.ds_mgm), len(self.ds_vg))

    def __len__(self) -> int:
        return self.total_len

    def __getitem__(self, item: int):
        mgm = self.ds_mgm[item if item < len(self.ds_mgm) else random.randint(0, len(self.ds_mgm) - 1)]
        vg = self.ds_vg[item if item < len(self.ds_vg) else random.randint(0, len(self.ds_vg) - 1)]
        return mgm, vg


class GraphDataset(Dataset):
    """Unlabeled AIG dataset for MGM pretraining."""

    def __init__(self, root_path: str, data_path: str):
        self.root_path = root_path
        df = pd.read_csv(data_path)
        self.files = []
        for fname in df["fileName"].tolist():
            archive = osp.join(root_path, fname)
            inner = osp.basename(osp.splitext(archive)[0])
            if not osp.exists(archive):
                continue
            try:
                with ZipFile(archive) as zf:
                    if inner in zf.namelist():
                        self.files.append(fname)
            except Exception:
                continue

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        archive = osp.join(self.root_path, self.files[idx])
        inner = osp.basename(osp.splitext(archive)[0])
        with ZipFile(archive) as zf:
            with zf.open(inner) as f:
                g = torch.load(f, map_location="cpu")
        return _expand_not_edges(g)


class VerilogGraphDataset(Dataset):
    """Paired Verilog-AIG dataset for cross-modal alignment pretraining."""

    def __init__(self, pyg_path: str, verilog_path: str, cross_hidden_size: int = 3584):
        self.pyg_path = pyg_path
        self.cross_hidden_size = cross_hidden_size
        self.verilog_dict = np.load(verilog_path, allow_pickle=True).item() if osp.exists(verilog_path) else {}
        self.designs = []
        for fname in sorted(os.listdir(pyg_path)):
            if not fname.endswith(".pt"):
                continue
            design = fname[:-3]
            base = design.split("_eq")[0]
            if base in self.verilog_dict or design in self.verilog_dict:
                self.designs.append(design)

    def __len__(self) -> int:
        return len(self.designs)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        design = self.designs[idx]
        g = torch.load(osp.join(self.pyg_path, f"{design}.pt"), map_location="cpu")
        sample = _expand_not_edges(g)

        key = design if design in self.verilog_dict else design.split("_eq")[0]
        raw_vec = self.verilog_dict.get(key, None)
        vec = torch.zeros(self.cross_hidden_size, dtype=torch.float)
        if raw_vec is not None and np.size(raw_vec) > 0:
            t = torch.as_tensor(raw_vec, dtype=torch.float).view(-1)
            n = min(t.numel(), self.cross_hidden_size)
            vec[:n] = t[:n]
        sample["input_verilogs"] = vec
        return sample

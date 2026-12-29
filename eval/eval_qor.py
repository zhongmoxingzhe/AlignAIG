import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import ndcg_score
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alignaig import AlignAIGConfig, AlignAIGModel


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class QoRRegressionHead(nn.Module):
    def __init__(self, emb_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def find_pt_file(subdir: str, seq_id: int):
    for name in (f"seq_{seq_id}.pt", f"seq_{seq_id:03d}.pt", f"seq_{seq_id:04d}.pt", f"seq_{seq_id:05d}.pt"):
        p = os.path.join(subdir, name)
        if os.path.exists(p):
            return p
    return None


def load_qor_samples(root_dir: str):
    samples = []
    for circuit in sorted(os.listdir(root_dir)):
        cdir = os.path.join(root_dir, circuit)
        csv_path = os.path.join(cdir, "qor_summary.csv")
        if not os.path.isdir(cdir) or not os.path.exists(csv_path):
            continue
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            gid = str(row.get("graph_id", ""))
            m = re.search(r"seq_(\d+)", gid)
            if not m:
                continue
            pt_path = find_pt_file(cdir, int(m.group(1)))
            if pt_path is None:
                continue
            target = None
            for col in ("post_mapping_gate_count", "optimized_gate_count", "optimized_gate", "gate_count"):
                if col in row and pd.notna(row[col]):
                    target = float(row[col])
                    break
            if target is not None:
                samples.append((circuit, pt_path, target))
    return samples


@torch.no_grad()
def extract_embeddings(model: AlignAIGModel, samples, device: torch.device, num_classes: int):
    circuits, embs, targets = [], [], []
    for circuit, pt_path, target in samples:
        data = torch.load(pt_path, map_location="cpu")
        nodes = data.x.long().view(-1).clamp(0, num_classes - 1) + 1
        input_nodes = nodes.unsqueeze(0).to(device)
        input_edges = data.edge_index.long().unsqueeze(0).to(device)
        padding_mask = torch.ones((1, nodes.numel()), dtype=torch.bool, device=device)
        node_emb = model.encode(input_nodes, input_edges, padding_mask).squeeze(0)
        circuits.append(circuit)
        embs.append(node_emb.mean(dim=0).cpu())
        targets.append(target)
    return np.array(circuits), torch.stack(embs), np.array(targets, dtype=np.float32)


def standardize_within_circuit(circuits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    normed = np.zeros_like(targets, dtype=np.float32)
    for c in np.unique(circuits):
        m = circuits == c
        vals = targets[m]
        std = vals.std()
        normed[m] = (vals - vals.mean()) / (std + 1e-8)
    return normed


def compute_qor_metrics(y_true: np.ndarray, y_pred: np.ndarray, circuits: np.ndarray):
    ndcg_res = {3: [], 5: []}
    comm_res = {3: [], 5: [], 10: []}

    for c in np.unique(circuits):
        m = circuits == c
        yt, yp = y_true[m], y_pred[m]
        if len(yt) < 10:
            continue

        c_min, c_max = yt.min(), yt.max()
        if c_max - c_min < 1e-12:
            for k in ndcg_res:
                ndcg_res[k].append(0.0)
        else:
            rel = (c_max - yt) / (c_max - c_min + 1e-8)
            for k in ndcg_res:
                ndcg_res[k].append(float(ndcg_score([rel], [-yp], k=k)))

        n = len(yt)
        for k in comm_res:
            cnt = max(1, int(n * k / 100))
            true_top = set(np.argsort(yt)[:cnt])
            pred_top = set(np.argsort(yp)[:cnt])
            comm_res[k].append(len(true_top & pred_top) / cnt)

    return (
        {f"NDCG@{k}": float(np.mean(v)) for k, v in ndcg_res.items()},
        {f"Top-{k}%": float(np.mean(v)) for k, v in comm_res.items()},
    )


def evaluate(args) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = AlignAIGConfig.from_pretrained(args.pretrained)
    model = AlignAIGModel.from_pretrained(args.pretrained, config=config).to(device)
    model.eval()

    train_samples = load_qor_samples(args.train_root)
    test_samples = load_qor_samples(args.test_root)

    tr_circ, tr_emb, tr_y = extract_embeddings(model, train_samples, device, config.num_classes)
    te_circ, te_emb, te_y = extract_embeddings(model, test_samples, device, config.num_classes)

    tr_y_norm = torch.tensor(standardize_within_circuit(tr_circ, tr_y), dtype=torch.float32)

    head = QoRRegressionHead(config.hidden_size).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=args.lr)
    loader = DataLoader(TensorDataset(tr_emb, tr_y_norm), batch_size=args.batch_size, shuffle=True)

    head.train()
    for _ in range(args.epochs):
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            loss = nn.functional.mse_loss(head(bx), by)
            opt.zero_grad()
            loss.backward()
            opt.step()

    head.eval()
    with torch.no_grad():
        preds = head(te_emb.to(device)).cpu().numpy()

    ndcg, comm = compute_qor_metrics(te_y, preds, te_circ)
    print("NDCG:", {k: round(v, 4) for k, v in ndcg.items()})
    print("Commonality:", {k: round(v, 4) for k, v in comm.items()})


def parse_args():
    parser = argparse.ArgumentParser(description="AlignAIG QoR-oriented ranking evaluation")
    parser.add_argument("--pretrained", required=True, help="Path to pretrained AlignAIG directory")
    parser.add_argument("--train_root", required=True, help="Disjoint training QoR dataset directory")
    parser.add_argument("--test_root", required=True, help="Test QoR dataset directory")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())

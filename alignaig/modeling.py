import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import DeepGCNLayer, GENConv
from torch_geometric.utils import dense_to_sparse, remove_self_loops
from transformers.modeling_outputs import ModelOutput
from transformers.modeling_utils import PreTrainedModel

from .configuration import AlignAIGConfig


@dataclass
class AlignAIGOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    node_loss: Optional[torch.FloatTensor] = None
    vg_node_loss: Optional[torch.FloatTensor] = None
    degree_loss: Optional[torch.FloatTensor] = None
    rank_loss: Optional[torch.FloatTensor] = None
    indegree_loss: Optional[torch.FloatTensor] = None
    outdegree_loss: Optional[torch.FloatTensor] = None


class AlignAIGFeature(nn.Module):
    def __init__(self, config: AlignAIGConfig):
        super().__init__()
        self.node_token_emb = nn.Embedding(
            config.num_classes + 1, config.hidden_size, padding_idx=0
        )

    def forward(self, input_nodes: torch.Tensor) -> torch.Tensor:
        return self.node_token_emb(input_nodes)


class AIGMLP(nn.Module):
    def __init__(self, hidden_size: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(self.dropout(x))))


class SAEEncoder(nn.Module):
    """Local GENConv encoder with masked global-context injection."""

    def __init__(self, config: AlignAIGConfig):
        super().__init__()
        dim = config.hidden_size
        self.layers = nn.ModuleList(
            [
                GENConv(
                    in_channels=dim,
                    out_channels=dim,
                    aggr="softmax",
                    t=1.0,
                    learn_t=True,
                    num_layers=2,
                    norm="layer",
                )
                for _ in range(config.num_graph_layers)
            ]
        )
        self.dropout = nn.Dropout(p=config.dropout)
        self.global_proj = nn.Linear(dim, dim)
        self.sae_lambda = config.sae_lambda

    def _extract_edges(self, edge_batch: torch.Tensor, num_nodes: int) -> torch.Tensor:
        if edge_batch.dim() == 2 and edge_batch.size(0) == edge_batch.size(1) and edge_batch.size(0) != 2:
            edge_batch, _ = dense_to_sparse(edge_batch)
            edge_batch, _ = remove_self_loops(edge_batch)
            return edge_batch
        if edge_batch.dim() == 2 and edge_batch.size(0) == 2:
            valid = (
                (edge_batch[0] >= 0)
                & (edge_batch[0] < num_nodes)
                & (edge_batch[1] >= 0)
                & (edge_batch[1] < num_nodes)
            )
            return edge_batch[:, valid]
        raise ValueError(f"Expected edge_index of shape [2, E], got {tuple(edge_batch.shape)}")

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz = x.size(0)
        local_outputs = []
        for b in range(bsz):
            xb = x[b]
            n_valid = int(padding_mask[b].sum().item()) if padding_mask is not None else xb.size(0)
            eb = self._extract_edges(edge_index[b], max(n_valid, 1))
            hb = xb
            for layer in self.layers:
                hb = self.dropout(F.relu(layer(hb, eb)))
            if padding_mask is not None:
                hb = hb * padding_mask[b].unsqueeze(-1).to(hb.dtype)
            local_outputs.append(hb.unsqueeze(0))

        h_local = torch.cat(local_outputs, dim=0)
        if padding_mask is not None:
            mask = padding_mask.unsqueeze(-1).to(h_local.dtype)
            denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            g = (h_local * mask).sum(dim=1, keepdim=True) / denom
        else:
            g = h_local.mean(dim=1, keepdim=True)
            mask = None

        h_fused = h_local + self.sae_lambda * F.relu(self.global_proj(g))
        if mask is not None:
            h_fused = h_fused * mask
        return h_fused


class AIGDecoderBlock(nn.Module):
    def __init__(self, config: AlignAIGConfig):
        super().__init__()
        dim = config.hidden_size
        conv = GENConv(dim, dim, aggr="softmax", t=1.0, learn_t=True, num_layers=2, norm="layer")
        norm = nn.LayerNorm(dim, elementwise_affine=True)
        self.layer = DeepGCNLayer(conv, norm, block="res+", dropout=0.0)

    def forward(
        self,
        input_nodes: torch.Tensor,
        input_edges: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out = []
        for i in range(input_nodes.size(0)):
            n_valid = int(padding_mask[i].sum().item()) if padding_mask is not None else input_nodes[i].size(0)
            ei = input_edges[i]
            valid = (ei[0] >= 0) & (ei[0] < max(n_valid, 1)) & (ei[1] >= 0) & (ei[1] < max(n_valid, 1))
            out.append(self.layer(input_nodes[i], ei[:, valid]).unsqueeze(0))
        rep = torch.cat(out, dim=0)
        if padding_mask is not None:
            rep = rep * padding_mask.unsqueeze(-1).to(rep.dtype)
        return rep


class CMADCrossAttention(nn.Module):
    """Cross-modal attention from AIG queries to a circuit-level Verilog vector."""

    def __init__(self, config: AlignAIGConfig):
        super().__init__()
        assert config.hidden_size % config.cross_num_heads == 0
        self.d_model = config.hidden_size
        self.num_heads = config.cross_num_heads
        self.head_dim = config.hidden_size // config.cross_num_heads
        self.attn_floor = config.attn_floor

        self.linear_q = nn.Linear(config.hidden_size, config.hidden_size)
        self.linear_k = nn.Linear(config.cross_hidden_size, config.hidden_size)
        self.linear_v = nn.Linear(config.cross_hidden_size, config.hidden_size)
        self.linear_out = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(
        self,
        g_emb: torch.Tensor,
        v_emb: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, n_nodes, _ = g_emb.shape
        if v_emb.dim() == 2:
            v_emb = v_emb.unsqueeze(1)

        q = self.linear_q(g_emb).view(bsz, n_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.linear_k(v_emb).view(bsz, 1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.linear_v(v_emb).view(bsz, 1, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B, H, N, 1]
        if padding_mask is not None:
            valid = padding_mask.bool().unsqueeze(1).unsqueeze(-1)
            scores = scores.masked_fill(~valid, float("-inf"))

        # Normalize over valid AIG nodes and apply the floor to prevent dilution on large graphs.
        attn = F.softmax(scores, dim=-2)
        alpha = torch.clamp(attn, min=self.attn_floor)
        if padding_mask is not None:
            alpha = alpha * valid.to(alpha.dtype)

        weighted = (alpha * v).transpose(1, 2).contiguous().view(bsz, n_nodes, self.d_model)
        return self.linear_out(weighted)


class CMADBlock(nn.Module):
    def __init__(self, config: AlignAIGConfig):
        super().__init__()
        self.attn = CMADCrossAttention(config)
        self.mlp = AIGMLP(config.hidden_size, dropout=config.dropout)
        self.attn_norm = nn.LayerNorm(config.hidden_size, elementwise_affine=True)
        self.mlp_norm = nn.LayerNorm(config.hidden_size, elementwise_affine=True)

    def forward(
        self,
        input_nodes: torch.Tensor,
        input_verilogs: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.attn_norm(input_nodes + self.attn(input_nodes, input_verilogs, padding_mask))
        h = self.mlp_norm(h + self.mlp(h))
        if padding_mask is not None:
            h = h * padding_mask.unsqueeze(-1).to(h.dtype)
        return h


class CMADDecoder(nn.Module):
    def __init__(self, config: AlignAIGConfig):
        super().__init__()
        self.layers = nn.ModuleList(
            [CMADBlock(config) for _ in range(config.num_cross_decoder_layers)]
        )

    def forward(
        self,
        input_nodes: torch.Tensor,
        input_verilogs: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = input_nodes
        for layer in self.layers:
            h = layer(h, input_verilogs, padding_mask)
        return h


class DegreeHead(nn.Module):
    def __init__(self, hidden_size: int, dropout: float = 0.1):
        super().__init__()
        self.mlp = AIGMLP(hidden_size, dropout=dropout)
        self.proj = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.mlp(x)).squeeze(-1)


class AlignAIGPreTrainedModel(PreTrainedModel):
    config_class = AlignAIGConfig

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm)):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)


def pairwise_ranking_loss(
    scores: torch.Tensor,
    key_mask: torch.Tensor,
    padding_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    valid = padding_mask.bool() if padding_mask is not None else torch.ones_like(scores, dtype=torch.bool)
    k_mask = key_mask.bool() & valid
    u_mask = (~key_mask.bool()) & valid

    losses = []
    for b in range(scores.size(0)):
        ks = scores[b][k_mask[b]]
        us = scores[b][u_mask[b]]
        if ks.numel() == 0 or us.numel() == 0:
            continue
        diff = ks.unsqueeze(1) - us.unsqueeze(0)
        losses.append(F.relu(1.0 - diff).mean())
    if not losses:
        return scores.new_zeros(())
    return torch.stack(losses).mean()


class AlignAIGModel(AlignAIGPreTrainedModel):
    def __init__(self, config: AlignAIGConfig):
        super().__init__(config)
        self.config = config
        self.token_emb = AlignAIGFeature(config)
        self.graph_encoder = SAEEncoder(config)
        self.graph_decoder = AIGDecoderBlock(config)
        self.cmad_decoder = CMADDecoder(config)

        self.mask_token = nn.Embedding(1, config.hidden_size)
        self.vg_mask_token = nn.Embedding(1, config.hidden_size)

        self.node_pred_head = nn.Linear(config.hidden_size, config.num_classes)
        self.vg_node_pred_head = nn.Linear(config.hidden_size, config.num_classes)
        self.indegree_head = DegreeHead(config.hidden_size, dropout=config.dropout)
        self.outdegree_head = DegreeHead(config.hidden_size, dropout=config.dropout)
        self.rank_head = nn.Linear(config.hidden_size, 1)

        self.post_init()

    def encode(
        self,
        input_nodes: torch.Tensor,
        input_edges: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode AIG nodes using the SAE encoder (CMAD is unused at inference)."""
        x = self.token_emb(input_nodes)
        return self.graph_encoder(x, input_edges, padding_mask)

    def forward(
        self,
        input_nodes: torch.Tensor,
        input_edges: torch.Tensor,
        node_mask: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        input_vg_nodes: Optional[torch.Tensor] = None,
        input_vg_edges: Optional[torch.Tensor] = None,
        input_vg_verilogs: Optional[torch.Tensor] = None,
        vg_node_mask: Optional[torch.Tensor] = None,
        vg_padding_mask: Optional[torch.Tensor] = None,
        input_indegree: Optional[torch.Tensor] = None,
        input_outdegree: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        vg_labels: Optional[torch.Tensor] = None,
        key_node_mask: Optional[torch.Tensor] = None,
        return_dict: Optional[bool] = None,
        **unused,
    ) -> AlignAIGOutput:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # 1. Encode unmasked AIG with SAE for MGM and ranking supervision.
        node_emb = self.token_emb(input_nodes)
        sae_rep = self.graph_encoder(node_emb, input_edges, padding_mask)

        node_loss = sae_rep.new_zeros(())
        degree_loss = sae_rep.new_zeros(())
        indegree_loss = sae_rep.new_zeros(())
        outdegree_loss = sae_rep.new_zeros(())
        rank_loss = sae_rep.new_zeros(())
        vg_node_loss = sae_rep.new_zeros(())

        # 2. MGM latent masking and reconstruction.
        if node_mask is not None and labels is not None:
            masked_rep = sae_rep.clone()
            mask_bool = node_mask.bool()
            if mask_bool.any():
                idx_b, idx_n = torch.where(mask_bool)
                masked_rep[idx_b, idx_n] = self.mask_token.weight[0]
            dec_rep = self.graph_decoder(masked_rep, input_edges, padding_mask)

            if mask_bool.any():
                node_logits = self.node_pred_head(dec_rep)
                node_target = torch.where(mask_bool, labels.long(), torch.full_like(labels.long(), -100))
                node_loss = F.cross_entropy(
                    node_logits.view(-1, self.config.num_classes),
                    node_target.view(-1),
                    ignore_index=-100,
                )

            if input_indegree is not None and input_outdegree is not None:
                valid = padding_mask.bool() if padding_mask is not None else torch.ones_like(mask_bool)
                if valid.any():
                    in_pred = self.indegree_head(dec_rep)[valid]
                    out_pred = self.outdegree_head(dec_rep)[valid]
                    indegree_loss = F.huber_loss(in_pred, input_indegree[valid].float(), delta=1.0)
                    outdegree_loss = F.huber_loss(out_pred, input_outdegree[valid].float(), delta=1.0)
                    degree_loss = self.config.degree_loss_weight * (indegree_loss + outdegree_loss)

        # 3. Topology-based node-priority ranking loss on unmasked SAE features.
        if key_node_mask is not None and labels is not None:
            priority_scores = self.rank_head(sae_rep).squeeze(-1)
            rank_loss = self.config.rank_loss_weight * pairwise_ranking_loss(
                priority_scores, key_node_mask, padding_mask
            )

        # 4. VGA branch via CMAD pretraining decoder.
        if (
            input_vg_nodes is not None
            and input_vg_nodes.numel() > 0
            and input_vg_edges is not None
            and input_vg_verilogs is not None
            and vg_node_mask is not None
            and vg_labels is not None
        ):
            vg_emb = self.token_emb(input_vg_nodes).clone()
            vg_mask_bool = vg_node_mask.bool()
            if vg_mask_bool.any():
                vg_b, vg_n = torch.where(vg_mask_bool)
                vg_emb[vg_b, vg_n] = self.vg_mask_token.weight[0]
                enc_vg = self.graph_encoder(vg_emb, input_vg_edges, vg_padding_mask)
                dec_vg = self.cmad_decoder(enc_vg, input_vg_verilogs, vg_padding_mask)
                vg_logits = self.vg_node_pred_head(dec_vg)
                vg_target = torch.where(vg_mask_bool, vg_labels.long(), torch.full_like(vg_labels.long(), -100))
                vg_node_loss = F.cross_entropy(
                    vg_logits.view(-1, self.config.num_classes),
                    vg_target.view(-1),
                    ignore_index=-100,
                )

        loss = None
        if labels is not None or vg_labels is not None:
            loss = node_loss + vg_node_loss + degree_loss + rank_loss

        if not return_dict:
            return (loss, node_loss, vg_node_loss, degree_loss, rank_loss, indegree_loss, outdegree_loss)

        return AlignAIGOutput(
            loss=loss,
            node_loss=node_loss,
            vg_node_loss=vg_node_loss,
            degree_loss=degree_loss,
            rank_loss=rank_loss,
            indegree_loss=indegree_loss,
            outdegree_loss=outdegree_loss,
        )

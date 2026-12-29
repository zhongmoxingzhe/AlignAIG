import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, roc_curve
from torch_geometric.data import Data

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alignaig import AlignAIGConfig, AlignAIGModel


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_pairs(pairs_csv: str, graphs_dir: str):
    pairs = []
    with open(pairs_csv, "r", encoding="utf-8") as f:
        _ = f.readline()
        for line in f:
            parts = line.strip().split(",")
            if len(parts) != 3:
                continue
            a, b, label = parts[0], parts[1], int(parts[2])
            if os.path.exists(os.path.join(graphs_dir, f"{a}.pt")) and os.path.exists(
                os.path.join(graphs_dir, f"{b}.pt")
            ):
                pairs.append((a, b, label))
    return pairs


@torch.no_grad()
def encode_graph(model: AlignAIGModel, data: Data, device: torch.device, num_classes: int = 4) -> torch.Tensor:
    nodes = data.x.long().view(-1).clamp(0, num_classes - 1) + 1
    input_nodes = nodes.unsqueeze(0).to(device)
    input_edges = data.edge_index.long().unsqueeze(0).to(device)
    padding_mask = torch.ones((1, nodes.numel()), dtype=torch.bool, device=device)
    node_emb = model.encode(input_nodes, input_edges, padding_mask).squeeze(0)
    return node_emb.mean(dim=0)


def find_optimal_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(labels, scores)
    return float(thresholds[np.argmax(tpr - fpr)])


def compute_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    preds = (scores >= threshold).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    auc = roc_auc_score(labels, scores) if len(np.unique(labels)) > 1 else 0.0
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1), "auc": float(auc)}


def evaluate(args) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = AlignAIGConfig.from_pretrained(args.pretrained)
    model = AlignAIGModel.from_pretrained(args.pretrained, config=config).to(device)
    model.eval()

    cache = {}

    def get_emb(graph_id: str) -> torch.Tensor:
        if graph_id not in cache:
            data = torch.load(os.path.join(args.graphs_dir, f"{graph_id}.pt"), map_location="cpu")
            cache[graph_id] = encode_graph(model, data, device, config.num_classes)
        return cache[graph_id]

    def score_pairs(pairs):
        scores, labels, prefixes = [], [], []
        for a, b, y in pairs:
            ea, eb = get_emb(a), get_emb(b)
            sim = F.cosine_similarity(ea.unsqueeze(0), eb.unsqueeze(0)).item()
            scores.append(sim)
            labels.append(y)
            prefixes.append(a.split("_")[0])
        return np.array(labels), np.array(scores), np.array(prefixes)

    all_pairs = load_pairs(args.pairs_csv, args.graphs_dir)
    if args.val_pairs_csv:
        val_pairs = load_pairs(args.val_pairs_csv, args.graphs_dir)
        test_pairs = all_pairs
    else:
        rng = np.random.RandomState(args.seed)
        idx = rng.permutation(len(all_pairs))
        split = max(1, int(len(all_pairs) * args.val_ratio))
        val_pairs = [all_pairs[i] for i in idx[:split]]
        test_pairs = [all_pairs[i] for i in idx[split:]]

    val_labels, val_scores, _ = score_pairs(val_pairs)
    theta_eq = find_optimal_threshold(val_labels, val_scores)

    test_labels, test_scores, test_prefixes = score_pairs(test_pairs)
    global_metrics = compute_metrics(test_labels, test_scores, theta_eq)
    print(f"Threshold={theta_eq:.4f} | Global: {global_metrics}")

    for prefix in sorted(np.unique(test_prefixes)):
        m = test_prefixes == prefix
        if len(np.unique(test_labels[m])) < 2:
            continue
        cm = compute_metrics(test_labels[m], test_scores[m], theta_eq)
        print(f"  {prefix}: P={cm['precision']:.3f}, R={cm['recall']:.3f}, F1={cm['f1']:.3f}, AUC={cm['auc']:.3f}")


def parse_args():
    parser = argparse.ArgumentParser(description="AlignAIG logic-equivalence evaluation")
    parser.add_argument("--pretrained", required=True, help="Path to pretrained AlignAIG directory")
    parser.add_argument("--graphs_dir", required=True, help="Directory of .pt AIG graphs")
    parser.add_argument("--pairs_csv", required=True, help="CSV with graph_a,graph_b,label")
    parser.add_argument("--val_pairs_csv", default=None, help="Optional held-out validation CSV")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())

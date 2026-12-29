# AlignAIG

Code implementation for **AlignAIG: Circuit Representation Learning with Global Context Injection, Topology-Guided Masking, and Verilog--AIG Alignment**.

## Structure

- `alignaig/configuration.py`: model hyperparameters (`AlignAIGConfig`).
- `alignaig/modeling.py`: `SAEEncoder` (GENConv + masked global context injection), `CMADDecoder` (cross-modal Verilog-AIG pretraining decoder), and `AlignAIGModel`.
- `data_helper.py`: AIG expansion, topology-guided masking (`CustomDataCollator`), and datasets (`GraphDataset`, `VerilogGraphDataset`).
- `custom_trainer.py` & `pretrain.py`: pretraining loop optimizing MGM, VGA, degree prediction, and node-priority ranking losses.
- `eval/eval_eq.py`: logic-equivalence evaluation using cosine similarity over frozen `SAEEncoder` embeddings.
- `eval/eval_qor.py`: QoR-oriented ranking evaluation using frozen `SAEEncoder` embeddings with a two-layer MLP regression head.

## Setup

```bash
pip install -r requirements.txt
```

## Pretraining

```bash
bash pretrain.sh
```

## Evaluation

Logic-equivalence identification:

```bash
python eval/eval_eq.py \
    --pretrained ./checkpoints/alignaig \
    --graphs_dir ./data/eq_graphs \
    --pairs_csv ./data/eq_pairs.csv
```

QoR-oriented ranking:

```bash
python eval/eval_qor.py \
    --pretrained ./checkpoints/alignaig \
    --train_root ./data/qor_train \
    --test_root ./data/qor_test
```

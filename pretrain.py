import warnings
from dataclasses import dataclass, field
from typing import Optional

import torch
import transformers
from transformers import TrainingArguments, set_seed

from alignaig import AlignAIGConfig, AlignAIGModel
from custom_trainer import CustomTrainer
from data_helper import CustomDataCollator, CustomDataset, GraphDataset, VerilogGraphDataset

warnings.filterwarnings("ignore")


@dataclass
class DataArguments:
    root_path: str = field(default="./data/openabcd")
    data_path: str = field(default="./data/openabcd/train.csv")
    pyg_path: str = field(default="./data/resyn27k_pt")
    verilog_path: str = field(default="./data/resyn27k_embeddings.npy")


@dataclass
class AlignAIGTrainingArguments(TrainingArguments):
    report_to: str = field(default="none")
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    lr_scheduler_type: str = field(default="cosine")


def train():
    parser = transformers.HfArgumentParser((DataArguments, AlignAIGTrainingArguments))
    data_args, training_args = parser.parse_args_into_dataclasses()

    mgm_dataset = GraphDataset(root_path=data_args.root_path, data_path=data_args.data_path)
    vg_dataset = VerilogGraphDataset(pyg_path=data_args.pyg_path, verilog_path=data_args.verilog_path)
    train_dataset = CustomDataset([mgm_dataset, vg_dataset])

    config = AlignAIGConfig(
        hidden_size=64,
        cross_hidden_size=3584,
        cross_num_heads=8,
        num_classes=4,
        num_graph_layers=3,
        num_cross_decoder_layers=2,
        sae_lambda=0.095,
        attn_floor=0.1,
        degree_threshold=4,
        degree_loss_weight=0.1,
        rank_loss_weight=0.3,
    )
    model = AlignAIGModel(config)

    no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]
    grouped_params = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": training_args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(grouped_params, lr=training_args.learning_rate)

    collator = CustomDataCollator(
        mgm_mask_ratio=0.3,
        align_mask_ratio=0.7,
        cross_hidden_size=config.cross_hidden_size,
        degree_threshold=config.degree_threshold,
        num_classes=config.num_classes,
    )

    trainer = CustomTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collator,
        optimizers=(optimizer, None),
        extra_losses=["node_loss", "vg_node_loss", "degree_loss", "rank_loss"],
    )
    trainer.train()
    model.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    set_seed(42)
    train()

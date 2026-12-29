from typing import List, Optional

import torch
from transformers import Trainer, TrainerCallback, TrainerControl, TrainerState, TrainingArguments


class AddExtraLossesToTrainerState(TrainerCallback):
    def __init__(self, extra_losses: List[str]):
        self.extra_losses = extra_losses

    def on_train_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        control.extra_losses = {k: torch.tensor(0.0, device=args.device) for k in self.extra_losses}
        return control


class CustomTrainer(Trainer):
    def __init__(self, extra_losses: Optional[List[str]] = None, **kwargs):
        self.extra_losses = extra_losses or []
        super().__init__(**kwargs)
        if self.extra_losses:
            self.add_callback(AddExtraLossesToTrainerState(self.extra_losses))

    def compute_loss(self, model, inputs, return_outputs=False):
        if hasattr(self.control, "extra_losses") and model.training:
            loss, outputs = super().compute_loss(model, inputs, return_outputs=True)
            for k in self.extra_losses:
                val = outputs.get(k) if isinstance(outputs, dict) else getattr(outputs, k, None)
                if val is not None:
                    if self.args.n_gpu > 1:
                        val = val.mean()
                    self.control.extra_losses[k] += val.detach() / self.args.gradient_accumulation_steps
            return (loss, outputs) if return_outputs else loss
        return super().compute_loss(model, inputs, return_outputs=return_outputs)

"""Direct Preference Optimization (DPO) objective and trainer."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


def sequence_log_probabilities(logits, input_ids, response_mask, attention_mask):
    """Sum autoregressive log probabilities over response targets only."""
    if logits.ndim != 3 or input_ids.ndim != 2:
        raise ValueError("logits and input_ids must have shapes (B,T,V) and (B,T).")
    if logits.shape[:2] != input_ids.shape or response_mask.shape != input_ids.shape or attention_mask.shape != input_ids.shape:
        raise ValueError("All sequence tensors must share batch and time dimensions.")
    target_ids = input_ids[:, 1:]
    target_mask = response_mask[:, 1:] & attention_mask[:, 1:]
    if torch.any(~target_mask.any(dim=1)):
        raise ValueError("Every sequence must contain at least one response target token.")
    token_logps = F.log_softmax(logits[:, :-1, :].float(), dim=-1).gather(
        -1, target_ids.unsqueeze(-1)
    ).squeeze(-1)
    return (token_logps * target_mask).sum(dim=1)


def dpo_loss(policy_chosen, policy_rejected, reference_chosen, reference_rejected,
             beta: float = 0.1, label_smoothing: float = 0.0):
    """Compute the standard DPO logistic objective and preference diagnostics."""
    if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive.")
    if isinstance(label_smoothing, bool) or not isinstance(label_smoothing, (int, float)) or not 0 <= label_smoothing < 0.5:
        raise ValueError("label_smoothing must be in [0, 0.5).")
    policy_logratio = policy_chosen - policy_rejected
    reference_logratio = reference_chosen - reference_rejected
    logits = beta * (policy_logratio - reference_logratio)
    losses = -(1 - label_smoothing) * F.logsigmoid(logits) - label_smoothing * F.logsigmoid(-logits)
    return losses.mean(), {
        "preference_accuracy": (logits > 0).float().mean(),
        "reward_margin": logits.detach().mean(),
        "dpo_logits": logits.detach(),
    }


class DPOTrainer:
    """Reference-model DPO trainer for paired chosen/rejected completions."""
    def __init__(self, policy_model, reference_model, optimizer, beta=0.1,
                 label_smoothing=0.0, max_grad_norm=1.0, scheduler=None, device=None):
        self.device = torch.device(device or next(policy_model.parameters()).device)
        self.policy = policy_model.to(self.device)
        self.reference = reference_model.to(self.device)
        self.reference.eval()
        for parameter in self.reference.parameters():
            parameter.requires_grad_(False)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.beta = beta
        self.label_smoothing = label_smoothing
        self.max_grad_norm = max_grad_norm
        if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be finite and positive.")

    def _logps(self, model, batch, side):
        ids = batch[f"{side}_input_ids"].to(self.device)
        attention = batch[f"{side}_attention_mask"].to(self.device)
        response = batch[f"{side}_response_mask"].to(self.device)
        output = model(input_ids=ids, attention_mask=attention)
        return sequence_log_probabilities(output["logits"], ids, response, attention)

    def _loss(self, batch):
        policy_chosen = self._logps(self.policy, batch, "chosen")
        policy_rejected = self._logps(self.policy, batch, "rejected")
        with torch.no_grad():
            reference_chosen = self._logps(self.reference, batch, "chosen")
            reference_rejected = self._logps(self.reference, batch, "rejected")
        loss, metrics = dpo_loss(
            policy_chosen, policy_rejected, reference_chosen, reference_rejected,
            self.beta, self.label_smoothing,
        )
        return loss, metrics

    def train_step(self, batch):
        self.policy.train()
        self.optimizer.zero_grad(set_to_none=True)
        loss, metrics = self._loss(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError("DPO loss is non-finite.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        return {"loss": float(loss.detach().item()),
                "preference_accuracy": float(metrics["preference_accuracy"].item()),
                "reward_margin": float(metrics["reward_margin"].item())}

    @torch.no_grad()
    def evaluate(self, dataloader):
        was_training = self.policy.training
        self.policy.eval()
        total_loss, total_accuracy, total_margin, batches = 0.0, 0.0, 0.0, 0
        try:
            for batch in dataloader:
                loss, metrics = self._loss(batch)
                total_loss += float(loss.item())
                total_accuracy += float(metrics["preference_accuracy"].item())
                total_margin += float(metrics["reward_margin"].item())
                batches += 1
        finally:
            self.policy.train(was_training)
        if not batches:
            raise ValueError("Preference evaluation dataloader is empty.")
        return {"loss": total_loss / batches,
                "preference_accuracy": total_accuracy / batches,
                "reward_margin": total_margin / batches}

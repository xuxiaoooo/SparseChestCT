"""Optional PyTorch training for DSD-Linear on frozen crop embeddings."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .scoring import DSDLinear


class DSDHead(nn.Module):
    """One scoring head with fixed, fold-specific normalization tensors."""

    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        self.dropout = nn.Dropout(0.4)
        self.response = nn.Linear(mean.numel(), 1)
        self.gate = nn.Linear(mean.numel(), 1)
        nn.init.zeros_(self.response.weight)
        nn.init.zeros_(self.response.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.ones_(self.gate.bias)
        self.intercept = nn.Parameter(torch.zeros(()))

    def forward(self, features):
        """Return the image logit, crop values and gate logits for one bag."""
        x = self.dropout((features - self.mean) / self.scale)
        logits = self.gate(x).squeeze(-1)
        signed = self.response(x).squeeze(-1).tanh()
        values = 9.0 * 2.0 * logits.sigmoid() * signed
        return self.intercept + values.mean(), values, logits

    def penalty(self, logits, marked):
        """Penalize projection weights and supervise gates on annotated bags."""
        loss = 4.0 * self.response.weight.square().sum()
        loss = loss + 2.0 * self.gate.weight.square().sum()
        if marked is not None:
            if marked.any():
                loss = loss + 0.15 * F.softplus(-logits[marked]).mean()
            if (~marked).any():
                loss = loss + 0.05 * F.softplus(logits[~marked]).mean()
        return loss


def fit_head(examinations, labels, marked=None, *, seed=0, epochs=16, device="cpu"):
    """Train one head and return it in evaluation mode.

    Supply at least two (crops, features) matrices and one binary label per
    examination. Optionally supply one boolean crop mask per examination,
    using None for each examination without annotations.
    """
    bags = [torch.as_tensor(x).detach() for x in examinations]
    n = len(bags)
    if n < 2 or epochs < 1:
        raise ValueError("training requires at least two bags and one epoch")
    if any(
        x.ndim != 2 or not x.numel() or x.shape[1] != bags[0].shape[1]
        for x in bags
    ):
        raise ValueError("expected nonempty bags with a common feature dimension")
    y = torch.as_tensor(labels, dtype=torch.float32, device=device).detach()
    if y.shape != (n,) or not ((y == 0) | (y == 1)).all():
        raise ValueError("expected one binary label per bag")
    masks = [None] * n if marked is None else list(marked)
    if len(masks) != n:
        raise ValueError("expected one mask or None per bag")
    for i, mask in enumerate(masks):
        if mask is not None:
            mask = torch.as_tensor(mask, device=device)
            if mask.dtype != torch.bool or mask.shape != (len(bags[i]),):
                raise ValueError("expected one boolean per crop")
            masks[i] = mask

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    means = torch.stack([x.float().mean(0) for x in bags])
    if not torch.isfinite(means).all():
        raise ValueError("embeddings must be finite")
    head = DSDHead(means.mean(0), means.std(0).clamp_min(1e-4)).to(device)
    positives = y.sum()
    pos_weight = (n - positives) / positives.clamp_min(1.0)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=0.02 * 1e-3
    )
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        for step, i in enumerate(rng.permutation(n), start=1):
            score, _, logits = head(bags[i].to(device=device, dtype=torch.float32))
            loss = F.binary_cross_entropy_with_logits(
                score, y[i], pos_weight=pos_weight
            )
            loss = loss + head.penalty(logits, masks[i])
            # The final partial group uses the same divisor as a full group.
            (loss / 8.0).backward()
            if step % 8 == 0 or step == n:
                nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        schedule.step()
    return head.eval()


def export_heads(heads):
    """Copy a nonempty sequence of trained heads into a NumPy scorer."""
    heads = list(heads)
    if not heads:
        raise ValueError("at least one head is required")

    def stack(select):
        return torch.stack([select(h).detach().cpu() for h in heads]).numpy()

    return DSDLinear(
        mean=stack(lambda h: h.mean),
        scale=stack(lambda h: h.scale),
        gate_weight=stack(lambda h: h.gate.weight[0]),
        gate_bias=stack(lambda h: h.gate.bias[0]),
        response_weight=stack(lambda h: h.response.weight[0]),
        response_bias=stack(lambda h: h.response.bias[0]),
        intercepts=stack(lambda h: h.intercept),
    )

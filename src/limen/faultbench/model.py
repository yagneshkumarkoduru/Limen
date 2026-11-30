"""From-scratch MLP intent classifier with a channel-mask input.

Input: per-channel features standardized with fit-set statistics, masked
channels zeroed, plus the C-bit mask itself. Training uses two exact
augmentations:

- gain: a per-channel log-gain ``N(0, 0.3^2)`` added to the two log-amplitude
  features (the other four features are gain invariant);
- channel masking: with probability 0.5 a sample masks each channel with
  probability 0.2 (at least one channel kept), so the same network can be
  queried with any subset of channels at test time.

Only PyTorch tensors, autograd and the optimizer are used; the network,
loss and training loop are written here.
"""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray

GAIN_SIGMA = 0.3
MASK_P_SAMPLE = 0.5
MASK_P_CHANNEL = 0.2
CLIP_Z = 8.0


class _MLP(torch.nn.Module):
    def __init__(self, d_in: int, n_cls: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.l1 = torch.nn.Linear(d_in, hidden)
        self.l2 = torch.nn.Linear(hidden, hidden)
        self.out = torch.nn.Linear(hidden, n_cls)
        self.drop = torch.nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(torch.nn.functional.gelu(self.l1(x)))
        h = self.drop(torch.nn.functional.gelu(self.l2(h)))
        return self.out(h)


class MaskedMLPClassifier:
    def __init__(self, n_channels: int, n_feat: int, n_classes: int, seed: int,
                 hidden: int = 256, dropout: float = 0.2) -> None:
        self.C, self.F, self.K = n_channels, n_feat, n_classes
        self.seed = seed
        torch.manual_seed(seed)
        self.net = _MLP(n_channels * n_feat + n_channels, n_classes, hidden, dropout)
        self.mu = np.zeros((n_channels, n_feat), np.float32)
        self.sd = np.ones((n_channels, n_feat), np.float32)

    # -- encoding ---------------------------------------------------------
    def _encode(self, feat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        z = (feat - torch.from_numpy(self.mu)) / torch.from_numpy(self.sd)
        z = torch.clamp(z, -CLIP_Z, CLIP_Z) * mask[:, :, None]
        return torch.cat([z.reshape(z.shape[0], -1), mask], dim=1)

    def _augment(self, feat: torch.Tensor, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        n = feat.shape[0]
        g = torch.randn(n, self.C, generator=gen) * GAIN_SIGMA
        feat = feat.clone()
        feat[:, :, 0] += g
        feat[:, :, 1] += g
        mask = torch.ones(n, self.C)
        pick = torch.rand(n, generator=gen) < MASK_P_SAMPLE
        drop = (torch.rand(n, self.C, generator=gen) < MASK_P_CHANNEL) & pick[:, None]
        all_dropped = drop.all(dim=1)
        if all_dropped.any():
            keep = torch.randint(0, self.C, (int(all_dropped.sum()),), generator=gen)
            drop[all_dropped.nonzero().ravel(), keep] = False
        mask[drop] = 0.0
        return feat, mask

    # -- training ---------------------------------------------------------
    def fit(self, feat: NDArray, label: NDArray, epochs: int = 20, batch: int = 512, lr: float = 2e-3) -> None:
        self.mu = feat.mean(axis=0).astype(np.float32)
        self.sd = (feat.std(axis=0) + 1e-6).astype(np.float32)
        X = torch.from_numpy(np.ascontiguousarray(feat, dtype=np.float32))
        y = torch.from_numpy(label.astype(np.int64))
        gen = torch.Generator().manual_seed(self.seed)
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)
        n = X.shape[0]
        steps = epochs * ((n + batch - 1) // batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
        self.net.train()
        for _ in range(epochs):
            perm = torch.randperm(n, generator=gen)
            for i in range(0, n, batch):
                idx = perm[i : i + batch]
                f, m = self._augment(X[idx], gen)
                loss = torch.nn.functional.cross_entropy(self.net(self._encode(f, m)), y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        self.net.eval()

    def finetune(self, feat: NDArray, label: NDArray, src_feat: NDArray, src_label: NDArray,
                 steps: int = 200, batch: int = 128, lr: float = 5e-4) -> "MaskedMLPClassifier":
        """Return a copy fine-tuned on target few-shot windows mixed 1:1 with source windows."""
        clone = MaskedMLPClassifier(self.C, self.F, self.K, self.seed)
        clone.net.load_state_dict(self.net.state_dict())
        clone.mu, clone.sd = self.mu.copy(), self.sd.copy()
        Xt = torch.from_numpy(np.ascontiguousarray(feat, dtype=np.float32))
        yt = torch.from_numpy(label.astype(np.int64))
        Xs = torch.from_numpy(np.ascontiguousarray(src_feat, dtype=np.float32))
        ys = torch.from_numpy(src_label.astype(np.int64))
        gen = torch.Generator().manual_seed(self.seed + 7919)
        opt = torch.optim.AdamW(clone.net.parameters(), lr=lr, weight_decay=1e-4)
        clone.net.train()
        for _ in range(steps):
            it = torch.randint(0, Xt.shape[0], (batch,), generator=gen)
            is_ = torch.randint(0, Xs.shape[0], (batch,), generator=gen)
            f = torch.cat([Xt[it], Xs[is_]])
            y = torch.cat([yt[it], ys[is_]])
            f, m = clone._augment(f, gen)
            loss = torch.nn.functional.cross_entropy(clone.net(clone._encode(f, m)), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        clone.net.eval()
        return clone

    # -- inference --------------------------------------------------------
    @torch.no_grad()
    def predict_proba(self, feat: NDArray, mask: NDArray | None = None, batch: int = 8192) -> NDArray[np.float32]:
        shape = feat.shape[:-2]
        X = np.ascontiguousarray(feat.reshape(-1, self.C, self.F), dtype=np.float32)
        M = np.ones((X.shape[0], self.C), np.float32) if mask is None else np.ascontiguousarray(
            mask.reshape(-1, self.C), dtype=np.float32)
        out = np.empty((X.shape[0], self.K), np.float32)
        for i in range(0, X.shape[0], batch):
            logits = self.net(self._encode(torch.from_numpy(X[i : i + batch]), torch.from_numpy(M[i : i + batch])))
            out[i : i + batch] = torch.softmax(logits, dim=1).numpy()
        return out.reshape(*shape, self.K)

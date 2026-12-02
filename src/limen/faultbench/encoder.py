"""Cross-subject pretrained sEMG encoder with few-shot calibration (Limen-X).

Written from scratch on PyTorch tensors and autograd. Pieces:

- Input: per-channel multi-scale features ``[C, F]`` (see ``richfeat``)
  standardized with PER-SUBJECT statistics (mean and std of the subject's
  own windows, no labels needed), masked channels zeroed, plus the C-bit
  channel mask, so the network can be re-queried with any channel subset
  (FaultBench routing).
- Network: MLP body (two hidden layers and an embedding layer) and a linear
  head, trained on many subjects with label smoothing and exact feature-space
  augmentations: per-channel log gain on the log-amplitude features,
  random channel masking, and (for armbands) a rotation of the electrode
  ring by one electrode in either direction.
- Calibration with k labelled repetitions of a new person:
  ``norm_only`` (re-estimate the standardization from the k repetitions,
  labels unused), ``proto`` (cosine prototypes of the k repetitions in the
  embedding space, blended with the pretrained head), ``ft`` (fine-tune the
  whole network on the k repetitions, optionally replaying source
  subjects). Which one, and its settings, is chosen per fold on training
  subjects only (nested), never on the held-out person's test repetitions.
- Within-subject baselines trained on the same k repetitions only: the same
  MLP from scratch and a shrinkage LDA.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch
from numpy.typing import NDArray

from .richfeat import GAIN_IDX

CLIP_Z = 8.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class TrainCfg:
    hidden: int = 512
    emb: int = 256
    dropout: float = 0.2
    epochs: int = 40
    batch: int = 512
    lr: float = 2e-3
    wd: float = 1e-4
    label_smooth: float = 0.1
    gain_sigma: float = 0.3
    mask_p_sample: float = 0.5
    mask_p_channel: float = 0.2
    rot_groups: tuple = ()  # tuple of channel-index tuples forming electrode rings
    rot_p: float = 0.5
    max_windows_per_subject: int = 0  # 0 = all; otherwise a seeded subsample per subject-session


def subject_stats(feat: NDArray) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    f = np.asarray(feat, dtype=np.float32)
    return f.mean(axis=0), f.std(axis=0) + 1e-3


class Net(torch.nn.Module):
    def __init__(self, d_in: int, n_cls: int, hidden: int, emb: int, dropout: float) -> None:
        super().__init__()
        self.l1 = torch.nn.Linear(d_in, hidden)
        self.l2 = torch.nn.Linear(hidden, hidden)
        self.l3 = torch.nn.Linear(hidden, emb)
        self.head = torch.nn.Linear(emb, n_cls)
        self.drop = torch.nn.Dropout(dropout)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        g = torch.nn.functional.gelu
        h = self.drop(g(self.l1(x)))
        h = self.drop(g(self.l2(h)))
        return self.drop(g(self.l3(h)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))


def _rot_tables(C: int, groups: tuple) -> torch.Tensor:
    """[3, C] channel permutations for rotation r in (-1, 0, +1) within each ring."""
    perms = np.tile(np.arange(C), (3, 1))
    for gi in groups:
        gi = np.asarray(gi)
        for row, r in enumerate((-1, 0, 1)):
            perms[row, gi] = np.roll(gi, r)
    return torch.as_tensor(perms, dtype=torch.long)


class Batcher:
    """Normalize, augment and encode feature batches on the device."""

    def __init__(self, C: int, F: int, cfg: TrainCfg, gen: torch.Generator) -> None:
        self.C, self.F, self.cfg, self.gen = C, F, cfg, gen
        self.rot = _rot_tables(C, cfg.rot_groups).to(DEVICE) if cfg.rot_groups else None
        gmask = torch.zeros(F, dtype=torch.bool)
        gmask[[i for i in GAIN_IDX if i < F]] = True
        self.gmask = gmask.to(DEVICE)

    def encode(self, feat: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        z = torch.clamp((feat - mu) / sd, -CLIP_Z, CLIP_Z) * mask[:, :, None]
        return torch.cat([z.reshape(z.shape[0], -1), mask], dim=1)

    def train_batch(self, feat: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
        cfg, n = self.cfg, feat.shape[0]
        g = torch.randn(n, self.C, 1, generator=self.gen).to(DEVICE) * cfg.gain_sigma
        feat = feat + g * self.gmask[None, None, :]
        z = torch.clamp((feat - mu) / sd, -CLIP_Z, CLIP_Z)
        mask = torch.ones(n, self.C, device=DEVICE)
        if self.rot is not None:
            r = torch.randint(0, 3, (n,), generator=self.gen)
            r = torch.where(torch.rand(n, generator=self.gen) < cfg.rot_p, r, torch.ones_like(r)).to(DEVICE)
            idx = self.rot[r]  # [n, C]
            z = torch.gather(z, 1, idx[:, :, None].expand(-1, -1, self.F))
        if cfg.mask_p_sample > 0:
            pick = torch.rand(n, generator=self.gen) < cfg.mask_p_sample
            drop = (torch.rand(n, self.C, generator=self.gen) < cfg.mask_p_channel) & pick[:, None]
            alld = drop.all(dim=1)
            if alld.any():
                keep = torch.randint(0, self.C, (int(alld.sum()),), generator=self.gen)
                drop[alld.nonzero().ravel(), keep] = False
            mask[drop.to(DEVICE)] = 0.0
        z = z * mask[:, :, None]
        return torch.cat([z.reshape(n, -1), mask], dim=1)


class EncoderModel:
    """FaultBench-compatible classifier: ``predict_proba(feat [..., C, F], mask)``, ``mu``, ``sd``."""

    def __init__(self, C: int, F: int, K: int, cfg: TrainCfg, seed: int) -> None:
        self.C, self.F, self.K, self.cfg, self.seed = C, F, K, cfg, seed
        torch.manual_seed(seed)
        self.net = Net(C * F + C, K, cfg.hidden, cfg.emb, cfg.dropout).to(DEVICE)
        self.mu = np.zeros((C, F), np.float32)
        self.sd = np.ones((C, F), np.float32)
        self.global_mu, self.global_sd = self.mu, self.sd
        self.proto: torch.Tensor | None = None  # [K, emb] unit vectors
        self.tau, self.lam = 10.0, 0.0
        self.norm = "subject"

    # -- views ---------------------------------------------------------------
    def for_subject(self, mu: NDArray, sd: NDArray) -> "EncoderModel":
        m = copy.copy(self)
        m.mu, m.sd = np.asarray(mu, np.float32), np.asarray(sd, np.float32)
        return m

    def clone(self) -> "EncoderModel":
        m = copy.copy(self)
        m.net = copy.deepcopy(self.net)
        m.proto = None if self.proto is None else self.proto.clone()
        return m

    # -- inference -------------------------------------------------------------
    @torch.no_grad()
    def _forward(self, feat: NDArray, mask: NDArray | None, batch: int = 16384) -> NDArray[np.float32]:
        shape = feat.shape[:-2]
        X = np.ascontiguousarray(np.asarray(feat).reshape(-1, self.C, self.F), dtype=np.float32)
        M = np.ones((X.shape[0], self.C), np.float32) if mask is None else np.ascontiguousarray(
            np.asarray(mask).reshape(-1, self.C), dtype=np.float32)
        mu = torch.from_numpy(self.mu).to(DEVICE)
        sd = torch.from_numpy(self.sd).to(DEVICE)
        out = np.empty((X.shape[0], self.K), np.float32)
        self.net.eval()
        for i in range(0, X.shape[0], batch):
            f = torch.from_numpy(X[i : i + batch]).to(DEVICE)
            m = torch.from_numpy(M[i : i + batch]).to(DEVICE)
            z = torch.clamp((f - mu) / sd, -CLIP_Z, CLIP_Z) * m[:, :, None]
            x = torch.cat([z.reshape(z.shape[0], -1), m], dim=1)
            e = self.net.embed(x)
            lp = torch.log_softmax(self.net.head(e), dim=1)
            if self.proto is not None:
                cos = torch.nn.functional.normalize(e, dim=1) @ self.proto.T
                lp = self.lam * lp + (1.0 - self.lam) * torch.log_softmax(self.tau * cos, dim=1)
            out[i : i + batch] = torch.softmax(lp, dim=1).cpu().numpy()
        return out.reshape(*shape, self.K)

    def predict_proba(self, feat: NDArray, mask: NDArray | None = None) -> NDArray[np.float32]:
        return self._forward(feat, mask)

    @torch.no_grad()
    def embed(self, feat: NDArray) -> torch.Tensor:
        X = torch.from_numpy(np.ascontiguousarray(feat, dtype=np.float32)).to(DEVICE)
        mu = torch.from_numpy(self.mu).to(DEVICE)
        sd = torch.from_numpy(self.sd).to(DEVICE)
        m = torch.ones(X.shape[0], self.C, device=DEVICE)
        z = torch.clamp((X - mu) / sd, -CLIP_Z, CLIP_Z)
        self.net.eval()
        return self.net.embed(torch.cat([z.reshape(z.shape[0], -1), m], dim=1))


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------

def _stack_sources(sources: list[tuple[NDArray, NDArray]], norm: str, cfg: TrainCfg, seed: int):
    """sources: list of (feat [N, C, F], label [N]) per subject-session."""
    rng = np.random.default_rng(seed)
    Xs, ys, ss, mus, sds = [], [], [], [], []
    for si, (f, y) in enumerate(sources):
        mu, sd = subject_stats(f)
        mus.append(mu)
        sds.append(sd)
        if cfg.max_windows_per_subject and len(y) > cfg.max_windows_per_subject:
            sel = np.sort(rng.choice(len(y), cfg.max_windows_per_subject, replace=False))
            f, y = f[sel], y[sel]
        Xs.append(np.asarray(f, np.float32))
        ys.append(np.asarray(y, np.int64))
        ss.append(np.full(len(y), si, np.int64))
    X = np.concatenate(Xs)
    gmu, gsd = X.mean(axis=0), X.std(axis=0) + 1e-3
    if norm == "global":
        mus = [gmu] * len(sources)
        sds = [gsd] * len(sources)
    return (torch.from_numpy(X).to(DEVICE), torch.from_numpy(np.concatenate(ys)).to(DEVICE),
            torch.from_numpy(np.concatenate(ss)).to(DEVICE), torch.from_numpy(np.stack(mus)).to(DEVICE),
            torch.from_numpy(np.stack(sds)).to(DEVICE), gmu.astype(np.float32), gsd.astype(np.float32))


def pretrain(sources: list[tuple[NDArray, NDArray]], n_classes: int, cfg: TrainCfg, seed: int,
             norm: str = "subject") -> EncoderModel:
    C, F = sources[0][0].shape[1:]
    model = EncoderModel(C, F, n_classes, cfg, seed)
    model.norm = norm
    X, y, s, MU, SD, gmu, gsd = _stack_sources(sources, norm, cfg, seed)
    model.global_mu, model.global_sd = gmu, gsd
    model.mu, model.sd = gmu, gsd
    gen = torch.Generator().manual_seed(seed)
    bt = Batcher(C, F, cfg, gen)
    opt = torch.optim.AdamW(model.net.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    n = X.shape[0]
    per_epoch = (n + cfg.batch - 1) // cfg.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * per_epoch)
    model.net.train()
    for _ in range(cfg.epochs):
        perm = torch.randperm(n, generator=gen).to(DEVICE)
        for i in range(0, n, cfg.batch):
            idx = perm[i : i + cfg.batch]
            sid = s[idx]
            x = bt.train_batch(X[idx], MU[sid], SD[sid])
            loss = torch.nn.functional.cross_entropy(model.net(x), y[idx], label_smoothing=cfg.label_smooth)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    model.net.eval()
    model._src = (X, y, s, MU, SD)  # kept for source replay during fine-tuning
    return model


# ---------------------------------------------------------------------------
# calibration with k labelled repetitions
# ---------------------------------------------------------------------------

ADAPT_GRID: list[dict] = (
    [{"kind": "norm_only"}]
    + [{"kind": "proto", "tau": t, "lam": l} for t in (10.0, 30.0) for l in (0.0, 0.5)]
    + [{"kind": "ft", "lr": lr, "steps": st, "replay": rp} for lr in (3e-4, 1e-3) for st in (200, 600)
       for rp in (0.0, 0.5)]
    # added after pilot fold db5/s1/seed0, whose INNER (training-subject) scores showed the within-subject
    # LDA competitive with fine-tuning at k >= 3: product-of-experts of the fine-tuned encoder and a
    # within-subject LDA, and an LDA on the pretrained embedding (optionally times the pretrained head)
    + [{"kind": "ft_lda", "lr": 3e-4, "steps": 400, "replay": 0.0, "shrink": g, "w": w} for g in (0.1, 0.5)
       for w in (0.5, 1.0)]
    + [{"kind": "emb_lda", "shrink": g, "w": w} for g in (0.1, 0.5) for w in (0.0, 1.0)]
)


def cfg_name(c: dict) -> str:
    return "|".join(f"{k}={v}" for k, v in c.items())


def adapt(model: EncoderModel, shot_feat: NDArray, shot_label: NDArray, ac: dict, seed: int):
    mu, sd = subject_stats(shot_feat)
    if ac["kind"] == "ft_lda":
        enc = adapt(model, shot_feat, shot_label, {"kind": "ft", "lr": ac["lr"], "steps": ac["steps"],
                                                   "replay": ac["replay"]}, seed)
        lda = ShrinkageLDA(ac["shrink"]).fit(shot_feat, shot_label, model.K)
        return BlendModel(enc, lda, float(ac["w"]))
    if ac["kind"] == "emb_lda":
        m = model.for_subject(mu, sd)
        e = m.embed(shot_feat).cpu().numpy()
        return EmbLDAModel(m, ShrinkageLDA(ac["shrink"]).fit(e[:, None, :], shot_label, model.K), float(ac["w"]))
    if ac["kind"] == "norm_only":
        return model.for_subject(mu, sd)
    if ac["kind"] == "proto":
        m = model.for_subject(mu, sd)
        e = torch.nn.functional.normalize(m.embed(shot_feat), dim=1)
        y = torch.from_numpy(np.asarray(shot_label, np.int64)).to(DEVICE)
        P = torch.zeros(model.K, e.shape[1], device=DEVICE)
        P.index_add_(0, y, e)
        cnt = torch.bincount(y, minlength=model.K).float()[:, None]
        P = torch.nn.functional.normalize(P / cnt.clamp(min=1.0), dim=1)
        m.proto, m.tau, m.lam = P, float(ac["tau"]), float(ac["lam"])
        if (cnt == 0).any():  # a class without shots keeps only the pretrained head
            m.lam = 1.0
        return m
    if ac["kind"] == "ft":
        m = model.clone().for_subject(mu, sd)
        cfg = model.cfg
        gen = torch.Generator().manual_seed(seed + 7919)
        bt = Batcher(model.C, model.F, cfg, gen)
        Xt = torch.from_numpy(np.ascontiguousarray(shot_feat, dtype=np.float32)).to(DEVICE)
        yt = torch.from_numpy(np.asarray(shot_label, np.int64)).to(DEVICE)
        mut, sdt = torch.from_numpy(mu).to(DEVICE), torch.from_numpy(sd).to(DEVICE)
        X, y, s, MU, SD = model._src
        opt = torch.optim.AdamW(m.net.parameters(), lr=ac["lr"], weight_decay=cfg.wd)
        B = 256
        nb_src = int(round(B * ac["replay"]))
        nb_tgt = B - nb_src
        m.net.train()
        for _ in range(int(ac["steps"])):
            it = torch.randint(0, Xt.shape[0], (nb_tgt,), generator=gen).to(DEVICE)
            xb = bt.train_batch(Xt[it], mut[None].expand(nb_tgt, -1, -1), sdt[None].expand(nb_tgt, -1, -1))
            yb = yt[it]
            if nb_src:
                js = torch.randint(0, X.shape[0], (nb_src,), generator=gen).to(DEVICE)
                xs = bt.train_batch(X[js], MU[s[js]], SD[s[js]])
                xb, yb = torch.cat([xb, xs]), torch.cat([yb, y[js]])
            loss = torch.nn.functional.cross_entropy(m.net(xb), yb, label_smoothing=cfg.label_smooth)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        m.net.eval()
        m.proto = None
        return m
    raise ValueError(ac)


# ---------------------------------------------------------------------------
# within-subject baselines (same k repetitions only)
# ---------------------------------------------------------------------------

WS_MLP_GRID: list[dict] = [{"kind": "ws_mlp", "steps": st, "wd": wd} for st in (500, 1500) for wd in (1e-4, 1e-2)]
WS_LDA_GRID: list[dict] = [{"kind": "ws_lda", "shrink": g} for g in (0.01, 0.1, 0.5)]


def train_within_mlp(shot_feat: NDArray, shot_label: NDArray, n_classes: int, cfg: TrainCfg, wc: dict,
                     seed: int) -> EncoderModel:
    C, F = shot_feat.shape[1:]
    m = EncoderModel(C, F, n_classes, cfg, seed)
    mu, sd = subject_stats(shot_feat)
    m.mu, m.sd = mu, sd
    gen = torch.Generator().manual_seed(seed + 31)
    bt = Batcher(C, F, cfg, gen)
    Xt = torch.from_numpy(np.ascontiguousarray(shot_feat, dtype=np.float32)).to(DEVICE)
    yt = torch.from_numpy(np.asarray(shot_label, np.int64)).to(DEVICE)
    mut, sdt = torch.from_numpy(mu).to(DEVICE), torch.from_numpy(sd).to(DEVICE)
    steps = int(wc["steps"])
    opt = torch.optim.AdamW(m.net.parameters(), lr=cfg.lr, weight_decay=wc["wd"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps)
    B = 256
    m.net.train()
    for _ in range(steps):
        it = torch.randint(0, Xt.shape[0], (B,), generator=gen).to(DEVICE)
        xb = bt.train_batch(Xt[it], mut[None].expand(B, -1, -1), sdt[None].expand(B, -1, -1))
        loss = torch.nn.functional.cross_entropy(m.net(xb), yt[it], label_smoothing=cfg.label_smooth)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    m.net.eval()
    return m


@dataclass
class ShrinkageLDA:
    """Linear discriminant analysis with a shrunk pooled covariance (written here)."""

    shrink: float
    mu: NDArray = field(default=None)
    sd: NDArray = field(default=None)
    W: NDArray = field(default=None)
    b: NDArray = field(default=None)
    K: int = 0

    def fit(self, feat: NDArray, label: NDArray, n_classes: int) -> "ShrinkageLDA":
        self.K = n_classes
        self.mu, self.sd = subject_stats(feat)
        X = self._z(feat)
        d = X.shape[1]
        means = np.zeros((n_classes, d))
        prior = np.full(n_classes, 1e-12)
        S = np.zeros((d, d))
        for k in range(n_classes):
            Xk = X[label == k]
            if len(Xk) == 0:
                continue
            means[k] = Xk.mean(0)
            prior[k] = len(Xk)
            D = Xk - means[k]
            S += D.T @ D
        S /= max(1, len(X) - n_classes)
        S = (1 - self.shrink) * S + self.shrink * (np.trace(S) / d) * np.eye(d)
        Sinv_m = np.linalg.solve(S, means.T)  # [d, K]
        self.W = Sinv_m
        self.b = -0.5 * np.sum(means.T * Sinv_m, axis=0) + np.log(prior / prior.sum())
        self.b[prior < 1] = -1e9
        return self

    def _z(self, feat: NDArray) -> NDArray:
        z = np.clip((np.asarray(feat, np.float64) - self.mu) / self.sd, -CLIP_Z, CLIP_Z)
        return z.reshape(z.shape[0], -1)

    def predict_proba(self, feat: NDArray, mask: NDArray | None = None) -> NDArray[np.float32]:
        s = self._z(feat) @ self.W + self.b
        s -= s.max(1, keepdims=True)
        p = np.exp(s)
        return (p / p.sum(1, keepdims=True)).astype(np.float32)


def build_candidate(kind_cfg: dict, pre: EncoderModel | None, shot_feat: NDArray, shot_label: NDArray,
                    n_classes: int, cfg: TrainCfg, seed: int):
    k = kind_cfg["kind"]
    if k in ("norm_only", "proto", "ft", "ft_lda", "emb_lda"):
        return adapt(pre, shot_feat, shot_label, kind_cfg, seed)
    if k == "ws_mlp":
        return train_within_mlp(shot_feat, shot_label, n_classes, cfg, kind_cfg, seed)
    if k == "ws_lda":
        return ShrinkageLDA(kind_cfg["shrink"]).fit(shot_feat, shot_label, n_classes)
    raise ValueError(kind_cfg)


class BlendModel:
    """Product of experts: log p = log p_encoder + w log p_lda (LDA on the same standardized features).
    A channel-masked query (FaultBench routing) uses the encoder alone, since the LDA cannot drop channels."""

    def __init__(self, enc: EncoderModel, lda: "ShrinkageLDA", w: float) -> None:
        self.enc, self.lda, self.w = enc, lda, w
        self.mu, self.sd, self.K, self.norm = enc.mu, enc.sd, enc.K, enc.norm

    def predict_proba(self, feat: NDArray, mask: NDArray | None = None) -> NDArray[np.float32]:
        pe = self.enc.predict_proba(feat, mask)
        if mask is not None and not np.all(mask):
            return pe
        shape = feat.shape[:-2]
        pl = self.lda.predict_proba(np.asarray(feat).reshape(-1, *feat.shape[-2:])).reshape(*shape, self.K)
        lp = np.log(pe + 1e-12) + self.w * np.log(pl + 1e-12)
        lp -= lp.max(-1, keepdims=True)
        p = np.exp(lp)
        return (p / p.sum(-1, keepdims=True)).astype(np.float32)


class EmbLDAModel:
    """LDA on the pretrained embedding of the person's k repetitions; log p = log p_lda + w log p_head."""

    def __init__(self, enc: EncoderModel, lda: "ShrinkageLDA", w: float) -> None:
        self.enc, self.lda, self.w = enc, lda, w
        self.mu, self.sd, self.K, self.norm = enc.mu, enc.sd, enc.K, enc.norm

    @torch.no_grad()
    def predict_proba(self, feat: NDArray, mask: NDArray | None = None, batch: int = 16384) -> NDArray[np.float32]:
        e = self.enc
        shape = feat.shape[:-2]
        X = np.ascontiguousarray(np.asarray(feat).reshape(-1, e.C, e.F), dtype=np.float32)
        M = np.ones((X.shape[0], e.C), np.float32) if mask is None else np.ascontiguousarray(
            np.asarray(mask).reshape(-1, e.C), dtype=np.float32)
        mu, sd = torch.from_numpy(e.mu).to(DEVICE), torch.from_numpy(e.sd).to(DEVICE)
        out = np.empty((X.shape[0], e.K), np.float32)
        e.net.eval()
        for i in range(0, X.shape[0], batch):
            f = torch.from_numpy(X[i : i + batch]).to(DEVICE)
            m = torch.from_numpy(M[i : i + batch]).to(DEVICE)
            z = torch.clamp((f - mu) / sd, -CLIP_Z, CLIP_Z) * m[:, :, None]
            emb = e.net.embed(torch.cat([z.reshape(z.shape[0], -1), m], dim=1))
            lp_head = torch.log_softmax(e.net.head(emb), dim=1).cpu().numpy()
            pl = self.lda.predict_proba(emb.cpu().numpy()[:, None, :])
            lp = np.log(pl + 1e-12) + self.w * lp_head
            lp -= lp.max(1, keepdims=True)
            p = np.exp(lp)
            out[i : i + batch] = p / p.sum(1, keepdims=True)
        return out.reshape(*shape, e.K)


def causal_smooth(probs: NDArray, trial: NDArray, n: int) -> NDArray:
    """Mean of the last n window probabilities within each trial (windows in time order)."""
    out = np.empty_like(probs)
    for t in np.unique(trial):
        idx = np.flatnonzero(trial == t)
        p = probs[idx]
        cs = np.cumsum(p, axis=0)
        lo = np.maximum(np.arange(len(idx)) - n, -1)
        prev = np.where(lo[:, None] >= 0, cs[np.maximum(lo, 0)], 0.0)
        cnt = (np.arange(len(idx)) - lo)[:, None]
        out[idx] = (cs - prev) / cnt
    return out

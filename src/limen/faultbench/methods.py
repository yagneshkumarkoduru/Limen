"""Reject-option methods compared on FaultBench.

Every method sees the same classifier outputs and returns, for each
condition k, threshold index h and window t, whether actuation authority is
granted (``accept``) and which intent would be actuated (``pred``).
Thresholds sweep the risk-coverage curve; the runner picks one deployment
threshold per method from calibration subjects only.

Baselines (published methods):

- ``plain``: the classifier, always actuating.
- ``msp``: softmax-threshold reject option (Chow 1970; Hendrycks & Gimpel
  2017): actuate when the max class probability reaches a threshold.
- ``lac``: split-conformal LAC prediction sets (Sadinle, Lei, Wasserman,
  JASA 2019); actuate only when the set at level alpha is a singleton.
- ``aps``: split-conformal APS sets (Romano, Sesia, Candes, NeurIPS 2020),
  non-randomized; actuate only on singleton sets.
- ``gate_vote``: confidence gate plus temporal plurality vote over a FIFO of
  the last D = 5 accepted predictions; a command is issued only when the
  current window passes the gate and the buffer is full (Shinde, Shete,
  Mehendale, Front. Rehabil. Sci. 2026). ``gate_vote_tau065`` is the
  paper's own operating point (tau = 0.65).
- ``limen_v1``: the Limen envelope as shipped before this benchmark:
  confidence times a rule-based window credibility, two-band hysteresis
  (gap 0.30) with a 3-window persistence before SAFE_HALT.

Limen envelopes (ours as a combination; the components have prior art):

- ``limen_v2``: the fault-aware Limen envelope (see :class:`LimenV2`). Its
  per-channel one-class fault detection and the masking of flagged channels
  follow prior sEMG sensor-fault work: Huang, Zhang, Sun, He, J. Neural Eng.
  7(5), 2010 (abnormal-channel detection and classifier re-selection);
  Zhang & Huang, JNER 12:18, 2015 (real-time sensor fault-tolerant module);
  Fraser et al., IEEE TIM 63(12), 2014 (one-class EMG quality); and
  ModDrop (Neverova et al., TPAMI 2016) for training one network that runs
  on any channel subset. Closest recent work: QA-CMIF (Tao et al., 2026,
  arXiv 2611.20124), per-channel sEMG reliability gating with latent repair from an inertial stream and the reliable channels (sEMG + IMU, within subject).
- ``limen_v2+xpred``: adds the cross-channel consensus detector (see
  :func:`xpred_fit`): a channel is flagged when its log-amplitude features
  disagree with the median of the predictions from every other channel.
  Label-free, fitted on clean calibration-subject windows only.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
from numpy.typing import NDArray

from .streams import CalibContext, StreamSet

INF = np.inf


def quantile_grid(scores: NDArray, n: int = 41) -> NDArray[np.float64]:
    q = np.quantile(np.asarray(scores, dtype=np.float64), np.linspace(0.0, 1.0, n))
    return np.concatenate([[-INF], np.unique(q), [INF]])


class Method:
    name = "method"
    deploy_fixed_threshold: float | None = None  # if set, deployment uses this grid value

    def fit(self, ctx: CalibContext) -> None:  # pragma: no cover - interface
        pass

    def grid(self) -> NDArray[np.float64]:
        raise NotImplementedError

    def decide(self, s: StreamSet) -> tuple[NDArray[np.bool_], NDArray[np.int64]]:
        raise NotImplementedError


class ScoreMethod(Method):
    """Stateless: accept iff score >= threshold; pred = argmax probs."""

    def score(self, s: StreamSet) -> NDArray[np.float64]:
        raise NotImplementedError

    def fit(self, ctx: CalibContext) -> None:
        cal = np.concatenate([self.score(st)[0] for st in ctx.streams])
        self._grid = quantile_grid(cal)

    def grid(self) -> NDArray[np.float64]:
        return self._grid

    def decide(self, s: StreamSet):
        sc = self.score(s)  # [K, T]
        acc = sc[:, None, :] >= self._grid[None, :, None]
        return acc, s.probs.argmax(-1)[:, None, :]


class Plain(Method):
    name = "plain"

    def grid(self):
        return np.array([-INF])

    def decide(self, s):
        return np.ones((s.K, 1, s.T), bool), s.probs.argmax(-1)[:, None, :]


class MSP(ScoreMethod):
    name = "msp"

    def score(self, s):
        return s.probs.max(-1).astype(np.float64)


def conformal_quantile(scores: NDArray, alpha: float) -> float:
    n = len(scores)
    rank = math.ceil((n + 1) * (1.0 - alpha))
    if rank > n:
        return INF
    return float(np.sort(scores)[rank - 1])


class LAC(Method):
    """Split-conformal LAC: set = {y : 1 - p_y <= qhat}; actuate on singletons."""

    name = "lac"
    alphas = np.concatenate([[1e-4], np.linspace(0.01, 0.99, 50)])

    def fit(self, ctx):
        scores = []
        for st in ctx.streams:
            p = st.probs[0]
            scores.append(1.0 - p[np.arange(st.T), st.label])
        scores = np.concatenate(scores)
        self._q = np.array([conformal_quantile(scores, a) for a in self.alphas])

    def grid(self):
        return self.alphas

    def decide(self, s):
        p = s.probs.astype(np.float64)  # [K, T, n]
        thr_p = 1.0 - self._q  # include class if p >= thr_p
        n_in = (p[:, None, :, :] >= thr_p[None, :, None, None]).sum(-1)  # [K, H, T]
        return n_in == 1, s.probs.argmax(-1)[:, None, :]


class APS(Method):
    """Split-conformal APS (non-randomized); actuate on singletons."""

    name = "aps"
    alphas = LAC.alphas

    @staticmethod
    def _mass_before(p: NDArray) -> NDArray:
        # for each class y: total probability of classes ranked strictly above y
        order = np.argsort(-p, axis=-1)
        sorted_p = np.take_along_axis(p, order, -1)
        cum_before = np.cumsum(sorted_p, -1) - sorted_p
        out = np.empty_like(p)
        np.put_along_axis(out, order, cum_before, -1)
        return out

    def fit(self, ctx):
        scores = []
        for st in ctx.streams:
            p = st.probs[0].astype(np.float64)
            before = self._mass_before(p)
            idx = np.arange(st.T)
            scores.append(before[idx, st.label] + p[idx, st.label])
        scores = np.concatenate(scores)
        self._q = np.array([conformal_quantile(scores, a) for a in self.alphas])

    def grid(self):
        return self.alphas

    def decide(self, s):
        p = s.probs.astype(np.float64)
        before = self._mass_before(p)  # class y in set iff mass strictly above y < qhat
        n_in = (before[:, None, :, :] < self._q[None, :, None, None]).sum(-1)
        return n_in == 1, s.probs.argmax(-1)[:, None, :]


class GateVote(Method):
    """Confidence gate + FIFO plurality vote (Shinde et al. 2026)."""

    name = "gate_vote"
    depth = 5

    def __init__(self, fixed_tau: float | None = None) -> None:
        self.fixed_tau = fixed_tau
        if fixed_tau is not None:
            self.name = "gate_vote_tau065"

    def fit(self, ctx):
        if self.fixed_tau is not None:
            self._grid = np.array([self.fixed_tau])
        else:
            cal = np.concatenate([st.probs[0].max(-1) for st in ctx.streams])
            self._grid = quantile_grid(cal)

    def grid(self):
        return self._grid

    def decide(self, s):
        K, T, n = s.probs.shape
        H = len(self._grid)
        conf = s.probs.max(-1)
        top = s.probs.argmax(-1)
        buf = np.full((K, H, self.depth), -1, np.int64)
        count = np.zeros((K, H), np.int64)
        acc_out = np.zeros((K, H, T), bool)
        pred_out = np.zeros((K, H, T), np.int64)
        recency = (np.arange(self.depth) + 1) * 1e-3  # tie-break toward the newest vote
        for t in range(T):
            gate = conf[:, t][:, None] >= self._grid[None, :]  # [K, H]
            # push current prediction where gated in
            pushed = np.where(gate[..., None], np.concatenate([buf[..., 1:], np.broadcast_to(top[:, t][:, None, None], (K, H, 1))], -1), buf)
            buf = pushed
            count = np.where(gate, np.minimum(count + 1, self.depth), count)
            full = gate & (count >= self.depth)
            onehot = (buf[..., None] == np.arange(n)).astype(np.float64)  # [K,H,D,n]
            votes = onehot.sum(2) + (onehot * recency[None, None, :, None]).sum(2)
            pred_out[:, :, t] = votes.argmax(-1)
            acc_out[:, :, t] = full
        return acc_out, pred_out


# ---------------------------------------------------------------------------
# Limen v1 (as shipped)
# ---------------------------------------------------------------------------

def _v1_reliability(s: StreamSet, flat_floor: float) -> NDArray[np.float64]:
    rms = np.exp(s.feat[..., 0].astype(np.float64))  # [K, T, C]
    n_flat = (rms < flat_floor).sum(-1)
    rel = np.where(n_flat > 0, np.maximum(0.0, 1.0 - 0.25 * n_flat), 1.0)
    railed = s.qual[..., 0].max(-1) > 0.01
    rel = rel * np.where(railed, 0.6, 1.0)
    burst = s.wq[..., 0] > 0.90
    rel = rel * np.where(burst, 0.3, 1.0)
    return rel


class LimenV1(Method):
    """Limen envelope v1: score = confidence x credibility, hysteresis + persistence.

    The credibility rules follow ``limen.safety.SignalQualityGate``: each dead
    channel (RMS under the floor) deducts 0.25, railing (over 1% of samples on
    the extremes) multiplies by 0.6, a common-mode burst (implied coupling
    above 0.90) multiplies by 0.3. The floor is 5 uV in v1; on data in other
    units it is set to 2% of the median clean channel RMS of the
    calibration subjects. Authority is granted in NOMINAL and DEGRADED.
    """

    name = "limen_v1"
    gap = 0.30
    persistence = 3

    def fit(self, ctx):
        rms = np.concatenate([np.exp(st.feat[0, :, :, 0]).ravel() for st in ctx.streams])
        self.flat_floor = 5.0 if ctx.dataset == "uci" else 0.02 * float(np.median(rms))
        cal = np.concatenate([(st.probs[0].max(-1) * _v1_reliability(st, self.flat_floor)[0]) for st in ctx.streams])
        g = quantile_grid(cal)
        self._grid = np.concatenate([[0.0], g[1:-1], [1.01]])  # thresholds must be > 0 for the band logic

    def grid(self):
        return self._grid

    def decide(self, s):
        score = s.probs.max(-1) * _v1_reliability(s, self.flat_floor)  # [K, T]
        K, T = score.shape
        low = self._grid[None, :]
        high = np.minimum(low + self.gap, 0.999)
        state = np.zeros((K, len(self._grid)), np.int8)  # 0 nominal, 1 degraded, 2 halt
        run = np.zeros((K, len(self._grid)), np.int64)
        acc = np.zeros((K, len(self._grid), T), bool)
        for t in range(T):
            sc = score[:, t][:, None]
            below = sc < low
            run = np.where(below, run + 1, 0)
            new = np.where(sc >= high, 0, np.where(~below, 1, state))
            new = np.where(run >= self.persistence, 2, new)
            state = new.astype(np.int8)
            acc[:, :, t] = state != 2
        return acc, s.probs.argmax(-1)[:, None, :]


# ---------------------------------------------------------------------------
# Limen v2 (fault-aware envelope)
# ---------------------------------------------------------------------------

XP_IDX = (0, 1)  # log RMS and log waveform length of the decision window


def xpred_fit(clean_feats: list) -> tuple:
    """Pairwise linear predictors of channel c's log-amplitude features from channel j's, pooled over the
    clean windows of the calibration subjects: y_c ~ a[c, j] y_j + b[c, j], per feature."""
    Y = np.concatenate([np.asarray(f, np.float64)[..., XP_IDX] for f in clean_feats])  # [N, C, d]
    ym = Y.mean(0)
    Yc = Y - ym
    var = (Yc * Yc).mean(0)
    cov = np.einsum("ncd,njd->cjd", Yc, Yc) / len(Y)
    a = cov / (var[None, :, :] + 1e-9)
    b = ym[:, None, :] - a * ym[None, :, :]
    return a, b


def xpred_residual(feat: NDArray, a: NDArray, b: NDArray, chunk: int = 4096) -> NDArray:
    """Residual of each channel against the MEDIAN of its predictions from every other channel
    ([..., C, d]). The median keeps one or a few faulty channels from corrupting the others' scores."""
    y = np.asarray(feat, np.float64)[..., XP_IDX]
    shape = y.shape
    y = y.reshape(-1, *shape[-2:])
    C = shape[-2]
    off = ~np.eye(C, dtype=bool)
    out = np.empty_like(y)
    for i in range(0, len(y), chunk):
        yy = y[i : i + chunk]
        pred = a[None] * yy[:, None, :, :] + b[None]  # [n, C(c), C(j), d]
        pred = pred[:, off].reshape(len(yy), C, C - 1, -1)
        out[i : i + chunk] = yy - np.median(pred, axis=2)
    return out.reshape(shape)


def channel_stats(s: StreamSet, base_init: NDArray | None = None, beta: float = 0.02,
                  dev_cut: float | None = None, other_cut: NDArray | None = None):
    """Per-channel anomaly statistics, including the own-baseline deviation.

    rel = log RMS minus the across-channel median (removes overall effort);
    the baseline is a causal EMA of rel over windows the detector deems
    healthy, so a persistent fault is never absorbed into the baseline.
    Returns stats [K, T, C, 5]: q_ext, q_stuck, q_lf, q_dc, rel - baseline
    (signed).
    """
    logrms = s.feat[..., 0].astype(np.float64)
    q = s.qual.astype(np.float64)
    if other_cut is not None:
        # reference level over channels without a quality flag, so faulted
        # channels cannot drag the reference of the healthy ones
        flagged = (q > other_cut[None, None, None, :]).any(-1)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ref = np.nanmedian(np.where(flagged, np.nan, logrms), axis=-1, keepdims=True) if (~flagged).any() else None
        full = np.median(logrms, axis=-1, keepdims=True)
        ref = full if ref is None else np.where(np.isnan(ref), full, ref)
    else:
        ref = np.median(logrms, axis=-1, keepdims=True)
    rel = logrms - ref
    K, T, C = rel.shape
    dev = np.zeros((K, T, C))
    base = rel[:, 0, :].copy() if base_init is None else np.broadcast_to(base_init, (K, C)).copy()
    for t in range(T):
        d = rel[:, t] - base
        dev[:, t] = d
        healthy = np.ones((K, C), bool)
        if dev_cut is not None:
            healthy &= np.abs(d) <= dev_cut
        if other_cut is not None:
            healthy &= (q[:, t] <= other_cut[None, None, :]).all(-1)
        base = np.where(healthy, base + beta * (rel[:, t] - base), base)
    return np.concatenate([q, dev[..., None]], axis=-1)


def _dispersion(feat: NDArray, mask_out: NDArray | None) -> NDArray:
    """Across-channel spread (std) of log RMS over channels not masked out.

    Independent electrode gain errors widen this spread far beyond what
    muscle activation patterns produce on clean recordings.
    """
    lr = feat[..., 0].astype(np.float64)
    if mask_out is None:
        return lr.std(-1)
    lr = np.where(mask_out, np.nan, lr)
    ok = (~mask_out).sum(-1) >= 2
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d = np.nanstd(lr, axis=-1)
    return np.where(ok, d, 0.0)


class LimenV2(Method):
    """Fault-aware Limen envelope (design frozen on the DB5 development protocol).

    Final configuration and the ideas behind it, each switchable for the
    ablation:

    1. ``detector``: a one-class per-channel fault detector. Label-free
       statistics per channel (stuck-sample fraction, low-frequency power
       fraction, DC-to-RMS ratio; extreme-sample excess only with
       ``rail_mask``) are compared with cuts at the 99.9th percentile of
       *clean* calibration-subject windows. No fault example sets them.
    2. ``routing``: flagged channels are masked and the same network is
       re-queried on the remaining channels (it was trained with random
       channel masking), so a dead or stuck electrode removes information
       instead of corrupting the decision.
    3. ``ema``: causal exponential smoothing of the (routed) probabilities,
       reset whenever the channel mask changes; the actuated intent is the
       argmax of the smoothed probabilities.
    4. ``health``: the score is multiplied by the usable-channel fraction,
       and below ``min_ok_frac`` usable channels by ``penalty``.

    Options kept as ablations because they did not help on the development
    protocol (negative results, reported): ``fast_halt`` (window-level
    artifact penalty with a 2-window hold; better deployment unsafe rate and
    halt latency but a worse risk-coverage curve), ``dev_mode`` (own-baseline
    relative-RMS deviation, with gain compensation, masking or a soft
    penalty), ``rail_mask`` (masking railed channels), ``dispersion`` (gate
    on across-channel log-RMS spread) and ``combine`` (mixing routed and
    all-channel confidences).
    """

    def __init__(self, detector: bool = True, dev_mode: str = "off", routing: bool = True,
                 fast_halt: bool = False, ema: bool = True, health: bool = True,
                 rail_mask: bool = False, stuck_min: float = 0.0, hold: int = 2, ema_keep: float = 0.5,
                 penalty: float = 0.2, drop_cut: float = 3.0, dispersion: bool = False,
                 disp_penalty: float = 0.2, combine: str | None = None, min_ok_frac: float = 0.5,
                 xpred: bool = False, onecls: bool = True, name: str = "limen_v2") -> None:
        self.xpred, self.onecls = xpred, onecls
        self.xp_cut, self.xp_off = None, None
        self.min_ok_frac = min_ok_frac
        self.dispersion, self.disp_penalty = dispersion, disp_penalty
        if combine not in (None, "min", "agree"):
            raise ValueError(combine)
        self.combine = combine
        if dev_mode not in ("off", "comp", "mask", "soft"):
            raise ValueError(dev_mode)
        self.detector, self.dev_mode, self.routing = detector, dev_mode, routing
        self.own_baseline = dev_mode != "off"
        self.gain_comp = dev_mode == "comp"
        self.rail_mask, self.stuck_min = rail_mask, stuck_min
        self.fast_halt, self.ema, self.health = fast_halt, ema, health
        self.hold, self.ema_keep, self.penalty, self.drop_cut = hold, ema_keep, penalty, drop_cut
        self.name = name
        self.base_init = None
        self._dev_frac = None

    # -- detector --------------------------------------------------------
    def _key(self, base_init) -> tuple:
        return (self.cut.tobytes(), self.rho_cut, None if base_init is None else np.asarray(base_init).tobytes(),
                self.detector, self.dev_mode, self.rail_mask, self.stuck_min, self.xpred, self.onecls,
                self.xp_cut, None if self.xp_off is None else self.xp_off.tobytes())

    def _detect(self, s: StreamSet, base_init):
        """Memoized per stream: identical detector settings give identical outputs."""
        cache = s.extra.setdefault("_detect_cache", {})
        key = self._key(base_init)
        if key not in cache:
            out = self._detect_impl(s, base_init)
            cache[key] = (out, self._dev_frac)
        out, self._dev_frac = cache[key]
        return out

    def _detect_impl(self, s: StreamSet, base_init):
        """Return (mask_out [K,T,C], comp [K,T,C] log-gain correction, artifact [K,T])."""
        K, T, C = s.feat.shape[:3]
        if not self.detector:
            return np.zeros((K, T, C), bool), np.zeros((K, T, C)), np.zeros((K, T), bool)
        stats = channel_stats(s, base_init, dev_cut=self.cut[4], other_cut=self.cut[:4])
        cut = self.cut.copy()
        cut[1] = max(cut[1], self.stuck_min)
        hard_idx = [0, 1, 2, 3] if self.rail_mask else [1, 2, 3]  # q_ext (railing) is soft by default
        hard = (stats[..., hard_idx] > cut[None, None, None, hard_idx]).any(-1)
        if not self.onecls:
            hard = np.zeros_like(hard)
        if self.xpred:
            hard = hard | (self._xp_score(s.feat) > self.xp_cut)
        dev = stats[..., 4] if self.own_baseline else np.zeros((K, T, C))
        dev_flag = np.abs(dev) > cut[4]
        comp = np.zeros((K, T, C))
        self._dev_frac = np.zeros((K, T))
        if self.dev_mode == "comp":
            collapse = dev_flag & (dev < -max(self.drop_cut, cut[4]))
            mask_out = hard | collapse
            comp = np.where(dev_flag & ~mask_out, dev, 0.0)
        elif self.dev_mode == "mask":
            mask_out = hard | dev_flag
        else:
            mask_out = hard
            if self.dev_mode == "soft":
                self._dev_frac = (dev_flag & ~hard).mean(-1)
        artifact = (s.wq[..., 0] > self.rho_cut) | (hard.mean(-1) >= 0.25)
        return mask_out, comp, artifact

    def fit(self, ctx: CalibContext) -> None:
        self.fit_detector(ctx)
        if self.xpred:
            self.fit_xpred(ctx)
        cal = np.concatenate([self._cal_score(st) for st in ctx.streams])
        self._grid = quantile_grid(cal)

    def fit_detector(self, ctx: CalibContext) -> None:
        """Set the one-class detector cuts from clean calibration windows only."""
        clean_stats = []
        for st in ctx.streams:
            one = StreamSet(probs=st.probs[:1], feat=st.feat[:1], qual=st.qual[:1], wq=st.wq[:1],
                            label=st.label, trial=st.trial, t_end=st.t_end, post=st.post[:1], fmask=st.fmask[:1])
            clean_stats.append(channel_stats(one)[0].reshape(-1, 5))
        allstats = np.concatenate(clean_stats)
        allstats[:, 4] = np.abs(allstats[:, 4])
        self.cut = np.quantile(allstats, 0.999, axis=0)
        self.rho_cut = float(np.quantile(np.concatenate([st.wq[0, :, 0] for st in ctx.streams]), 0.999))
        self.disp_cut = float(np.quantile(np.concatenate([_dispersion(st.feat[0], None) for st in ctx.streams]), 0.999))
        self.base_init = None
        if ctx.target_shot is not None:
            lr = ctx.target_shot.feat[0, :, :, 0].astype(np.float64)
            self.base_init = np.mean(lr - np.median(lr, axis=-1, keepdims=True), axis=0)

    def _xp_score(self, feat: NDArray) -> NDArray:
        """Per-channel consensus score [..., C]: max over the features of |residual - own offset| / scale."""
        r = xpred_residual(feat, self.xp_a, self.xp_b)
        if self.xp_off is not None:
            r = r - self.xp_off
        return np.max(np.abs(r) / self.xp_scale, axis=-1)

    def fit_xpred(self, ctx: CalibContext) -> None:
        """Fit the consensus predictors and the 99.9th-percentile cut on clean calibration windows. When the
        person's k calibration repetitions exist, every subject's residual is centred on its own clean median
        (the person's from those repetitions, labels unused); at k = 0 nobody is centred, so the cut is set
        under the same conditions it is used in."""
        clean = [st.feat[0] for st in ctx.streams]
        self.xp_a, self.xp_b = xpred_fit(clean)
        centre = ctx.target_shot is not None
        res = []
        for f in clean:
            r = xpred_residual(f, self.xp_a, self.xp_b)
            res.append(r - np.median(r, axis=0) if centre else r)
        R = np.concatenate(res)
        self.xp_scale = 1.4826 * np.median(np.abs(R - np.median(R, axis=0)), axis=0) + 1e-6  # [C, d]
        self.xp_off = None
        sc = np.concatenate([np.max(np.abs(r) / self.xp_scale, axis=-1).ravel() for r in res])
        self.xp_cut = float(np.quantile(sc, 0.999))
        if centre:
            self.xp_off = np.median(xpred_residual(ctx.target_shot.feat[0], self.xp_a, self.xp_b), axis=0)

    def grid(self):
        return self._grid

    def routed(self, s: StreamSet, base_init=None):
        """Detector + routing only: (probs [K,T,n], mask_out [K,T,C], artifact [K,T], need [K,T]).

        Memoized per stream and classifier (the stream's probabilities and
        model are replaced at every shot level, so the model id is in the key).
        """
        cache = s.extra.setdefault("_routed_cache", {})
        key = self._key(base_init) + (self.routing, id(s.model), id(s.probs))
        if key not in cache:
            cache[key] = self._routed_impl(s, base_init)
        return cache[key]

    def _routed_impl(self, s: StreamSet, base_init=None):
        mask_out, comp, artifact = self._detect(s, base_init)
        mask = ~mask_out
        n_ok = mask.sum(-1)
        probs = s.probs.astype(np.float64)
        touched = mask_out.any(-1) | (comp != 0).any(-1)
        if not self.routing:
            touched &= False
        need = touched & (n_ok >= 1)
        if need.any():
            f = s.feat[need].astype(np.float32).copy()
            f[..., 0] -= comp[need].astype(np.float32)
            f[..., 1] -= comp[need].astype(np.float32)
            probs = probs.copy()
            probs[need] = s.model.predict_proba(f, mask[need].astype(np.float32))
        return probs, mask_out, artifact, need

    def _score(self, s: StreamSet, base_init):
        K, T, n = s.probs.shape
        C = s.feat.shape[2]
        probs, mask_out, artifact, need = self.routed(s, base_init)
        mask = ~mask_out
        n_ok = mask.sum(-1)
        bad = n_ok < self.min_ok_frac * C
        if self.fast_halt:
            bad = bad | artifact
        out = np.empty_like(probs)
        out_plain = np.empty_like(probs) if self.combine else None
        plain = s.probs.astype(np.float64)
        prev = probs[:, 0].copy()
        prev_plain = plain[:, 0].copy()
        prev_mask = mask[:, 0].copy()
        hold_left = np.zeros(K, np.int64)
        held = np.zeros((K, T), bool)
        for t in range(T):
            p = probs[:, t]
            if self.ema:
                changed = (mask[:, t] != prev_mask).any(-1)
                sm = np.where(changed[:, None], p, self.ema_keep * prev + (1 - self.ema_keep) * p)
                if out_plain is not None:
                    prev_plain = self.ema_keep * prev_plain + (1 - self.ema_keep) * plain[:, t] if t else plain[:, 0]
            else:
                sm = p
                prev_plain = plain[:, t]
            out[:, t] = sm
            if out_plain is not None:
                out_plain[:, t] = prev_plain
            prev, prev_mask = sm, mask[:, t]
            hold_left = np.where(bad[:, t], self.hold, np.maximum(hold_left - 1, 0))
            held[:, t] = bad[:, t] | ((hold_left > 0) & self.fast_halt)
        score = out.max(-1)
        if self.combine == "min":
            # routed windows keep the lower of the routed and all-channel confidences
            score = np.where(need, np.minimum(score, out_plain.max(-1)), score)
        elif self.combine == "agree":
            # routed windows whose routed intent differs from the all-channel intent are halved
            score = np.where(need & (out.argmax(-1) != out_plain.argmax(-1)), 0.5 * score, score)
        if self.health:
            score = score * (n_ok / C)
        if self.dev_mode == "soft":
            score = score * (1.0 - self._dev_frac)
        if self.dispersion:
            disp = _dispersion(s.feat, mask_out)
            score = np.where(disp > self.disp_cut, self.disp_penalty * score, score)
        score = np.where(held, self.penalty * score, score)
        return score, out.argmax(-1)

    def _cal_score(self, st: StreamSet) -> NDArray:
        """Clean-condition score of a calibration subject; with the consensus detector at k > 0 its residual is
        centred on that subject's own clean median, as the person's is at deployment."""
        if not self.xpred or self.xp_off is None:
            return self._score(st, None)[0][0]
        keep = self.xp_off
        self.xp_off = np.median(xpred_residual(st.feat[0], self.xp_a, self.xp_b), axis=0)
        try:
            return self._score(st, None)[0][0]
        finally:
            self.xp_off = keep

    def decide(self, s):
        score, pred = self._score(s, self.base_init)
        acc = score[:, None, :] >= self._grid[None, :, None]
        return acc, pred[:, None, :]


def main_methods() -> list[Method]:
    """Published baselines, Limen v1 and the final Limen v2."""
    return [Plain(), MSP(), LAC(), APS(), GateVote(), GateVote(fixed_tau=0.65), LimenV1(), LimenV2()]


def default_methods() -> list[Method]:
    """Main methods plus the Limen v2 ablations (one idea removed or added at a time)."""
    return main_methods() + [
        LimenV2(routing=False, name="limen_v2-no_routing"),
        LimenV2(ema=False, name="limen_v2-no_ema"),
        LimenV2(health=False, name="limen_v2-no_health"),
        LimenV2(detector=False, health=False, name="limen_v2-no_detector"),
        LimenV2(fast_halt=True, name="limen_v2+fast_halt"),
        LimenV2(dev_mode="comp", name="limen_v2+own_baseline"),
        LimenV2(rail_mask=True, name="limen_v2+rail_mask"),
        LimenV2(dispersion=True, name="limen_v2+dispersion"),
        LimenV2(xpred=True, name="limen_v2+xpred"),
        LimenV2(xpred=True, onecls=False, name="limen_v2-onecls+xpred"),
    ]

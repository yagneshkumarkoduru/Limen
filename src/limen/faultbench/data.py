"""Dataset loaders for FaultBench.

Each loader returns, per subject, a list of :class:`Trial` objects in
recording order. A trial is a contiguous raw EMG block with a per-sample
label, the repetition index it belongs to, and the sampling rate.

Datasets (none are redistributed; pass the root directory explicitly):

- ``db5``: NinaPro DB5 (Pizzolato et al., PLOS One 2017), exercise 2
  (17 movements + rest), two Myo armbands, 16 channels, 200 Hz, 6
  repetitions. A trial is one movement repetition plus 1 s of the
  surrounding rest on each side; rest samples carry the rest label.
- ``grabmyo``: GRABMyo 1.1.0 (Pradhan et al., Sci Data 2022; PhysioNet open
  access; the PhysioNet page lists CC BY 4.0 and the bundled readme ODC-BY
  1.0), session 1, 43 participants, 16 gestures + rest (gesture 17), 16
  forearm + 12 wrist bipolar channels, recorded at 2048 Hz and decimated
  here by 2 to 1024 Hz (zero-phase FIR anti-alias filter; the recording band
  is below 500 Hz), 7 trials of 5 s each.
- ``uci``: UCI "sEMG for Basic Hand Movements" Database 1 (Sapsanis et al.
  2013, CC BY 4.0), 5 subjects, 6 grasps, 2 channels, 500 Hz, 30 trials of
  6 s. Not to be confused with the 36-subject "UCI-EMG" set used by EMGBench.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass
class Trial:
    emg: NDArray[np.float32]  # [T, C]
    labels: NDArray[np.int16]  # [T] per-sample class index
    rep: int
    fs: float


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    fs: float
    n_channels: int
    class_names: tuple[str, ...]
    rest_class: int | None
    subjects: tuple[str, ...]
    test_reps: tuple[int, ...]
    shot_reps: tuple[int, ...]  # pool from which k-shot calibration reps are drawn, in order
    window_s: float = 0.25
    stride_s: float = 0.10
    onset_s: float = 1.0  # fault onset inside each test trial

    @property
    def n_classes(self) -> int:
        return len(self.class_names)


DB5_SPEC = DatasetSpec(
    name="db5",
    fs=200.0,
    n_channels=16,
    class_names=("rest",) + tuple(f"e2_m{i}" for i in range(1, 18)),
    rest_class=0,
    subjects=tuple(f"s{i}" for i in range(1, 11)),
    test_reps=(6,),
    shot_reps=(1, 2, 3, 4, 5),
)

GRABMYO_SPEC = DatasetSpec(
    name="grabmyo",
    fs=1024.0,
    n_channels=28,
    class_names=tuple(f"g{i}" for i in range(1, 17)) + ("rest",),
    rest_class=16,
    subjects=tuple(f"p{i}" for i in range(1, 44)),
    test_reps=(6, 7),
    shot_reps=(1, 2, 3, 4, 5),
)

UCI_SPEC = DatasetSpec(
    name="uci",
    fs=500.0,
    n_channels=2,
    class_names=("cyl", "hook", "tip", "palm", "spher", "lat"),
    rest_class=None,
    subjects=("female_1", "female_2", "female_3", "male_1", "male_2"),
    test_reps=tuple(range(21, 31)),
    shot_reps=(1, 2, 3, 4, 5),
)

# Development variant: all design choices of the in-house methods were made on
# DB5 with repetition 5 as the test repetition (shots from 1-4); repetition 6
# of the held-out subject is never read in this variant, and it is the test
# repetition of the reported ``db5`` protocol.
# Hyser PR (Jiang et al., IEEE TBME 2021; PhysioNet hd-semg 2.0.0, ODC-BY 1.0): 20 subjects, 2 days,
# 34 gestures, four 8x8 arrays at 2048 Hz. Used here: the 1 s "dynamic" trials of the pattern-recognition
# set (preprocessed files), repetition = order of a gesture's trial within the session, and a 64-channel
# subset (rows and columns 1, 3, 5, 7 of every array) to keep the per-channel feature vector tractable.
HYSER_SPEC = DatasetSpec(
    name="hyser",
    fs=2048.0,
    n_channels=64,
    class_names=tuple(f"g{i}" for i in range(1, 35)),
    rest_class=None,
    subjects=tuple(f"s{i:02d}" for i in range(1, 21)),
    test_reps=(5, 6),
    shot_reps=(1, 2, 3, 4),
)

DB5DEV_SPEC = dataclasses.replace(DB5_SPEC, name="db5dev", test_reps=(5,), shot_reps=(1, 2, 3, 4))

SPECS = {s.name: s for s in (DB5_SPEC, DB5DEV_SPEC, GRABMYO_SPEC, UCI_SPEC, HYSER_SPEC)}


# ---------------------------------------------------------------------------
# NinaPro DB5
# ---------------------------------------------------------------------------

def load_db5_subject(root: Path, subject: str) -> list[Trial]:
    from scipy.io import loadmat

    idx = int(subject[1:])
    mat = loadmat(str(Path(root) / f"s{idx}" / f"S{idx}_E2_A1.mat"))
    emg = np.asarray(mat["emg"], dtype=np.float32)
    restim = np.asarray(mat["restimulus"]).ravel().astype(np.int16)
    rerep = np.asarray(mat["rerepetition"]).ravel().astype(np.int16)
    fs = float(np.asarray(mat["frequency"]).ravel()[0])
    pad = int(round(1.0 * fs))
    active = restim > 0
    edges = np.flatnonzero(np.diff(active.astype(np.int8)) != 0) + 1
    starts = [0] + edges.tolist()
    ends = edges.tolist() + [len(restim)]
    trials: list[Trial] = []
    for s, e in zip(starts, ends):
        if not active[s]:
            continue
        movement = int(restim[s])
        rep = int(rerep[s])
        if rep < 1:
            continue
        lo, hi = max(0, s - pad), min(len(restim), e + pad)
        labels = restim[lo:hi].copy()
        # If a neighbouring movement falls inside the pad, cut the segment
        # at it so every trial holds one movement and rest only.
        foreign = np.flatnonzero((labels > 0) & (labels != movement))
        if foreign.size:
            before = foreign[foreign < (s - lo)]
            after = foreign[foreign >= (s - lo)]
            new_lo = lo + int(before[-1]) + 1 if before.size else lo
            new_hi = lo + int(after[0]) if after.size else hi
            lo, hi = new_lo, new_hi
            labels = restim[lo:hi].copy()
        trials.append(Trial(emg=emg[lo:hi].copy(), labels=labels, rep=rep, fs=fs))
    return trials


# ---------------------------------------------------------------------------
# GRABMyo (WFDB format 16)
# ---------------------------------------------------------------------------

_HEA_SIGNAL = re.compile(r"^(\S+)\s+16\s+([0-9.eE+-]+)\((-?\d+)\)/m?V\s+\S+\s+\S+\s+\S+\s+\S+\s+\S+\s+(\S+)")


def read_wfdb16(hea_path: Path) -> tuple[NDArray[np.float32], list[str], float]:
    lines = [ln.strip() for ln in Path(hea_path).read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    head = lines[0].split()
    n_sig, fs, n_samp = int(head[1]), float(head[2]), int(head[3])
    gains, baselines, names = [], [], []
    dat_name = None
    for ln in lines[1 : 1 + n_sig]:
        m = _HEA_SIGNAL.match(ln)
        if m is None:
            raise ValueError(f"unsupported header line: {ln}")
        dat_name = m.group(1)
        gains.append(float(m.group(2)))
        baselines.append(int(m.group(3)))
        names.append(m.group(4))
    raw = np.fromfile(Path(hea_path).parent / dat_name, dtype="<i2")
    raw = raw[: n_samp * n_sig].reshape(n_samp, n_sig).astype(np.float32)
    phys = (raw - np.asarray(baselines, np.float32)) / np.asarray(gains, np.float32)
    return phys, names, fs


GRABMYO_CHANNELS = tuple(f"F{i}" for i in range(1, 17)) + tuple(f"W{i}" for i in range(1, 13))


def load_grabmyo_subject(root: Path, subject: str, session: int = 1) -> list[Trial]:
    from scipy.signal import decimate

    pid = int(subject[1:])
    folder = Path(root) / f"Session{session}" / f"session{session}_participant{pid}"
    trials: list[Trial] = []
    for trial in range(1, 8):
        for gesture in range(1, 18):
            hea = folder / f"session{session}_participant{pid}_gesture{gesture}_trial{trial}.hea"
            phys, names, fs = read_wfdb16(hea)
            cols = [names.index(ch) for ch in GRABMYO_CHANNELS]
            emg = decimate(phys[:, cols].astype(np.float64), 2, ftype="fir", axis=0, zero_phase=True).astype(np.float32)
            labels = np.full(emg.shape[0], gesture - 1, dtype=np.int16)
            trials.append(Trial(emg=np.ascontiguousarray(emg), labels=labels, rep=trial, fs=fs / 2.0))
    return trials


# ---------------------------------------------------------------------------
# UCI 5-subject set
# ---------------------------------------------------------------------------

def load_uci_subject(root: Path, subject: str) -> list[Trial]:
    from scipy.io import loadmat

    mat = loadmat(str(Path(root) / f"{subject}.mat"))
    per_gesture = []
    for g, name in enumerate(UCI_SPEC.class_names):
        ch1 = np.asarray(mat[f"{name}_ch1"], dtype=np.float64)
        ch2 = np.asarray(mat[f"{name}_ch2"], dtype=np.float64)
        per_gesture.append((g, ch1, ch2))
    trials: list[Trial] = []
    n_trials = per_gesture[0][1].shape[0]
    for t in range(n_trials):
        for g, ch1, ch2 in per_gesture:
            emg = (np.stack([ch1[t], ch2[t]], axis=1) * 1e6).astype(np.float32)  # volts -> microvolts
            trials.append(Trial(emg=emg, labels=np.full(emg.shape[0], g, np.int16), rep=t + 1, fs=UCI_SPEC.fs))
    return trials


HYSER_CHANNELS = tuple(f"{a}-{i}-{j}" for a in ("ED", "EP", "FD", "FP") for i in (1, 3, 5, 7) for j in (1, 3, 5, 7))


def load_hyser_subject(root: Path, subject: str, session: int = 1) -> list[Trial]:
    folder = Path(root) / "pr_dataset" / f"subject{int(subject[1:]):02d}_session{session}"
    labels = [int(x) for x in (folder / "label_dynamic.txt").read_text().strip().split(",")]
    seen: dict[int, int] = {}
    trials: list[Trial] = []
    for i, g in enumerate(labels):
        seen[g] = seen.get(g, 0) + 1
        phys, names, fs = read_wfdb16(folder / f"dynamic_preprocess_sample{i + 1}.hea")
        cols = [names.index(ch) for ch in HYSER_CHANNELS]
        emg = np.ascontiguousarray(phys[:, cols], dtype=np.float32)
        trials.append(Trial(emg=emg, labels=np.full(emg.shape[0], g - 1, np.int16), rep=seen[g], fs=fs))
    return trials


def load_subject(spec: DatasetSpec, root: Path, subject: str) -> list[Trial]:
    if spec.name in ("db5", "db5dev"):
        return load_db5_subject(root, subject)
    if spec.name == "grabmyo":
        return load_grabmyo_subject(root, subject)
    if spec.name == "uci":
        return load_uci_subject(root, subject)
    raise ValueError(spec.name)

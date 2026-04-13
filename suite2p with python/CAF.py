# calcium_Analysisi_functions
from __future__ import annotations

"""
Optimized calcium imaging analysis pipeline
==========================================

This script is a sectioned Python pipeline based on your MATLAB workflow,
but with a few upgrades:

1) It keeps the same high-level structure: compile recordings -> compute dF/F
   -> split left/right + top/bottom -> select episodes -> review episodes.
2) It uses spatial coordinates to split regions, instead of ROI index order.
3) It supports validation after every section.
4) It adds optional automatic episode proposals before manual confirmation.
5) It keeps outputs in easy-to-inspect Python dictionaries and DataFrames.

Expected inputs per recording folder
------------------------------------
Each recording folder should contain:
- one Results.csv from Fiji multi-measure
- one ImageJ ROI zip file
- one metadata txt file with lines containing 'ElapsedTime-ms'

Install
-------
pip install numpy pandas scipy matplotlib roifile tqdm

Optional
--------
If you want deconvolution later, we can add OASIS/CaImAn in a second pass.
This first optimized version focuses on a robust, verifiable workflow.
"""

from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Iterable
import json
import math
import warnings

import numpy as np
import pandas as pd
from scipy import signal, ndimage
from scipy.interpolate import UnivariateSpline
import matplotlib.pyplot as plt
from matplotlib.widgets import SpanSelector
from tqdm import tqdm

try:
    from roifile import roiread, ImagejRoi
except ImportError as e:
    raise ImportError(
        "roifile is required. Install with: pip install roifile"
    ) from e


# ============================================================================
# SECTION 0. SETTINGS
# Edit this block first, then run the file section by section.
# ============================================================================

# dF/F settings
BASELINE_PERCENTILE = 10.0
SMOOTH_BASELINE_SECONDS = 20.0
MIN_BASELINE = 1e-6

# Auto-episode proposal settings
AUTO_EPISODE_USE = True
AUTO_Z_THRESHOLD = 2.0
AUTO_MIN_DURATION_SEC = 1.0
AUTO_GAP_MERGE_SEC = 0.5

# Interactive behavior
SHOW_PLOTS = True
SAVE_DEBUG_FIGURES = True


# ============================================================================
# SECTION 1. DATA MODELS
# These help keep each recording structured and easy to inspect.
# ============================================================================
@dataclass
class Recording:
    motherfile: str
    folder: str

    c_raw: np.ndarray
    roi_x: np.ndarray
    roi_y: np.ndarray

    recording_id: str | None = None   # ⭐ 新增
    fish_id: str | None = None        # ⭐ 新增

    fs: float | None = None
    time_s: np.ndarray | None = None

    delta_ff: np.ndarray | None = None
    detrended: np.ndarray | None = None
    denoised: np.ndarray | None = None


    roi_labels: list[set[str]] = field(default_factory=list)  # 1st ROI：{"mn", "pmn", "left"}
    named_masks: dict[str, np.ndarray] = field(default_factory=dict) # "mn" ->  ROI 1,3,6,8...
    label_geometries: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    notes: dict[str, Any] = field(default_factory=dict)

@dataclass
class Episode:
    recording_index: int
    motherfile: str
    age_hpf: float | None
    fs: float
    start_idx: int
    end_idx: int
    start_s: float
    end_s: float

    roi_x: np.ndarray
    roi_y: np.ndarray

    c_raw: np.ndarray
    delta_ff: np.ndarray
    detrended: np.ndarray
    denoised: np.ndarray

    stimulus: int | None = None
    animal_idx: int | None = None

    roi_labels: list[set[str]] | None = None
    named_masks: dict[str, np.ndarray] = field(default_factory=dict)

# ============================================================================
# SECTION 2. FILE DISCOVERY
# Suite2p version: find folders that contain suite2p outputs
# ============================================================================

def find_suite2p_recordings(root_dir: Path) -> list[dict[str, Path]]:
    """
    Recursively find Suite2p output folders.

    A valid Suite2p recording folder is defined here as a folder containing:
    - F.npy
    - stat.npy
    - ops.npy

    Optional files:
    - Fneu.npy
    - iscell.npy
    - spks.npy

    Returns
    -------
    recordings : list of dict
        Each dict contains paths for one Suite2p recording, e.g.
        {
            "suite2p_dir": Path(...),
            "F": Path(...),
            "stat": Path(...),
            "ops": Path(...),
            "Fneu": Path(...) or None,
            "iscell": Path(...) or None,
            "spks": Path(...) or None,
        }
    """
    root_dir = Path(root_dir)
    recordings = []

    # search every folder once
    for folder in root_dir.rglob("*"):
        if not folder.is_dir():
            continue

        f_path = folder / "F.npy"
        stat_path = folder / "stat.npy"
        ops_path = folder / "ops.npy"

        # minimal requirement for a valid Suite2p output folder
        if not (f_path.exists() and stat_path.exists() and ops_path.exists()):
            continue

        fneu_path = folder / "Fneu.npy"
        iscell_path = folder / "iscell.npy"
        spks_path = folder / "spks.npy"

        recordings.append(
            {
                "suite2p_dir": folder,
                "F": f_path,
                "stat": stat_path,
                "ops": ops_path,
                "Fneu": fneu_path if fneu_path.exists() else None,
                "iscell": iscell_path if iscell_path.exists() else None,
                "spks": spks_path if spks_path.exists() else None,
            }
        )

    # sort for reproducibility
    recordings = sorted(recordings, key=lambda x: str(x["suite2p_dir"]).lower())
    return recordings

def summarize_suite2p_recordings(found: list[dict[str, Path]]) -> pd.DataFrame:
    """
    Quick summary table for discovered Suite2p folders.
    """
    rows = []
    for i, rec in enumerate(found):
        rows.append(
            {
                "recording_index": i,
                "suite2p_dir": str(rec["suite2p_dir"]),
                "has_F": rec["F"] is not None,
                "has_Fneu": rec["Fneu"] is not None,
                "has_stat": rec["stat"] is not None,
                "has_iscell": rec["iscell"] is not None,
                "has_ops": rec["ops"] is not None,
                "has_spks": rec["spks"] is not None,
            }
        )
    return pd.DataFrame(rows)
# ============================================================================
# SECTION 3A. READING  SUITE2P TRACES
# trace_mode="raw" :  c_raw = F
# trace_mode="corrected", c_raw = F - 0.7 * Fneu (recommended)
# ============================================================================

def read_suite2p_traces(
    f_path: Path,
    fneu_path: Path | None = None,
    iscell_path: Path | None = None,
    use_iscell: bool = True,
    neuropil_coeff: float = 0.7,
    trace_mode: str = "corrected",
) -> np.ndarray:
    """
    Read Suite2p fluorescence traces and return c_raw with shape (n_cells, n_frames).

    Parameters
    ----------
    f_path : Path
        Path to F.npy
    fneu_path : Path | None
        Path to Fneu.npy. Required if trace_mode='corrected'
    iscell_path : Path | None
        Path to iscell.npy
    use_iscell : bool
        If True, keep only ROIs with iscell[:, 0] == 1
    neuropil_coeff : float
        Coefficient for neuropil subtraction:
            corrected_trace = F - neuropil_coeff * Fneu
    trace_mode : str
        One of:
        - 'raw'       -> use F
        - 'corrected' -> use F - neuropil_coeff * Fneu

    Returns
    -------
    c_raw : np.ndarray
        Shape (n_kept_cells, n_frames)
    """
    F = np.load(f_path).astype(float)

    if F.ndim != 2:
        raise ValueError(f"F.npy should be 2D, got shape {F.shape}")

    if trace_mode not in {"raw", "corrected"}:
        raise ValueError("trace_mode must be 'raw' or 'corrected'")

    if trace_mode == "raw":
        c_raw = F

    else:
        if fneu_path is None or not Path(fneu_path).exists():
            raise ValueError(
                "trace_mode='corrected' requires a valid Fneu.npy path"
            )

        Fneu = np.load(fneu_path).astype(float)

        if Fneu.shape != F.shape:
            raise ValueError(
                f"Fneu.npy shape {Fneu.shape} does not match F.npy shape {F.shape}"
            )

        c_raw = F - neuropil_coeff * Fneu

    # apply iscell filtering if requested
    if use_iscell:
        if iscell_path is None or not Path(iscell_path).exists():
            raise ValueError(
                "use_iscell=True but iscell.npy path is missing"
            )

        iscell = np.load(iscell_path)

        if iscell.ndim != 2 or iscell.shape[1] < 1:
            raise ValueError(
                f"iscell.npy should have shape (n_rois, >=1), got {iscell.shape}"
            )

        keep_mask = iscell[:, 0].astype(bool)

        if len(keep_mask) != c_raw.shape[0]:
            raise ValueError(
                f"iscell length {len(keep_mask)} does not match trace count {c_raw.shape[0]}"
            )

        c_raw = c_raw[keep_mask, :]

    return c_raw


def get_suite2p_keep_mask(
    n_rois: int,
    iscell_path: Path | None = None,
    use_iscell: bool = True,
) -> np.ndarray:
    """
    Return boolean mask of kept ROIs.
    Useful so the same filtering can be applied to stat.npy-derived coordinates.
    """
    if not use_iscell:
        return np.ones(n_rois, dtype=bool)

    if iscell_path is None or not Path(iscell_path).exists():
        raise ValueError("use_iscell=True but iscell.npy path is missing")

    iscell = np.load(iscell_path)

    if iscell.ndim != 2 or iscell.shape[1] < 1:
        raise ValueError(
            f"iscell.npy should have shape (n_rois, >=1), got {iscell.shape}"
        )

    keep_mask = iscell[:, 0].astype(bool)

    if len(keep_mask) != n_rois:
        raise ValueError(
            f"iscell length {len(keep_mask)} does not match expected n_rois {n_rois}"
        )

    return keep_mask

# ============================================================================
# SECTION 3B. READING SUITE2P ROI CENTERS
# Replace Fiji ROI zip reading with Suite2p stat.npy reading.
# ============================================================================

def _suite2p_single_roi_center(stat_entry: dict) -> tuple[float, float]:
    """
    Compute ROI center from one Suite2p stat entry.

    Priority:
    1) use 'med' if available
    2) otherwise use mean of xpix / ypix

    Returns
    -------
    x_center, y_center : float, float
    """
    # Most Suite2p stat entries contain 'med'
    if "med" in stat_entry and stat_entry["med"] is not None:
        med = np.asarray(stat_entry["med"]).astype(float).ravel()
        if med.size >= 2:
            # Suite2p med is usually [y, x]
            y_center = float(med[0])
            x_center = float(med[1])
            return x_center, y_center

    # Fallback: compute centroid from pixels
    if "xpix" in stat_entry and "ypix" in stat_entry:
        xpix = np.asarray(stat_entry["xpix"]).astype(float)
        ypix = np.asarray(stat_entry["ypix"]).astype(float)

        if xpix.size == 0 or ypix.size == 0:
            raise ValueError("Empty xpix/ypix in stat entry")

        x_center = float(np.mean(xpix))
        y_center = float(np.mean(ypix))
        return x_center, y_center

    raise ValueError("Could not determine ROI center from stat entry")


def read_suite2p_roi_centers(
    stat_path: Path,
    iscell_path: Path | None = None,
    use_iscell: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Read Suite2p stat.npy and return ROI centers.

    Parameters
    ----------
    stat_path : Path
        Path to stat.npy
    iscell_path : Path | None
        Path to iscell.npy
    use_iscell : bool
        If True, keep only ROIs with iscell[:, 0] == 1

    Returns
    -------
    roi_x : np.ndarray
        Shape (n_kept_cells,)
    roi_y : np.ndarray
        Shape (n_kept_cells,)
    """
    stat = np.load(stat_path, allow_pickle=True)

    # stat.npy is usually an object array of dict-like entries
    n_rois = len(stat)

    roi_x = np.zeros(n_rois, dtype=float)
    roi_y = np.zeros(n_rois, dtype=float)

    for i, entry in enumerate(stat):
        # entry may be a numpy void-like object or a dict-like object
        if hasattr(entry, "item"):
            try:
                entry = entry.item()
            except Exception:
                pass

        x_center, y_center = _suite2p_single_roi_center(entry)
        roi_x[i] = x_center
        roi_y[i] = y_center

    keep_mask = get_suite2p_keep_mask(
        n_rois=n_rois,
        iscell_path=iscell_path,
        use_iscell=use_iscell,
    )

    roi_x = roi_x[keep_mask]
    roi_y = roi_y[keep_mask]

    return roi_x, roi_y

# ============================================================================
# SECTION 3C. READING SUITE2P METADATA
# Read fs and optional metadata from ops.npy
# ============================================================================

def read_suite2p_ops(ops_path: Path) -> dict:
    """
    Read Suite2p ops.npy and return it as a Python dict.
    """
    ops = np.load(ops_path, allow_pickle=True)

    # Suite2p ops.npy is usually a 0-d object array containing one dict
    if isinstance(ops, np.ndarray) and ops.shape == ():
        ops = ops.item()

    if not isinstance(ops, dict):
        raise ValueError(f"ops.npy did not load as dict, got type {type(ops)}")

    return ops


def read_suite2p_fs(ops_path: Path, fallback_fs: float | None = None) -> float:
    """
    Read sampling rate fs from Suite2p ops.npy.

    Parameters
    ----------
    ops_path : Path
        Path to ops.npy
    fallback_fs : float | None
        If fs is missing from ops, use this fallback.

    Returns
    -------
    fs : float
    """
    ops = read_suite2p_ops(ops_path)

    if "fs" in ops and ops["fs"] is not None:
        return float(ops["fs"])

    if fallback_fs is not None:
        warnings.warn(
            f"'fs' not found in {ops_path}. Using fallback_fs={fallback_fs}."
        )
        return float(fallback_fs)

    raise ValueError(f"'fs' not found in {ops_path} and no fallback_fs provided")
    
# ============================================================================
# SECTION 3D. COMPILE RECORDINGS
# Suite2p-only version
# ============================================================================

def compile_recordings(
    root_dir: Path,
    use_iscell: bool = True,
    neuropil_coeff: float = 0.7,
    trace_mode: str = "corrected",
    fallback_fs: float | None = None,
) -> list[Recording]:
    """
    Compile Suite2p output folders into a list of Recording objects.

    Parameters
    ----------
    root_dir : Path
        Root folder to search recursively.
    use_iscell : bool
        If True, keep only ROIs where iscell[:, 0] == 1.
    neuropil_coeff : float
        Used when trace_mode='corrected'.
    trace_mode : str
        'raw' or 'corrected'
    fallback_fs : float | None
        Used only if ops.npy does not contain fs.

    Returns
    -------
    recordings : list[Recording]
    """
    found = find_suite2p_recordings(root_dir)
    recordings = []

    for rec_info in tqdm(found, desc="Compiling Suite2p recordings"):
        suite2p_dir = rec_info["suite2p_dir"]

        try:
            c_raw = read_suite2p_traces(
                f_path=rec_info["F"],
                fneu_path=rec_info["Fneu"],
                iscell_path=rec_info["iscell"],
                use_iscell=use_iscell,
                neuropil_coeff=neuropil_coeff,
                trace_mode=trace_mode,
            )

            roi_x, roi_y = read_suite2p_roi_centers(
                stat_path=rec_info["stat"],
                iscell_path=rec_info["iscell"],
                use_iscell=use_iscell,
            )

            fs = read_suite2p_fs(
                ops_path=rec_info["ops"],
                fallback_fs=fallback_fs,
            )

            if c_raw.shape[0] != len(roi_x) or c_raw.shape[0] != len(roi_y):
                raise ValueError(
                    f"Mismatch after filtering in {suite2p_dir}: "
                    f"c_raw rows={c_raw.shape[0]}, roi_x={len(roi_x)}, roi_y={len(roi_y)}"
                )
            n_cells = c_raw.shape[0]

            recordings.append(
                Recording(
                    motherfile=str(suite2p_dir),
                    folder=str(suite2p_dir),
                    c_raw=c_raw,
                    roi_x=roi_x,
                    roi_y=roi_y,
                    fs=fs,

                    roi_labels=[set() for _ in range(n_cells)],
                    named_masks={},
                    label_geometries={},
           
                    notes={
                        "source": "suite2p",
                        "suite2p_dir": str(suite2p_dir),
                        "F_path": str(rec_info["F"]),
                        "Fneu_path": None if rec_info["Fneu"] is None else str(rec_info["Fneu"]),
                        "iscell_path": None if rec_info["iscell"] is None else str(rec_info["iscell"]),
                        "stat_path": str(rec_info["stat"]),
                        "ops_path": str(rec_info["ops"]),
                        "use_iscell": bool(use_iscell),
                        "trace_mode": str(trace_mode),
                        "neuropil_coeff": float(neuropil_coeff),
                    },
                )
            )

        except Exception as e:
            warnings.warn(f"Skipping Suite2p folder {suite2p_dir} due to error: {e}")

    return recordings
# ============================================================================
# SECTION 4. VALIDATION OF COMPILED DATA
# Run this after compile_recordings to verify every recording looks sane.
# ============================================================================

'''
这是一个 list[Recording]。

每个 Recording 里至少会有：

c_raw: (n_cells, n_frames) 的信号矩阵
roi_x, roi_y: 每个 ROI 的空间坐标
fs: 采样率
folder/motherfile: 这个 recording 的来源目录
notes: 记录这次是怎么读入的，比如有没有用 iscell、有没有做 F - 0.7*Fneu
'''

def summarize_recordings(recordings: list[Recording]) -> pd.DataFrame:
    rows = []
    for i, rec in enumerate(recordings):
        rows.append(
            {
                "recording_index": i,
                "motherfile": rec.motherfile,
                "n_cells": rec.c_raw.shape[0],
                "n_frames": rec.c_raw.shape[1],
                "x_min": float(np.min(rec.roi_x)),
                "x_max": float(np.max(rec.roi_x)),
                "y_min": float(np.min(rec.roi_y)),
                "y_max": float(np.max(rec.roi_y)),
            }
        )
    return pd.DataFrame(rows)


def plot_recording_overview(rec: Recording, recording_index: int) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(rec.roi_x, label="ROIx")
    axes[0].plot(rec.roi_y, label="ROIy")
    axes[0].legend()
    axes[0].set_title(f"Recording {recording_index}: ROI coordinates")

    axes[1].scatter(rec.roi_x, rec.roi_y, s=25)
    axes[1].invert_yaxis()
    axes[1].set_title("ROI centers")

    preview_n = min(10, rec.c_raw.shape[0])
    x = np.arange(rec.c_raw.shape[1])
    for k in range(preview_n):
        axes[2].plot(x, rec.c_raw[k] + 50 * k, lw=0.7)
    axes[2].set_title("Raw signal preview")
    axes[2].set_xlabel("frame")

    fig.tight_layout()
    plt.show(block=False)


# ============================================================================
# SECTION 5. TIME AXIS (用 fs 把 frame 转成时间轴)
# Use fs already stored in each Recording
# ============================================================================

def attach_time_axis(recordings: list[Recording]) -> None:
    """
    Build time axis for each recording using rec.fs.

    Requires
    --------
    rec.fs must already be set, e.g. from Suite2p ops.npy
    """
    for rec in recordings:
        if rec.fs is None or rec.fs <= 0:
            raise ValueError(
                f"Recording {rec.folder} has invalid fs={rec.fs}. "
                "Make sure fs was loaded from ops.npy."
            )

        dt_s = 1.0 / float(rec.fs)
        rec.time_s = np.arange(rec.c_raw.shape[1], dtype=float) * dt_s


# ============================================================================
# SECTION 6. DETREND + dF/F
# This replaces createCalFit with a robust baseline estimation.
# ============================================================================


def estimate_baseline(trace: np.ndarray, fs: float, smooth_seconds: float, percentile: float) -> np.ndarray:
    """
    Robust baseline:
    1) running percentile to resist transients
    2) Gaussian smoothing for slow drift / bleaching
    """
    if len(trace) < 5:
        return np.full_like(trace, np.nanmedian(trace))

    window = max(5, int(round(fs * smooth_seconds)))
    if window % 2 == 0:
        window += 1

    # running percentile via pandas for convenience and edge handling
    s = pd.Series(trace)
    baseline = s.rolling(window=window, center=True, min_periods=1).quantile(percentile / 100.0).to_numpy()

    sigma = max(1.0, window / 6.0)
    baseline = ndimage.gaussian_filter1d(baseline, sigma=sigma, mode="nearest")
    baseline = np.maximum(baseline, MIN_BASELINE)
    return baseline


def smooth_trace(trace: np.ndarray, fs: float) -> np.ndarray:
    sigma = max(1.0, fs * 0.2)
    return ndimage.gaussian_filter1d(trace, sigma=sigma, mode="nearest")


def compute_deltaff_for_recordings(recordings: list[Recording]) -> None:
    for rec in tqdm(recordings, desc="Computing dF/F"):
        assert rec.fs is not None, "Run attach_time_axis first"

        n_cells, n_frames = rec.c_raw.shape
        detrended = np.zeros_like(rec.c_raw, dtype=float)
        delta_ff = np.zeros_like(rec.c_raw, dtype=float)
        denoised = np.zeros_like(rec.c_raw, dtype=float)

        for i in range(n_cells):
            raw = rec.c_raw[i].astype(float)
            baseline = estimate_baseline(
                raw,
                fs=rec.fs,
                smooth_seconds=SMOOTH_BASELINE_SECONDS,
                percentile=BASELINE_PERCENTILE,
            )
            dff = (raw - baseline) / baseline
            detr = raw - baseline + np.nanmedian(baseline)
            filt = smooth_trace(dff, fs=rec.fs)

            detrended[i] = detr
            delta_ff[i] = dff
            denoised[i] = filt

        rec.detrended = detrended
        rec.delta_ff = delta_ff
        rec.denoised = denoised


# ============================================================================
# SECTION 7. VALIDATE dF/F
# Helps you check whether bleaching correction behaved as expected.
# ============================================================================


def plot_deltaff_validation(rec: Recording, recording_index: int, n_cells: int = 6, save_dir: Path | None = None) -> None:
    assert rec.time_s is not None and rec.delta_ff is not None and rec.detrended is not None

    n_cells = min(n_cells, rec.c_raw.shape[0])
    fig, axes = plt.subplots(n_cells, 1, figsize=(12, 2.2 * n_cells), sharex=True)
    if n_cells == 1:
        axes = [axes]

    for ax, idx in zip(axes, range(n_cells)):
        ax.plot(rec.time_s, rec.c_raw[idx], lw=0.8, label="raw")
        ax.plot(rec.time_s, rec.detrended[idx], lw=0.8, label="detrended")
        ax2 = ax.twinx()
        ax2.plot(rec.time_s, rec.delta_ff[idx], lw=0.8, alpha=0.7, label="dF/F")
        ax.set_ylabel(f"ROI {idx}")

    axes[0].set_title(f"Recording {recording_index}: raw vs detrended vs dF/F")
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    if save_dir is not None:
        fig.savefig(save_dir / f"recording_{recording_index:03d}_deltaff_validation.png", dpi=150)
    plt.show(block=False)

# ============================================================================
# SECTION 8. LABEL UTILITIES
# ============================================================================

def normalize_label_name(name: str) -> str:
    name = name.strip().lower().replace(" ", "_")
    return name


def add_label_to_indices(
    rec: Recording,
    label_name: str,
    indices: np.ndarray,
    geometry: dict[str, Any] | None = None,
) -> None:
    _ensure_label_structures(rec)
    label_name = normalize_label_name(label_name)
    idx = np.unique(np.asarray(indices, dtype=int))

    if label_name not in rec.named_masks:
        rec.named_masks[label_name] = idx
    else:
        rec.named_masks[label_name] = np.unique(
            np.concatenate([rec.named_masks[label_name], idx])
        )

    for i in idx:
        rec.roi_labels[i].add(label_name)

    if geometry is not None:
        rec.label_geometries.setdefault(label_name, []).append(geometry)


def get_label_indices(rec: Recording, label_name: str) -> np.ndarray:
    _ensure_label_structures(rec)
    label_name = normalize_label_name(label_name)
    return rec.named_masks.get(label_name, np.array([], dtype=int))

def list_label_names(rec: Recording) -> list[str]:
    _ensure_label_structures(rec)
    return sorted(rec.named_masks.keys())



# ============================================================================
# SECTION 9. INTERACTIVE POLYGON LABELING SESSION
# Draw polygon -> name it -> continue -> finish manually
# ============================================================================

from matplotlib.widgets import PolygonSelector, Button
from matplotlib.path import Path as MplPath
from matplotlib.patches import Polygon as MplPolygon


def _ensure_label_structures(rec: Recording) -> None:
    n_cells = len(rec.roi_x)

    if rec.roi_labels is None or len(rec.roi_labels) != n_cells:
        rec.roi_labels = [set() for _ in range(n_cells)]

    if rec.named_masks is None:
        rec.named_masks = {}

    if rec.label_geometries is None:
        rec.label_geometries = {}


def rebuild_named_masks(rec: Recording) -> None:
    """
    Rebuild named_masks from roi_labels.
    Always store index arrays, not boolean masks.
    """
    _ensure_label_structures(rec)

    all_labels = sorted({
        lab
        for labs in rec.roi_labels
        for lab in labs
    })

    rec.named_masks = {
        lab: np.array(
            [i for i, labs in enumerate(rec.roi_labels) if lab in labs],
            dtype=int
        )
        for lab in all_labels
    }


def _polygon_to_mask(rec: Recording, verts: np.ndarray) -> np.ndarray:
    """
    Convert polygon vertices to ROI mask.
    """
    pts = np.column_stack([rec.roi_x, rec.roi_y])
    poly_path = MplPath(verts)
    return poly_path.contains_points(pts)


def _remove_label_from_all_rois(rec: Recording, label: str) -> None:
    """
    Remove a label from all ROI label sets.
    """
    for labs in rec.roi_labels:
        labs.discard(label)



def _apply_single_label_polygon(rec: Recording, label: str, poly: np.ndarray) -> None:
    _ensure_label_structures(rec)
    label = normalize_label_name(label)

     # remove old label assignment first
    _remove_label_from_all_rois(rec, label)
    # assign new polygon
    idx = np.where(_polygon_to_mask(rec, poly))[0]
    for i in idx:
        rec.roi_labels[i].add(label)

    rec.label_geometries[label] = [
        {
            "method": "polygon",
            "points": np.asarray(poly, dtype=float),
        }
    ]

    rebuild_named_masks(rec)

def remove_label(rec: Recording, label: str) -> None:
    """
    Remove a saved label completely.
    """
    _ensure_label_structures(rec)

    _remove_label_from_all_rois(rec, label)

    if label in rec.named_masks:
        del rec.named_masks[label]

    if label in rec.label_geometries:
        del rec.label_geometries[label]

    rebuild_named_masks(rec)


def assign_polygon_labels_interactive(
    rec: Recording,
    recording_index: int | None = None,
) -> None:
    """
    Interactive session:
    draw polygon -> name it -> save -> continue drawing next one -> finish manually.

    Buttons
    -------
    Accept current
        Save current polygon and ask for a label name.
    Redraw current
        Clear current polygon and redraw it.
    Undo last saved
        Remove the most recently saved label in this session.
    Finish session
        End the whole session.

    Notes
    -----
    - Each saved label stores one polygon.
    - Reusing an existing label name overwrites that old label geometry.
    - ROIs may belong to multiple labels.
    """
    _ensure_label_structures(rec)

    # track saved labels in THIS session for undo
    session_saved_labels: list[str] = []

    current_verts: list[tuple[float, float]] = []
    current_preview_patch: MplPolygon | None = None
    finished = {"value": False}

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_axes([0.06, 0.10, 0.68, 0.84])

    ax_accept = fig.add_axes([0.78, 0.74, 0.18, 0.08])
    ax_redraw = fig.add_axes([0.78, 0.62, 0.18, 0.08])
    ax_undo = fig.add_axes([0.78, 0.50, 0.18, 0.08])
    ax_finish = fig.add_axes([0.78, 0.38, 0.18, 0.08])

    btn_accept = Button(ax_accept, "Accept current")
    btn_redraw = Button(ax_redraw, "Redraw current")
    btn_undo = Button(ax_undo, "Undo last saved")
    btn_finish = Button(ax_finish, "Finish session")

    base_scatter = ax.scatter(rec.roi_x, rec.roi_y, s=28, alpha=0.75)
    ax.invert_yaxis()
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    prefix = f"Recording {recording_index}: " if recording_index is not None else ""
    ax.set_title(
        f"{prefix}Polygon labeling session\n"
        "Draw polygon vertices, double-click to finish current polygon.\n"
        "Then choose Accept / Redraw / Undo / Finish."
    )

    info_text = ax.text(
        0.01, 0.01,
        "Current polygon: not ready",
        transform=ax.transAxes,
        fontsize=9,
        verticalalignment="bottom",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.75),
    )

    def redraw_saved_overlays():
        keep = current_preview_patch
        for patch in list(ax.patches):
            if keep is not None and patch is keep:
                continue
            try:
                patch.remove()
            except Exception:
                pass
    
        for label, geoms in rec.label_geometries.items():
            if geoms is None:
                continue
    
            for geom in geoms:
                if not isinstance(geom, dict):
                    print(f"Skipping invalid geometry for label '{label}': {geom}")
                    continue
    
                method = geom.get("method")
    
                if method == "polygon":
                    poly_arr = np.asarray(geom.get("points"), dtype=float)
    
                    if poly_arr.ndim != 2 or poly_arr.shape[1] != 2 or poly_arr.shape[0] < 3:
                        print(f"Skipping invalid polygon for label '{label}': {geom}")
                        continue
    
                    patch = MplPolygon(
                        poly_arr,
                        closed=True,
                        fill=False,
                        edgecolor="tab:red",
                        linewidth=1.8,
                        linestyle="-",
                        alpha=0.9,
                    )
                    ax.add_patch(patch)
    
                    cx = np.mean(poly_arr[:, 0])
                    cy = np.mean(poly_arr[:, 1])
                    ax.text(cx, cy, str(label), fontsize=9, ha="center", va="center")

        fig.canvas.draw_idle()

    def clear_current_preview():
        nonlocal current_preview_patch
        if current_preview_patch is not None:
            try:
                current_preview_patch.remove()
            except Exception:
                pass
            current_preview_patch = None

    def update_current_preview():
        nonlocal current_preview_patch
        clear_current_preview()

        if len(current_verts) >= 3:
            current_preview_patch = MplPolygon(
                np.asarray(current_verts, dtype=float),
                closed=True,
                fill=False,
                edgecolor="tab:blue",
                linewidth=2.2,
                linestyle="--",
                alpha=0.95,
            )
            ax.add_patch(current_preview_patch)
            info_text.set_text(f"Current polygon ready: {len(current_verts)} vertices")
        else:
            info_text.set_text(
                f"Current polygon: {len(current_verts)} vertices (need at least 3)"
            )

        fig.canvas.draw_idle()

    def onselect(verts):
        nonlocal current_verts
        current_verts = [
            (float(x), float(y))
            for x, y in verts
            if x is not None and y is not None
        ]
        update_current_preview()

    selector = PolygonSelector(
        ax,
        onselect,
        useblit=True,
        props=dict(color="tab:blue", linestyle="--", linewidth=2, alpha=0.9),
    )

    def accept_current(event):
        nonlocal current_verts

        if len(current_verts) < 3:
            print("Current polygon is not valid. Need at least 3 vertices.")
            return

        label = input("Enter label name for current polygon: ").strip()
        if not label:
            print("Empty label. Current polygon not saved.")
            return

        poly = np.asarray(current_verts, dtype=float)
        _apply_single_label_polygon(rec, label, poly)

        session_saved_labels.append(label)

        n_selected = int(len(rec.named_masks.get(label, np.array([], dtype=int))))
        print(f"Saved label '{label}' with {n_selected} ROIs.")

        # reset current polygon
        current_verts = []
        clear_current_preview()
        info_text.set_text("Current polygon: not ready")

        try:
            selector.clear()
        except Exception:
            pass

        redraw_saved_overlays()

    def redraw_current(event):
        nonlocal current_verts
        current_verts = []
        clear_current_preview()
        info_text.set_text("Current polygon cleared. Draw again.")
        try:
            selector.clear()
        except Exception:
            pass
        fig.canvas.draw_idle()
        print("Current polygon cleared. Please redraw.")

    def undo_last(event):
        if len(session_saved_labels) == 0:
            print("No saved label in this session to undo.")
            return

        last_label = session_saved_labels.pop()
        remove_label(rec, last_label)
        print(f"Removed last saved label: '{last_label}'")
        redraw_saved_overlays()

    def finish_session(event):
        finished["value"] = True
        plt.close(fig)

    btn_accept.on_clicked(accept_current)
    btn_redraw.on_clicked(redraw_current)
    btn_undo.on_clicked(undo_last)
    btn_finish.on_clicked(finish_session)

    # draw any pre-existing saved labels
    redraw_saved_overlays()

    plt.show(block=False)
    while plt.fignum_exists(fig.number) and not finished["value"]:
        plt.pause(0.1)

    rebuild_named_masks(rec)
    print("Polygon labeling session finished.")


def plot_named_groups(
    rec: Recording,
    recording_index: int | None = None,
    show_polygons: bool = True,
) -> None:
    """
    Plot ROI centers colored by labels.
    Multi-label ROIs are black x, unlabeled are gray.
    """
    _ensure_label_structures(rec)
    rebuild_named_masks(rec)

    fig, ax = plt.subplots(figsize=(8, 7))

    label_count_per_roi = np.array([len(x) for x in rec.roi_labels], dtype=int)
    unlabeled_mask = label_count_per_roi == 0
    multi_mask = label_count_per_roi >= 2

    if np.any(unlabeled_mask):
        ax.scatter(
            rec.roi_x[unlabeled_mask],
            rec.roi_y[unlabeled_mask],
            s=24,
            c="lightgray",
            label="unlabeled",
            alpha=0.8,
        )

    labels = sorted(rec.named_masks.keys(), key=str.lower)

    for label in labels:
        idx = rec.named_masks[label]
        single_idx = np.array([i for i in idx if len(rec.roi_labels[i]) == 1], dtype=int)
        if len(single_idx) == 0:
            continue

        ax.scatter(
            rec.roi_x[single_idx],
            rec.roi_y[single_idx],
            s=34,
            label=f"{label} ({len(idx)})",
            alpha=0.9,
        )

    if np.any(multi_mask):
        ax.scatter(
            rec.roi_x[multi_mask],
            rec.roi_y[multi_mask],
            s=40,
            c="black",
            marker="x",
            label=f"multi-label ({int(np.sum(multi_mask))})",
        )

    if show_polygons:
        for label, geoms in rec.label_geometries.items():
            for geom in geoms:
                if not isinstance(geom, dict):
                    continue
    
                if geom.get("method") == "polygon":
                    poly_arr = np.asarray(geom.get("points"), dtype=float)
    
                    if poly_arr.ndim != 2 or poly_arr.shape[1] != 2 or poly_arr.shape[0] < 3:
                        continue
    
                    patch = MplPolygon(
                        poly_arr,
                        closed=True,
                        fill=False,
                        linewidth=1.8,
                        linestyle="--",
                        alpha=0.9,
                    )
                    ax.add_patch(patch)
    
                    cx = np.mean(poly_arr[:, 0])
                    cy = np.mean(poly_arr[:, 1])
                    ax.text(cx, cy, label, fontsize=9, ha="center", va="center")

    ax.invert_yaxis()
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    prefix = f"Recording {recording_index}: " if recording_index is not None else ""
    ax.set_title(f"{prefix}named ROI groups")
    ax.legend(loc="best", fontsize=9)
    plt.tight_layout()
    plt.show(block=False)


def summarize_labels(rec: Recording) -> pd.DataFrame:
    _ensure_label_structures(rec)
    rebuild_named_masks(rec)

    rows = []
    for label, idx in sorted(rec.named_masks.items(), key=lambda x: x[0].lower()):
        rows.append({
            "label": label,
            "n_rois": int(len(idx)),
            "n_polygons": len(rec.label_geometries.get(label, [])),
        })
    return pd.DataFrame(rows)

# ============================================================================
# SECTION 9B. VALIDATE SPATIAL GROUPS
# This reproduces the 'split left and right' check, but spatially correctly.
# ============================================================================

def _zscore_rows(arr: np.ndarray) -> np.ndarray:
    """
    Row-wise z-score for visualization.
    """
    arr = np.asarray(arr, dtype=float)
    mu = np.nanmean(arr, axis=1, keepdims=True)
    sd = np.nanstd(arr, axis=1, keepdims=True)
    sd[sd == 0] = 1.0
    return (arr - mu) / sd
# ============================================================================
# SECTION 10. AUTO-EPISODE PROPOSAL
# This is the optimization: propose episodes automatically from population activity.
# You can still manually confirm or adjust them.
# ============================================================================


def zscore_trace(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    mu = np.nanmean(x)
    sd = np.nanstd(x)
    if sd <= 0:
        return np.zeros_like(x)
    return (x - mu) / sd


def merge_close_segments(segments: list[tuple[int, int]], max_gap: int) -> list[tuple[int, int]]:
    if not segments:
        return []

    merged = [segments[0]]
    for start, end in segments[1:]:
        prev_start, prev_end = merged[-1]
        if start - prev_end <= max_gap:
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    return merged


def find_segments(binary_mask: np.ndarray) -> list[tuple[int, int]]:
    binary_mask = np.asarray(binary_mask, dtype=bool)
    padded = np.pad(binary_mask.astype(int), (1, 1))
    changes = np.diff(padded)
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0] - 1
    return list(zip(starts, ends))


def propose_episodes(rec: Recording) -> list[tuple[int, int]]:
    assert rec.denoised is not None and rec.fs is not None

    pop_signal = np.nanmean(rec.denoised, axis=0)
    pop_z = zscore_trace(pop_signal)
    mask = pop_z > AUTO_Z_THRESHOLD

    segments = find_segments(mask)
    min_len = max(1, int(round(AUTO_MIN_DURATION_SEC * rec.fs)))
    segments = [(s, e) for s, e in segments if (e - s + 1) >= min_len]

    max_gap = max(1, int(round(AUTO_GAP_MERGE_SEC * rec.fs)))
    segments = merge_close_segments(segments, max_gap=max_gap)
    return segments


# ============================================================================
# SECTION 11. INTERACTIVE EPISODE SELECTION
# Keeps your original logic: choose useful long recordings and keep only signal-rich windows.
# ============================================================================

class EpisodeSelector:
    def __init__(self, rec: Recording, recording_index: int):
        self.rec = rec
        self.recording_index = recording_index
        self.selected_ranges: list[tuple[float, float]] = []
        self.current_span: tuple[float, float] | None = None

        assert rec.time_s is not None and rec.denoised is not None

        self.fig, self.ax = plt.subplots(figsize=(16, 8))
        self.fig.canvas.manager.set_window_title(f"Episode selector: recording {recording_index}")

        peak_per_cell = np.nanmax(rec.denoised, axis=1)
        order = np.argsort(peak_per_cell)
        step = max(0.3, np.nanpercentile(np.abs(rec.denoised), 95) * 2)
        

        self.ax.set_title(
            "Drag to select episode. Press Enter to keep current selection, Backspace to undo, q to finish"
        )
        self.ax.set_xlabel("time (s)")
        self.ax.set_ylabel("stacked cells")
        self.ax.axis("tight")

        self.span = SpanSelector(
            self.ax,
            self.on_select,
            "horizontal",
            useblit=True,
            props=dict(alpha=0.2),
            interactive=True,
            drag_from_anywhere=True,
        )
        self.cid = self.fig.canvas.mpl_connect("key_press_event", self.on_key)

        if AUTO_EPISODE_USE:
            for s, e in propose_episodes(rec):
                self.ax.axvspan(rec.time_s[s], rec.time_s[e], alpha=0.15)

    def on_select(self, xmin: float, xmax: float):
        start, end = sorted((xmin, xmax))
        self.current_span = (start, end)
        print(f"Current selection: {start:.3f}s to {end:.3f}s")

    def on_key(self, event):
        if event.key == "enter" and self.current_span is not None:
            self.selected_ranges.append(self.current_span)
            print(f"Saved episode: {self.current_span}")
            self.ax.axvspan(self.current_span[0], self.current_span[1], alpha=0.25)
            self.current_span = None
            self.fig.canvas.draw_idle()
        elif event.key == "backspace" and self.selected_ranges:
            removed = self.selected_ranges.pop()
            print(f"Removed last episode: {removed}")
        elif event.key == "q":
            plt.close(self.fig)

    def run(self) -> list[tuple[float, float]]:
        print("Blank/interactive figure opened. Drag to select. Enter = save, q = finish.")
    
        # show non-blocking, then explicitly wait until user closes figure with 'q'
        plt.show(block=False)
    
        while plt.fignum_exists(self.fig.number):
            plt.pause(0.1)
    
        return self.selected_ranges


# ============================================================================
# SECTION 12. BUILD EPISODE LIBRARY
# This is the Python version of epLib.
# ============================================================================


def build_episode_library(recordings: list[Recording]) -> list[Episode]:
    episodes: list[Episode] = []

    for rec_idx, rec in enumerate(recordings):
        assert rec.time_s is not None
        selector = EpisodeSelector(rec, rec_idx)
        selected_ranges = selector.run()

        for start_s, end_s in selected_ranges:
            start_idx = int(np.searchsorted(rec.time_s, start_s, side="left"))
            end_idx = int(np.searchsorted(rec.time_s, end_s, side="left"))
            end_idx = min(end_idx, len(rec.time_s) - 1)

            ep = Episode(
                recording_index=rec_idx,
                motherfile=rec.motherfile,
                fs=float(rec.fs),
                start_idx=start_idx,
                end_idx=end_idx,
                start_s=float(rec.time_s[start_idx]),
                end_s=float(rec.time_s[end_idx]),
                roi_x=rec.roi_x.copy(),
                roi_y=rec.roi_y.copy(),
                
                c_raw=rec.c_raw[:, start_idx:end_idx + 1].copy(),
                delta_ff=rec.delta_ff[:, start_idx:end_idx + 1].copy(),
                detrended=rec.detrended[:, start_idx:end_idx + 1].copy(),
                denoised=rec.denoised[:, start_idx:end_idx + 1].copy(),
                
                roi_labels=[labels.copy() for labels in rec.roi_labels] if rec.roi_labels is not None else None,
                named_masks={k: v.copy() for k, v in rec.named_masks.items()} if rec.named_masks is not None else {},
            )
            episodes.append(ep)

    return episodes


# ============================================================================
# SECTION 13. EPISODE REVIEW AND MANUAL COUNTS
# Closest in spirit to your final MATLAB review block.
# ============================================================================


def review_episode(ep: Episode, episode_index: int) -> None:
    time_s = np.arange(ep.delta_ff.shape[1]) / ep.fs
    fig, axes = plt.subplots(1, 3, figsize=(18, 8), sharex=True)

    panels = [
        (ep.delta_ff, "dF/F"),
        (ep.denoised, "denoised"),
        (ep.detrended, "detrended"),
    ]

    fig.suptitle(f"Episode {episode_index}: {Path(ep.motherfile).name}")
    fig.tight_layout()
    plt.show(block=True)


# ============================================================================
# SECTION 14. SIMPLE AUTO ACTIVITY METRICS
# This reduces the amount of manual counting you need.
# ============================================================================


def auto_count_active_cells(ep: Episode, threshold_std: float = 2.0) -> dict[str, int]:
    peaks = np.nanmax(ep.delta_ff, axis=1)
    cell_std = np.nanstd(ep.delta_ff, axis=1)
    active = peaks > (threshold_std * np.maximum(cell_std, 1e-6))


def compute_label_mean_trace(rec: Recording, label_name: str) -> np.ndarray:
    if rec.delta_ff is None:
        raise ValueError("rec.delta_ff is None.")

    idx = get_label_indices(rec, label_name)
    if len(idx) == 0:
        return np.full(rec.delta_ff.shape[1], np.nan)

    return np.nanmean(rec.delta_ff[idx, :], axis=0)

def plot_named_label_mean_traces(
    rec: Recording,
    recording_index: int,
    label_names: list[str] | None = None,
) -> dict[str, dict[str, float]]:
    if rec.time_s is None or rec.delta_ff is None:
        raise ValueError("time_s or delta_ff missing.")

    if label_names is None:
        label_names = list_label_names(rec)

    peak_info = {}
    fig, ax = plt.subplots(figsize=(12, 5))

    for name in label_names:
        trace = compute_label_mean_trace(rec, name)
        ax.plot(rec.time_s, trace, lw=1.5, label=name)

        if np.all(np.isnan(trace)):
            peak_info[name] = {"peak_time": np.nan, "peak_value": np.nan}
            continue

        peak_idx = int(np.nanargmax(trace))
        peak_t = float(rec.time_s[peak_idx])
        peak_v = float(trace[peak_idx])
        peak_info[name] = {"peak_time": peak_t, "peak_value": peak_v}

    ax.set_title(f"Recording {recording_index}: label mean traces")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("mean ΔF/F")
    ax.legend()
    plt.tight_layout()
    plt.show(block=False)
    return peak_info


def count_active_cells_for_label(
    arr: np.ndarray,
    indices: np.ndarray,
    threshold_std: float = 2.0,
) -> int:
    if len(indices) == 0:
        return 0
    peaks = np.nanmax(arr, axis=1)
    cell_std = np.nanstd(arr, axis=1)
    active = peaks > (threshold_std * np.maximum(cell_std, 1e-6))
    return int(np.sum(active[indices]))

def auto_count_active_cells_by_labels(
    ep: Episode,
    threshold_std: float = 2.0,
) -> dict[str, int]:
    out = {}
    for name, idx in ep.named_masks.items():
        out[f"active_{name}"] = count_active_cells_for_label(
            ep.delta_ff, idx, threshold_std=threshold_std
        )
    out["active_total"] = int(np.sum(
        np.nanmax(ep.delta_ff, axis=1) >
        (threshold_std * np.maximum(np.nanstd(ep.delta_ff, axis=1), 1e-6))
    ))
    return out

def label_summary_rows_for_recording(rec: Recording, recording_index: int) -> list[dict[str, Any]]:
    rows = []
    for name in list_label_names(rec):
        idx = get_label_indices(rec, name)
        rows.append({
            "recording_index": recording_index,
            "motherfile": rec.motherfile,
            "label_name": name,
            "n_cells": int(len(idx)),
        })
    return rows

def label_summary_rows_for_episode(ep: Episode, episode_index: int) -> list[dict[str, Any]]:
    rows = []
    active_counts = auto_count_active_cells_by_labels(ep)

    for name, idx in ep.named_masks.items():
        rows.append({
            "episode_index": episode_index,
            "recording_index": ep.recording_index,
            "motherfile": ep.motherfile,
            "label_name": name,
            "n_cells": int(len(idx)),
            "active_cells": int(active_counts.get(f"active_{name}", 0)),
        })
    return rows

# ============================================================================
# SECTION 14. Plot
# Heatmap and so on
# ============================================================================
def compute_label_mean_traces(
    rec: Recording,
    label_names: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """
    Compute mean deltaF/F trace for each label.

    Parameters
    ----------
    rec : Recording
    label_names : list[str] | None
        Labels to include. If None, use all saved labels.

    Returns
    -------
    dict[str, np.ndarray]
        label_name -> mean trace
    """
    if rec.delta_ff is None:
        raise ValueError("rec.delta_ff is None. Run compute_deltaff_for_recordings first.")

    if label_names is None:
        label_names = list_label_names(rec)

    out = {}

    for name in label_names:
        idx = get_label_indices(rec, name)

        if len(idx) == 0:
            out[name] = np.full(rec.delta_ff.shape[1], np.nan)
        else:
            out[name] = np.nanmean(rec.delta_ff[idx, :], axis=0)

    return out


def plot_label_mean_traces(
    rec: Recording,
    recording_index: int,
    label_names: list[str] | None = None,
) -> dict[str, dict[str, float]]:
    """
    Plot mean deltaF/F traces for labels and mark peak time of each label.

    Returns
    -------
    peak_info : dict
        {
            "label1": {"peak_time": ..., "peak_value": ...},
            ...
        }
    """
    if rec.time_s is None:
        raise ValueError("rec.time_s is None. Run attach_time_axis first.")
    if rec.delta_ff is None:
        raise ValueError("rec.delta_ff is None. Run compute_deltaff_for_recordings first.")

    traces = compute_label_mean_traces(rec, label_names=label_names)

    fig, ax = plt.subplots(figsize=(12, 5))
    peak_info = {}

    for name, trace in traces.items():
        ax.plot(rec.time_s, trace, lw=1.5, label=name)

        if np.all(np.isnan(trace)):
            peak_info[name] = {"peak_time": np.nan, "peak_value": np.nan}
            continue

        peak_idx = int(np.nanargmax(trace))
        peak_t = float(rec.time_s[peak_idx])
        peak_v = float(trace[peak_idx])

        peak_info[name] = {"peak_time": peak_t, "peak_value": peak_v}

        ax.plot(peak_t, peak_v, "o", ms=6)
        ax.text(peak_t, peak_v, f" {name}", fontsize=9)

    ax.set_title(f"Recording {recording_index}: label mean ΔF/F traces")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("mean ΔF/F")
    ax.axhline(0, ls="--", lw=0.8)
    ax.legend()
    plt.tight_layout()
    plt.show(block=False)

    print(f"Recording {recording_index} peak summary:")
    for name, info in peak_info.items():
        print(
            f"  {name}: peak_time = {info['peak_time']:.3f} s, "
            f"peak_value = {info['peak_value']:.4f}"
        )

    return peak_info


def plot_label_heatmap(
    rec: Recording,
    recording_index: int,
    label_names: list[str] | None = None,
    use_zscore: bool = False,
) -> None:
    """
    Plot a label-level heatmap using the mean deltaF/F of each label.

    Parameters
    ----------
    rec : Recording
    recording_index : int
    label_names : list[str] | None
        Labels to include. If None, use all saved labels.
    use_zscore : bool
        If True, z-score each label mean trace row-wise before plotting.
    """
    if rec.time_s is None:
        raise ValueError("rec.time_s is None. Run attach_time_axis first.")
    if rec.delta_ff is None:
        raise ValueError("rec.delta_ff is None. Run compute_deltaff_for_recordings first.")

    if label_names is None:
        label_names = list_label_names(rec)

    traces = compute_label_mean_traces(rec, label_names=label_names)

    if len(traces) == 0:
        raise ValueError("No labels found for this recording.")

    mat = np.vstack([traces[name] for name in label_names])

    if use_zscore:
        plot_mat = _zscore_rows(mat)
        title_suffix = " (row z-score)"
        cbar_label = "z-score"
    else:
        plot_mat = mat
        title_suffix = " (mean ΔF/F)"
        cbar_label = "ΔF/F"

    fig, ax = plt.subplots(figsize=(12, 1.2 * max(3, len(label_names))))
    im = ax.imshow(
        plot_mat,
        aspect="auto",
        cmap="viridis",
        interpolation="nearest",
        extent=[rec.time_s[0], rec.time_s[-1], len(label_names) + 0.5, 0.5],
    )

    ax.set_yticks(np.arange(1, len(label_names) + 1))
    ax.set_yticklabels(label_names)
    ax.set_xlabel("time (s)")
    ax.set_title(f"Recording {recording_index}: label heatmap{title_suffix}")
    plt.colorbar(im, ax=ax, label=cbar_label)
    plt.tight_layout()
    plt.show(block=False)


def plot_cell_heatmap_by_labels(
    rec: Recording,
    recording_index: int,
    label_names: list[str] | None = None,
    use_zscore: bool = True,
    sort_within_label_by_peak: bool = True,
    include_unlabeled: bool = False,
) -> None:
    """
    Plot cell-level heatmap, with rows sorted by label and optionally by peak time.

    Notes
    -----
    - Multi-label ROIs are assigned to the first matching label in label_names.
    - This avoids duplicated rows in the heatmap.
    """
    if rec.time_s is None:
        raise ValueError("rec.time_s is None. Run attach_time_axis first.")
    if rec.delta_ff is None:
        raise ValueError("rec.delta_ff is None. Run compute_deltaff_for_recordings first.")

    if label_names is None:
        label_names = list_label_names(rec)

    if len(label_names) == 0:
        raise ValueError("No labels found for this recording.")

    ordered_idx = []
    label_boundaries = []
    label_display_names = []

    assigned = set()
    start = 0

    for name in label_names:
        idx = get_label_indices(rec, name)

        # avoid duplicate rows for multi-label cells
        idx = np.array([i for i in idx if i not in assigned], dtype=int)

        if len(idx) == 0:
            continue

        if sort_within_label_by_peak:
            peak_times = np.nanargmax(rec.delta_ff[idx, :], axis=1)
            order = np.argsort(peak_times)
            idx = idx[order]

        ordered_idx.extend(idx.tolist())
        assigned.update(idx.tolist())

        end = start + len(idx)
        label_boundaries.append((start, end))
        label_display_names.append(name)
        start = end

    if include_unlabeled:
        unlabeled_idx = np.array(
            [i for i in range(rec.delta_ff.shape[0]) if i not in assigned],
            dtype=int
        )
        if len(unlabeled_idx) > 0:
            if sort_within_label_by_peak:
                peak_times = np.nanargmax(rec.delta_ff[unlabeled_idx, :], axis=1)
                order = np.argsort(peak_times)
                unlabeled_idx = unlabeled_idx[order]

            ordered_idx.extend(unlabeled_idx.tolist())
            end = start + len(unlabeled_idx)
            label_boundaries.append((start, end))
            label_display_names.append("unlabeled")
            start = end

    if len(ordered_idx) == 0:
        raise ValueError("No cells available for selected labels.")

    mat = rec.delta_ff[np.asarray(ordered_idx), :]

    if use_zscore:
        plot_mat = _zscore_rows(mat)
        title_suffix = " (cell z-score)"
        cbar_label = "z-score"
    else:
        plot_mat = mat
        title_suffix = " (ΔF/F)"
        cbar_label = "ΔF/F"

    fig, ax = plt.subplots(figsize=(12, 7))
    im = ax.imshow(
        plot_mat,
        aspect="auto",
        cmap="viridis",
        interpolation="nearest",
        extent=[rec.time_s[0], rec.time_s[-1], plot_mat.shape[0], 0],
    )

    # horizontal separators
    for _, end in label_boundaries[:-1]:
        ax.axhline(end, color="w", lw=1.0)

    yticks = []
    yticklabels = []
    for (start, end), label in zip(label_boundaries, label_display_names):
        yticks.append((start + end) / 2)
        yticklabels.append(label)

    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("cells (grouped by label)")
    ax.set_title(f"Recording {recording_index}: cell heatmap by labels{title_suffix}")
    plt.colorbar(im, ax=ax, label=cbar_label)
    plt.tight_layout()
    plt.show(block=False)


def plot_label_and_cell_heatmaps(
    rec: Recording,
    recording_index: int,
    label_names: list[str] | None = None,
) -> None:
    """
    Convenience wrapper:
    1) label-level heatmap with raw mean ΔF/F
    2) label-level heatmap with row z-score
    3) cell-level heatmap with row z-score
    """
    plot_label_heatmap(
        rec,
        recording_index,
        label_names=label_names,
        use_zscore=False,
    )
    plot_label_heatmap(
        rec,
        recording_index,
        label_names=label_names,
        use_zscore=True,
    )
    plot_cell_heatmap_by_labels(
        rec,
        recording_index,
        label_names=label_names,
        use_zscore=True,
        sort_within_label_by_peak=True,
        include_unlabeled=False,
    )

# ============================================================================
# SECTION 15. EXPORTS
# Save everything in formats that are easy to inspect later.
# ============================================================================


def recording_to_summary_row(rec: Recording, idx: int) -> dict[str, Any]:
    return {
        "recording_index": idx,
        "motherfile": rec.motherfile,

        "n_cells": rec.c_raw.shape[0],
        "n_frames": rec.c_raw.shape[1],
        "fs": rec.fs,

def episode_to_summary_row(ep: Episode, idx: int) -> dict[str, Any]:
    auto_counts = auto_count_active_cells(ep)
    return {
        "episode_index": idx,
        "recording_index": ep.recording_index,
        "motherfile": ep.motherfile,
        "age_hpf": ep.age_hpf,
        "start_s": ep.start_s,
        "end_s": ep.end_s,
        "duration_s": ep.end_s - ep.start_s,
        "n_cells": ep.delta_ff.shape[0],
        **auto_counts,
    }


def save_pipeline_state(recordings: list[Recording], episodes: list[Episode], output_dir: Path) -> None:
    recording_summary = pd.DataFrame([recording_to_summary_row(r, i) for i, r in enumerate(recordings)])
    episode_summary = pd.DataFrame([episode_to_summary_row(e, i) for i, e in enumerate(episodes)])

    recording_summary.to_csv(output_dir / "recording_summary.csv", index=False)
    episode_summary.to_csv(output_dir / "episode_summary.csv", index=False)

    np.save(output_dir / "recordings_light.npy", np.array([asdict(r) for r in recordings], dtype=object), allow_pickle=True)
    np.save(output_dir / "episodes_light.npy", np.array([asdict(e) for e in episodes], dtype=object), allow_pickle=True)

    label_recording_rows = []
    for i, rec in enumerate(recordings):
        label_recording_rows.extend(label_summary_rows_for_recording(rec, i))
    pd.DataFrame(label_recording_rows).to_csv(output_dir / "recording_label_summary.csv", index=False)
    
    label_episode_rows = []
    for i, ep in enumerate(episodes):
        label_episode_rows.extend(label_summary_rows_for_episode(ep, i))
    pd.DataFrame(label_episode_rows).to_csv(output_dir / "episode_label_summary.csv", index=False)




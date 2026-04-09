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

    split_x: float | None = None
    split_y: float | None = None
    age_hpf: float | None = None

    group1_idx: np.ndarray | None = None
    group2_idx: np.ndarray | None = None
    group3_idx: np.ndarray | None = None
    group4_idx: np.ndarray | None = None

    line1_points: tuple | None = None
    line2_points: tuple | None = None
    line1_a: float | None = None
    line1_b: float | None = None
    line2_a: float | None = None
    line2_b: float | None = None
    line1_vertical_x: float | None = None
    line2_vertical_x: float | None = None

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

    group1_idx: np.ndarray | None = None
    group2_idx: np.ndarray | None = None
    group3_idx: np.ndarray | None = None
    group4_idx: np.ndarray | None = None

    active_left: int | None = None
    active_right: int | None = None
    active_top: int | None = None
    active_bottom: int | None = None
    active_sim: int | None = None
    stimulus: int | None = None
    animal_idx: int | None = None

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

            recordings.append(
                Recording(
                    motherfile=str(suite2p_dir),
                    folder=str(suite2p_dir),
                    c_raw=c_raw,
                    roi_x=roi_x,
                    roi_y=roi_y,
                    fs=fs,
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
# SECTION 9. VALIDATE SPATIAL GROUPS
# This reproduces the 'split left and right' check, but spatially correctly.
# ============================================================================


def assign_line_groups_interactive(rec: Recording, recording_index: int) -> None:
    """
    Click 2 points to define a separating line.
    Points above the line go to one group, below the line to the other group.

    Saved fields:
        rec.group1_idx
        rec.group2_idx
        rec.line_points
        rec.line_a
        rec.line_b
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(rec.roi_x, rec.roi_y, s=35)
    ax.invert_yaxis()
    ax.set_title(
        f"Recording {recording_index}: click 2 points to define split line"
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    plt.tight_layout()

    pts = plt.ginput(2, timeout=-1)
    plt.close(fig)

    if len(pts) != 2:
        raise ValueError("You must click exactly 2 points.")

    (x1, y1), (x2, y2) = pts

    # handle vertical line separately
    if np.isclose(x1, x2):
        rec.line_a = None
        rec.line_b = None
        rec.line_points = ((x1, y1), (x2, y2))

        # group by x relative to vertical line
        group1 = rec.roi_x < x1
        group2 = rec.roi_x >= x1
    else:
        a = (y2 - y1) / (x2 - x1)
        b = y1 - a * x1

        rec.line_a = float(a)
        rec.line_b = float(b)
        rec.line_points = ((x1, y1), (x2, y2))

        y_line = a * rec.roi_x + b

        # because image y-axis is inverted visually, don't worry:
        # grouping still uses actual coordinates consistently
        group1 = rec.roi_y < y_line
        group2 = rec.roi_y >= y_line

    rec.group1_idx = np.where(group1)[0]
    rec.group2_idx = np.where(group2)[0]

def plot_line_groups(rec: Recording, recording_index: int) -> None:
    """
    Plot ROI centers colored by the interactive line-based grouping.
    """
    fig, ax = plt.subplots(figsize=(7, 6))

    ax.scatter(
        rec.roi_x[rec.group1_idx],
        rec.roi_y[rec.group1_idx],
        s=40,
        label="group 1",
    )
    ax.scatter(
        rec.roi_x[rec.group2_idx],
        rec.roi_y[rec.group2_idx],
        s=40,
        label="group 2",
    )

    # draw line
    (x1, y1), (x2, y2) = rec.line_points
    ax.plot([x1, x2], [y1, y2], "r--", lw=2, label="split line")

    ax.invert_yaxis()
    ax.set_title(f"Recording {recording_index}: line-based groups")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()
    plt.tight_layout()
    plt.show(block=False)

def assign_two_line_groups_interactive(rec: Recording, recording_index: int) -> None:
    """
    Click 4 points total:
    - first 2 points define line 1
    - next 2 points define line 2

    The 4 groups are defined by the combination of:
    side of line 1  x  side of line 2
    """

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(rec.roi_x, rec.roi_y, s=35)
    ax.invert_yaxis()
    ax.set_title(
        f"Recording {recording_index}: click 2 points for line 1, then 2 points for line 2"
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    plt.tight_layout()

    pts = plt.ginput(4, timeout=-1)
    plt.close(fig)

    if len(pts) != 4:
        raise ValueError("You must click exactly 4 points.")

    (x1, y1), (x2, y2), (x3, y3), (x4, y4) = pts

    # -------- line 1 --------
    if np.isclose(x1, x2):
        rec.line1_vertical_x = float(x1)
        rec.line1_a = None
        rec.line1_b = None
        side1 = rec.roi_x < x1
    else:
        a1 = (y2 - y1) / (x2 - x1)
        b1 = y1 - a1 * x1
        rec.line1_a = float(a1)
        rec.line1_b = float(b1)
        rec.line1_vertical_x = None
        y_line1 = a1 * rec.roi_x + b1
        side1 = rec.roi_y < y_line1

    # -------- line 2 --------
    if np.isclose(x3, x4):
        rec.line2_vertical_x = float(x3)
        rec.line2_a = None
        rec.line2_b = None
        side2 = rec.roi_x < x3
    else:
        a2 = (y4 - y3) / (x4 - x3)
        b2 = y3 - a2 * x3
        rec.line2_a = float(a2)
        rec.line2_b = float(b2)
        rec.line2_vertical_x = None
        y_line2 = a2 * rec.roi_x + b2
        side2 = rec.roi_y < y_line2

    rec.line1_points = ((x1, y1), (x2, y2))
    rec.line2_points = ((x3, y3), (x4, y4))

    # 4 groups from the two binary splits
    rec.group1_idx = np.where(side1 & side2)[0]
    rec.group2_idx = np.where(side1 & (~side2))[0]
    rec.group3_idx = np.where((~side1) & side2)[0]
    rec.group4_idx = np.where((~side1) & (~side2))[0]

def plot_two_line_groups(rec: Recording, recording_index: int) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))

    ax.scatter(rec.roi_x[rec.group1_idx], rec.roi_y[rec.group1_idx], s=40, label="group 1")
    ax.scatter(rec.roi_x[rec.group2_idx], rec.roi_y[rec.group2_idx], s=40, label="group 2")
    ax.scatter(rec.roi_x[rec.group3_idx], rec.roi_y[rec.group3_idx], s=40, label="group 3")
    ax.scatter(rec.roi_x[rec.group4_idx], rec.roi_y[rec.group4_idx], s=40, label="group 4")

    # draw line 1
    (x1, y1), (x2, y2) = rec.line1_points
    ax.plot([x1, x2], [y1, y2], "r--", lw=2, label="line 1")

    # draw line 2
    (x3, y3), (x4, y4) = rec.line2_points
    ax.plot([x3, x4], [y3, y4], "k--", lw=2, label="line 2")

    ax.invert_yaxis()
    ax.set_title(f"Recording {recording_index}: 4 groups by 2 lines")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()
    plt.tight_layout()
    plt.show(block=False)

def compute_group_mean_traces_4groups(rec: Recording) -> dict[str, np.ndarray]:
    """
    Compute mean deltaF/F trace for each of the 4 groups.
    Returns a dict with keys: group1, group2, group3, group4
    """
    if rec.delta_ff is None:
        raise ValueError("rec.delta_ff is None. Run Section 4 first.")

    out = {}

    for name, idx in [
        ("group1", rec.group1_idx),
        ("group2", rec.group2_idx),
        ("group3", rec.group3_idx),
        ("group4", rec.group4_idx),
    ]:
        if idx is None or len(idx) == 0:
            out[name] = np.full(rec.delta_ff.shape[1], np.nan)
        else:
            out[name] = np.nanmean(rec.delta_ff[idx, :], axis=0)

    return out

def plot_group_mean_traces_4groups(rec: Recording, recording_index: int) -> dict[str, dict[str, float]]:
    """
    Plot mean deltaF/F traces for 4 groups and mark peak time of each group.

    Returns:
        peak_info = {
            "group1": {"peak_time": ..., "peak_value": ...},
            ...
        }
    """
    if rec.time_s is None:
        raise ValueError("rec.time_s is None. Run Section 3 first.")
    if rec.delta_ff is None:
        raise ValueError("rec.delta_ff is None. Run Section 4 first.")

    traces = compute_group_mean_traces_4groups(rec)

    fig, ax = plt.subplots(figsize=(12, 5))

    peak_info = {}

    for name in ["group1", "group2", "group3", "group4"]:
        trace = traces[name]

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

    ax.set_title(f"Recording {recording_index}: 4-group mean ΔF/F traces")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("mean ΔF/F")
    ax.legend()
    ax.axhline(0, ls="--", lw=0.8)
    plt.tight_layout()
    plt.show(block=False)

    print(f"Recording {recording_index} peak summary:")
    for name in ["group1", "group2", "group3", "group4"]:
        print(
            f"  {name}: peak_time = {peak_info[name]['peak_time']:.3f} s, "
            f"peak_value = {peak_info[name]['peak_value']:.4f}"
        )

    return peak_info

def _zscore_rows(arr: np.ndarray) -> np.ndarray:
    """
    Row-wise z-score for visualization.
    """
    arr = np.asarray(arr, dtype=float)
    mu = np.nanmean(arr, axis=1, keepdims=True)
    sd = np.nanstd(arr, axis=1, keepdims=True)
    sd[sd == 0] = 1.0
    return (arr - mu) / sd

def plot_group_heatmap_4groups(rec: Recording, recording_index: int, use_zscore: bool = False) -> None:
    """
    Plot a 4-row heatmap using the mean deltaF/F of each group.

    Parameters
    ----------
    use_zscore : bool
        If True, row-wise z-score the 4 group traces before plotting.
        Useful when amplitudes differ a lot across groups.
    """
    if rec.time_s is None:
        raise ValueError("rec.time_s is None. Run Section 3 first.")
    if rec.delta_ff is None:
        raise ValueError("rec.delta_ff is None. Run Section 4 first.")

    traces = compute_group_mean_traces_4groups(rec)

    mat = np.vstack([
        traces["group1"],
        traces["group2"],
        traces["group3"],
        traces["group4"],
    ])

    if use_zscore:
        plot_mat = _zscore_rows(mat)
        title_suffix = " (row z-score)"
    else:
        plot_mat = mat
        title_suffix = " (mean ΔF/F)"

    fig, ax = plt.subplots(figsize=(12, 3.5))
    im = ax.imshow(
        plot_mat,
        aspect="auto",
        cmap="viridis",
        interpolation="nearest",
        extent=[rec.time_s[0], rec.time_s[-1], 4.5, 0.5],
    )

    ax.set_yticks([1, 2, 3, 4])
    ax.set_yticklabels(["group1", "group2", "group3", "group4"])
    ax.set_xlabel("time (s)")
    ax.set_title(f"Recording {recording_index}: 4-group heatmap{title_suffix}")
    plt.colorbar(im, ax=ax, label="value")
    plt.tight_layout()
    plt.show(block=False)

def plot_cell_heatmap_4groups(
    rec: Recording,
    recording_index: int,
    use_zscore: bool = True,
    sort_within_group_by_peak: bool = True,
) -> None:
    """
    Plot cell-level heatmap, with rows sorted by group and optionally by peak time.

    Parameters
    ----------
    use_zscore : bool
        If True, row-wise z-score each cell trace for better visibility.
    sort_within_group_by_peak : bool
        If True, sort cells inside each group by their peak time.
    """
    if rec.time_s is None:
        raise ValueError("rec.time_s is None. Run Section 3 first.")
    if rec.delta_ff is None:
        raise ValueError("rec.delta_ff is None. Run Section 4 first.")

    groups = [
        ("group1", rec.group1_idx),
        ("group2", rec.group2_idx),
        ("group3", rec.group3_idx),
        ("group4", rec.group4_idx),
    ]

    ordered_idx = []
    group_boundaries = []
    group_labels = []

    start = 0
    for name, idx in groups:
        if idx is None or len(idx) == 0:
            continue

        idx = np.asarray(idx)

        if sort_within_group_by_peak:
            peak_times = np.nanargmax(rec.delta_ff[idx, :], axis=1)
            order = np.argsort(peak_times)
            idx = idx[order]

        ordered_idx.extend(idx.tolist())
        end = start + len(idx)
        group_boundaries.append((start, end))
        group_labels.append(name)
        start = end

    if len(ordered_idx) == 0:
        raise ValueError("No cells found in any group.")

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

    # horizontal separators between groups
    for start, end in group_boundaries[:-1]:
        ax.axhline(end, color="w", lw=1.0)

    # label group midpoints
    yticks = []
    yticklabels = []
    for (start, end), label in zip(group_boundaries, group_labels):
        yticks.append((start + end) / 2)
        yticklabels.append(label)

    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("cells (grouped)")
    ax.set_title(f"Recording {recording_index}: cell heatmap by 4 groups{title_suffix}")
    plt.colorbar(im, ax=ax, label=cbar_label)
    plt.tight_layout()
    plt.show(block=False)

def plot_group_and_cell_heatmaps_4groups(rec: Recording, recording_index: int) -> None:
    """
    Convenience wrapper:
    1) group-level heatmap with raw mean ΔF/F
    2) group-level heatmap with row z-score
    3) cell-level heatmap with row z-score
    """
    plot_group_heatmap_4groups(rec, recording_index, use_zscore=False)
    plot_group_heatmap_4groups(rec, recording_index, use_zscore=True)
    plot_cell_heatmap_4groups(
        rec,
        recording_index,
        use_zscore=True,
        sort_within_group_by_peak=True,
    )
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
        
        g1 = set([] if rec.group1_idx is None else rec.group1_idx.tolist())
        g2 = set([] if rec.group2_idx is None else rec.group2_idx.tolist())
        g3 = set([] if rec.group3_idx is None else rec.group3_idx.tolist())
        g4 = set([] if rec.group4_idx is None else rec.group4_idx.tolist())
        
        for rank, cell_idx in enumerate(order):
            if cell_idx in g1:
                color = "k"   # group1
            elif cell_idx in g2:
                color = "r"   # group2
            elif cell_idx in g3:
                color = "b"   # group3
            elif cell_idx in g4:
                color = "m"   # group4
            else:
                color = "gray"
        
            self.ax.plot(
                rec.time_s,
                rec.denoised[cell_idx] + step * rank,
                color=color,
                lw=0.5
            )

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
                age_hpf=rec.age_hpf,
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
                group1_idx=rec.group1_idx.copy(),
                group2_idx=rec.group2_idx.copy(),
                group3_idx=rec.group3_idx.copy(),
                group4_idx=rec.group4_idx.copy(),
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

    g1 = set([] if ep.group1_idx is None else ep.group1_idx.tolist())
    g2 = set([] if ep.group2_idx is None else ep.group2_idx.tolist())
    g3 = set([] if ep.group3_idx is None else ep.group3_idx.tolist())
    g4 = set([] if ep.group4_idx is None else ep.group4_idx.tolist())

    for ax, (arr, title) in zip(axes, panels):
        step = max(0.3, np.nanpercentile(np.abs(arr), 95) * 2)

        for k in range(arr.shape[0]):
            if k in g1:
                color = "k"   # group1
            elif k in g2:
                color = "r"   # group2
            elif k in g3:
                color = "b"   # group3
            elif k in g4:
                color = "m"   # group4
            else:
                color = "gray"

            ax.plot(time_s, arr[k] + step * k, color=color, lw=0.5)

        ax.set_title(title)
        ax.axis("tight")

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

    g1 = np.array([], dtype=int) if ep.group1_idx is None else ep.group1_idx
    g2 = np.array([], dtype=int) if ep.group2_idx is None else ep.group2_idx
    g3 = np.array([], dtype=int) if ep.group3_idx is None else ep.group3_idx
    g4 = np.array([], dtype=int) if ep.group4_idx is None else ep.group4_idx

    return {
        "active_group1": int(np.sum(active[g1])),
        "active_group2": int(np.sum(active[g2])),
        "active_group3": int(np.sum(active[g3])),
        "active_group4": int(np.sum(active[g4])),
        "active_total": int(np.sum(active)),
    }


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

        "split_x": rec.split_x,
        "split_y": rec.split_y,
        "age_hpf": rec.age_hpf,

        # 👉 新的 4 组
        "n_group1": None if rec.group1_idx is None else len(rec.group1_idx),
        "n_group2": None if rec.group2_idx is None else len(rec.group2_idx),
        "n_group3": None if rec.group3_idx is None else len(rec.group3_idx),
        "n_group4": None if rec.group4_idx is None else len(rec.group4_idx),
    }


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


# ============================================================================
# SECTION 16. RUN ORDER
# Suite2p-only version
# ============================================================================

def main() -> None:
    # 1) Compile Suite2p recordings
    recordings = compile_recordings(
        root_dir=ROOT_DIR,
        use_iscell=True,
        neuropil_coeff=0.7,
        trace_mode="corrected",
        fallback_fs=None,
    )

    if len(recordings) == 0:
        raise ValueError(f"No Suite2p recordings found in {ROOT_DIR}")

    # 2) Summarize compiled recordings
    summary = summarize_recordings(recordings)
    print(summary.head())

    # Optional validation after compile
    if OUTPUT_DIR is not None:
        summary.to_csv(OUTPUT_DIR / "compiled_recordings_check.csv", index=False)

    for i, rec in enumerate(recordings[:5]):
        plot_recording_overview(rec, i)

    # 3) Attach time axis from rec.fs
    attach_time_axis(recordings)

    # 4) Compute dF/F
    compute_deltaff_for_recordings(recordings)

    # Optional validation after dF/F
    for i, rec in enumerate(recordings[:5]):
        plot_deltaff_validation(rec, i)
    
    # 5) Manual grouping: 4 groups by 2 user-drawn lines
    for i, rec in enumerate(recordings):
        assign_two_line_groups_interactive(rec, i)
        plot_two_line_groups(rec, i)

    # 6) Manual age entry
    for i, rec in enumerate(recordings):
        current = "" if rec.age_hpf is None else str(rec.age_hpf)
        val = input(f"Recording {i} age_hpf ({Path(rec.motherfile).name}) [{current}]: ").strip()
        if val:
            rec.age_hpf = float(val)

    # 7) Episode selection
    episodes = build_episode_library(recordings)

    # 8) Review episodes one by one
    for i, ep in enumerate(episodes):
        review_episode(ep, i)
        auto_counts = auto_count_active_cells(ep)
        print(f"Auto counts: {auto_counts}")

    # 9) Save outputs
    if OUTPUT_DIR is not None:
        save_pipeline_state(recordings, episodes, OUTPUT_DIR)
        print(f"Saved outputs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

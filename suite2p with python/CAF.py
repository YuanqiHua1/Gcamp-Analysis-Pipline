# calcium_Analysisi_functions
from __future__ import annotations

"""
Calcium imaging analysis pipeline (Suite2p-based)
================================================

This file provides a sectioned analysis pipeline for Suite2p outputs.

Current workflow
----------------
1) Find Suite2p recording folders
2) Read F / Fneu / stat / ops / iscell
3) Build Recording objects
4) Attach time axis from fs
5) Compute detrended traces and dF/F
6) Assign custom ROI labels by interactive polygon drawing
7) Select episodes interactively
8) Build Episode objects
9) Review and summarize recordings / episodes by label

Expected inputs per recording folder
------------------------------------
A valid Suite2p recording folder contains:
- F.npy
- stat.npy
- ops.npy

Optional files:
- Fneu.npy
- iscell.npy
- spks.npy

Install
-------
pip install numpy pandas scipy matplotlib tqdm

Notes
-----
- This pipeline is label-based, not fixed 4-group based.
- ROI grouping is defined by saved labels in roi_labels / named_masks.
- Episode and recording summaries should also be interpreted by label.
"""

from typing import Any
import warnings

import numpy as np
import pandas as pd
from scipy import ndimage
import matplotlib.pyplot as plt
from matplotlib.widgets import SpanSelector
from tqdm import tqdm
from dataclasses import dataclass, field, asdict
from pathlib import Path
# ============================================================================
# SECTION 0. SETTINGS
# Edit this block first, then run the file section by section.
# ============================================================================

# dF/F settings ,dF/F = (raw - baseline) / baseline
BASELINE_PERCENTILE = 10.0 # BASELINE_PERCENTILE 越高 ,→  F₀ 越高,→   ΔF/F 越小
SMOOTH_BASELINE_SECONDS = 20 # 短 = baseline 跟得快，可能吃掉真实 activity,长 = baseline 很稳，但可能跟不上真实漂移
MIN_BASELINE = 1e-6

# Auto-episode proposal settings
AUTO_EPISODE_USE = True
AUTO_Z_THRESHOLD = 1
AUTO_MIN_DURATION_SEC = 0.6
AUTO_GAP_MERGE_SEC = 0.6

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

    for rec_idx, rec_info in enumerate(
        tqdm(found, desc="Compiling Suite2p recordings")
    ):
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
                        "original_recording_index": rec_idx,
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


def plot_recording_overview(rec: Recording, recording_index: int, ops: dict | None = None) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # ========= 1. ROI x/y 分布 =========
    axes[0].plot(rec.roi_x, label="ROIx")
    axes[0].plot(rec.roi_y, label="ROIy")
    axes[0].legend()
    axes[0].set_title(f"Recording {recording_index}: ROI coordinates")

    # ========= 2. ROI 空间分布 =========
    ax = axes[1]
    
    if ops is not None and "meanImg" in ops:
        img = ops["meanImg"]
        ax.imshow(img, cmap="gray", origin="upper")
    
    ax.scatter(
        rec.roi_x,
        rec.roi_y,
        s=20,
        linewidths=0.8
    )
    
    # ⭐ 关键：统一比例范围
    x_min, x_max = np.min(rec.roi_x), np.max(rec.roi_x)
    y_min, y_max = np.min(rec.roi_y), np.max(rec.roi_y)
    
    x_center = (x_min + x_max) / 2
    y_center = (y_min + y_max) / 2
    
    half_range = max(
        (x_max - x_min) / 2,
        (y_max - y_min) / 2
    )
    
    ax.set_xlim(x_center - half_range, x_center + half_range)
    ax.set_ylim(y_center + half_range, y_center - half_range)  # invert 在这里做
    
    ax.set_aspect('equal')
    
    ax.set_title("ROI centers (overlay)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    # ========= 3. Raw signal =========
    preview_n = min(10, rec.c_raw.shape[0])
    x = np.arange(rec.c_raw.shape[1])

    for k in range(preview_n):
        axes[2].plot(x, rec.c_raw[k] + 50 * k, lw=0.7)

    axes[2].set_title("Raw signal preview")
    axes[2].set_xlabel("frame")

    fig.tight_layout()
    plt.show(block=False)

from pathlib import Path
from dataclasses import dataclass, field, asdict


def get_recording_background_image(rec: Recording, prefer: tuple[str, ...] = ("meanImg", "meanImgE", "max_proj")) -> np.ndarray:
    """
    Read a background image for one recording from its Suite2p ops.npy.

    Priority by default:
    1) meanImg
    2) meanImgE
    3) max_proj
    """
    ops_path = rec.notes.get("ops_path", None)
    if ops_path is None:
        raise ValueError("rec.notes['ops_path'] is missing, cannot load background image.")

    ops = read_suite2p_ops(Path(ops_path))

    for key in prefer:
        if key in ops and ops[key] is not None:
            img = np.asarray(ops[key], dtype=float)
            if img.ndim == 2:
                return img

    raise ValueError(
        f"No valid background image found in ops.npy. Tried keys: {prefer}"
    )


def save_recording_background(
    rec: Recording,
    recording_index: int,
    output_dir: Path,
    image_key_order: tuple[str, ...] = ("meanImg", "meanImgE", "max_proj"),
    dpi: int = 200,
) -> Path:
    """
    Save one recording background image as PNG.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    img = get_recording_background_image(rec, prefer=image_key_order)
    folder_name = Path(rec.folder).parent.parent.name
    out_path = output_dir / f"{folder_name}_background.png"  
    
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(img, cmap="gray", origin="upper")
    ax.set_title(folder_name)
    ax.axis("off")

  
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    return out_path


def save_all_recording_backgrounds(
    recordings: list[Recording],
    output_dir: Path,
    image_key_order: tuple[str, ...] = ("meanImg", "meanImgE", "max_proj"),
    dpi: int = 200,
) -> list[Path]:
    """
    Save background images for all recordings.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = []

    for i, rec in enumerate(recordings):
        try:
            out_path = save_recording_background(
                rec=rec,
                recording_index=i,
                output_dir=output_dir,
                image_key_order=image_key_order,
                dpi=dpi,
            )
            saved_paths.append(out_path)
            print(f"Saved: {out_path}")
        except Exception as e:
            print(f"Skipping recording {i}: {e}")

    return saved_paths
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

def find_bad_signal_frames_simple(
    rec: Recording,
    use_attr: str = "c_raw",
    drop_threshold: float = 0.15,
):
    """
    Find possible bad frames from global population signal.
    Does NOT modify rec.

    Parameters
    ----------
    rec : Recording
    use_attr : str
        "c_raw", "detrended", "delta_ff", or "denoised"
    drop_threshold : float
        Relative drop threshold.
        Example: 0.15 means a frame is flagged if population signal
        drops more than 15% below the median level.

    Returns
    -------
    bad_mask : np.ndarray, bool, shape (n_frames,)
    pop : np.ndarray
        Population median trace
    """
    arr = getattr(rec, use_attr, None)
    if arr is None:
        raise ValueError(f"rec.{use_attr} is None")

    # one global trace across all ROIs
    pop = np.nanmedian(arr, axis=0)

    baseline = np.nanmedian(pop)

    # flag frames that drop too much below global baseline
    bad_mask = pop < (baseline * (1 - drop_threshold))

    return bad_mask, pop


def plot_bad_signal_check(
    rec: Recording,
    use_attr: str = "c_raw",
    drop_threshold: float = 0.15,
):
    """
    Visual check for possible bad frames.
    Does NOT modify rec.
    """
    bad_mask, pop = find_bad_signal_frames_simple(
        rec,
        use_attr=use_attr,
        drop_threshold=drop_threshold,
    )

    plt.figure(figsize=(12, 3))
    plt.plot(pop, lw=1)
    plt.scatter(
        np.where(bad_mask)[0],
        pop[bad_mask],
        s=40,
        color="red",
        zorder=3,
        label="bad frames"
    )    
    plt.xlabel("frame")
    plt.legend()
    plt.ylabel(f"population median ({use_attr})")
    plt.title(
        f"Bad signal check: threshold={drop_threshold:.2f}, "
        f"n_bad={int(np.sum(bad_mask))}"
    )
    plt.show(block=False)

    return bad_mask

def mask_bad_frames_inplace(
    rec: Recording,
    bad_mask: np.ndarray,
    attrs: tuple[str, ...] = ("c_raw", "detrended", "delta_ff", "denoised"),
    mode: str = "nan",
) -> None:
    """
    Mask bad frames in-place on the original recording.
    """
    bad_mask = np.asarray(bad_mask, dtype=bool)

    for attr in attrs:
        arr = getattr(rec, attr, None)
        if arr is None:
            continue

        if arr.ndim != 2:
            raise ValueError(f"{attr} should be 2D, got shape {arr.shape}")

        if arr.shape[1] != len(bad_mask):
            raise ValueError(
                f"{attr} frame count {arr.shape[1]} does not match bad_mask length {len(bad_mask)}"
            )

        # change bad signal into nan value
        if mode == "nan":
            arr[:, bad_mask] = np.nan

        # change bad signal into average value of adjacant frames
        elif mode == "average":
            idx = np.where(bad_mask)[0]
    
            for t in idx:
                if t == 0 or t == arr.shape[1] - 1:
                    continue  # 边界不处理
            
                left = t - 1
                right = t + 1
            
                arr[:, t] = 0.5 * (arr[:, left] + arr[:, right])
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

    # 如果有背景图，先画背景
    if hasattr(rec, "notes") and rec.notes is not None:
        ops_path = rec.notes.get("ops_path", None)
    else:
        ops_path = None
    
    if ops_path is not None:
        try:
            ops = read_suite2p_ops(Path(ops_path))
            if "meanImg" in ops:
                ax.imshow(ops["meanImg"], cmap="gray", origin="upper")
        except Exception:
            pass
    
    # 再画 ROI center
    ax.scatter(rec.roi_x, rec.roi_y, s=28, alpha=0.75)
    
    # 保持和 plot_recording_overview 一样的显示逻辑
    x_min, x_max = np.min(rec.roi_x), np.max(rec.roi_x)
    y_min, y_max = np.min(rec.roi_y), np.max(rec.roi_y)
    
    x_center = (x_min + x_max) / 2
    y_center = (y_min + y_max) / 2
    
    half_range = max(
        (x_max - x_min) / 2,
        (y_max - y_min) / 2
    )
    
    ax.set_xlim(x_center - half_range, x_center + half_range)
    ax.set_ylim(y_center + half_range, y_center - half_range)   # 这里已经完成 invert
    ax.set_aspect("equal")
    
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
    save_path: str | None = None,  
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
    
    import os
    if save_path is not None:
        dir_name = os.path.dirname(save_path)
    
        if dir_name: 
            os.makedirs(dir_name, exist_ok=True)

        plt.savefig(save_path, dpi=300, bbox_inches="tight")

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
    def __init__(self, rec: Recording, recording_index: int, trace_type: str = "denoised"):
        self.rec = rec
        self.recording_index = recording_index
        self.selected_ranges: list[tuple[float, float]] = []
        self.current_span: tuple[float, float] | None = None
        

        if trace_type == "denoised":
            X = rec.denoised
        elif trace_type == "delta_ff":
            X = rec.delta_ff
        else:
            raise ValueError("trace_type must be 'denoised' or 'delta_ff'")
    
        assert rec.time_s is not None and X is not None
    
        # 1. 先创建 figure 和 axes
        self.fig, (self.ax_pop, self.ax) = plt.subplots(
            2, 1, figsize=(16, 9),
            sharex=True,
            gridspec_kw={"height_ratios": [1, 4]}
        )
        self.fig.canvas.manager.set_window_title(
            f"Episode selector: recording {recording_index}"
        )

        # 2. 再画 population z-score
        pop = np.nanmean(X, axis=0)
        pop_z = (pop - np.nanmean(pop)) / np.nanstd(pop)

        self.ax_pop.plot(rec.time_s, pop_z, lw=1)
        self.ax_pop.axhline(2, ls="--", lw=1)
        self.ax_pop.set_ylabel("pop z")
        self.ax_pop.set_title("Population z-score")

        # 3. 画 stacked cells
        peak_per_cell = np.nanmax(X, axis=1)
        order = np.argsort(peak_per_cell)
        step = max(0.3, np.nanpercentile(np.abs(X), 95) * 2)
        
        for row, k in enumerate(order):
            self.ax.plot(
                rec.time_s,
                X[k] + step * row,
                lw=0.6,
                color="black",
            )

        self.ax.set_title(
            "Drag to select episode. Press Enter to keep current selection, Backspace to undo, q to finish"
        )
        self.ax.set_xlabel("time (s)")
        self.ax.set_ylabel("stacked cells")
        self.ax.axis("tight")

        # 4. 自动 episode 高亮：上下两个图都加
        if AUTO_EPISODE_USE:
            for s, e in propose_episodes(rec):
                self.ax.axvspan(rec.time_s[s], rec.time_s[e], alpha=0.15)
                self.ax_pop.axvspan(rec.time_s[s], rec.time_s[e], alpha=0.15)

        # 5. SpanSelector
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


    def on_select(self, xmin: float, xmax: float):
        start, end = sorted((xmin, xmax))
        self.current_span = (start, end)
        print(f"Current selection: {start:.3f}s to {end:.3f}s")

    def on_key(self, event):
        if event.key == "enter" and self.current_span is not None:
            self.selected_ranges.append(self.current_span)
            print(f"Saved episode: {self.current_span}")
            
            self.ax.axvspan(self.current_span[0], self.current_span[1], alpha=0.25)
            self.ax_pop.axvspan(self.current_span[0], self.current_span[1], alpha=0.25)
            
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


def build_episode_library(recordings: list[Recording],trace_type: str = "denoised",) -> list[Episode]:
    episodes: list[Episode] = []

    for rec_idx, rec in enumerate(recordings):
        assert rec.time_s is not None
        selector = EpisodeSelector(rec, rec_idx, trace_type=trace_type)
        selected_ranges = selector.run()

        for start_s, end_s in selected_ranges:
            start_idx = int(np.searchsorted(rec.time_s, start_s, side="left"))
            end_idx = int(np.searchsorted(rec.time_s, end_s, side="left"))
            end_idx = min(end_idx, len(rec.time_s) - 1)

            ep = Episode(
                recording_index=rec.notes.get(
                    "original_recording_index",
                    rec_idx
                ),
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


def review_episode(
    ep: Episode,
    episode_index: int,
    label_names: list[str] | None = None,
    show_only_labeled: bool = False,
    use_zscore: bool = False,
) -> None:
    """
    Review one episode by plotting stacked traces for all cells,
    colored/grouped by labels.

    Parameters
    ----------
    ep : Episode
    episode_index : int
    label_names : list[str] | None
        Labels to show. If None, use all labels in ep.named_masks.
    show_only_labeled : bool
        If True, plot only cells that belong to at least one selected label.
    use_zscore : bool
        If True, z-score each cell trace before plotting.
    """
    if ep.delta_ff is None or ep.denoised is None or ep.detrended is None:
        raise ValueError("Episode traces are missing.")
    if ep.fs is None or ep.fs <= 0:
        raise ValueError(f"Invalid ep.fs: {ep.fs}")

    time_s = np.arange(ep.delta_ff.shape[1], dtype=float) / float(ep.fs)

    if ep.roi_labels is None:
        ep.roi_labels = [set() for _ in range(ep.delta_ff.shape[0])]
    if ep.named_masks is None:
        ep.named_masks = {}

    if label_names is None:
        label_names = sorted(ep.named_masks.keys(), key=str.lower)
    else:
        label_names = [normalize_label_name(x) for x in label_names]

    panels = [
        (ep.delta_ff, "dF/F"),
        (ep.denoised, "denoised"),
        (ep.detrended, "detrended"),
    ]

    # 颜色表：按标签顺序分配
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    if len(color_cycle) == 0:
        color_cycle = ["C0", "C1", "C2", "C3", "C4", "C5"]

    label_to_color = {
        lab: color_cycle[i % len(color_cycle)]
        for i, lab in enumerate(label_names)
    }

    n_cells = ep.delta_ff.shape[0]

    # 每个 ROI 决定显示颜色
    # 单标签：该标签颜色
    # 多标签：黑色
    # 未标记：灰色
    roi_colors = []
    keep_mask = np.ones(n_cells, dtype=bool)

    selected_label_set = set(label_names)

    for i in range(n_cells):
        labs = ep.roi_labels[i] if ep.roi_labels is not None else set()
        matched = [lab for lab in label_names if lab in labs]

        if len(matched) == 0:
            roi_colors.append("lightgray")
            if show_only_labeled:
                keep_mask[i] = False
        elif len(matched) == 1:
            roi_colors.append(label_to_color[matched[0]])
        else:
            roi_colors.append("black")

    idx_to_plot = np.where(keep_mask)[0]
    if len(idx_to_plot) == 0:
        raise ValueError("No cells to plot for the selected labels/settings.")

    # 排序：先按标签，再按 peak time
    def sort_key(i: int):
        labs = ep.roi_labels[i] if ep.roi_labels is not None else set()
        matched = [lab for lab in label_names if lab in labs]

        if len(matched) == 0:
            group_rank = len(label_names) + 1
        elif len(matched) == 1:
            group_rank = label_names.index(matched[0])
        else:
            group_rank = len(label_names)  # multi-label 放在单标签后面

        peak_idx = int(np.nanargmax(ep.denoised[i])) if np.any(np.isfinite(ep.denoised[i])) else 0
        return (group_rank, peak_idx, i)

    ordered_idx = np.array(sorted(idx_to_plot.tolist(), key=sort_key), dtype=int)

    fig, axes = plt.subplots(1, 3, figsize=(18, 8), sharex=True)

    for ax, (arr, title) in zip(axes, panels):
        arr_plot = arr.copy()

        if use_zscore:
            arr_plot = _zscore_rows(arr_plot)

        step = max(0.3, float(np.nanpercentile(np.abs(arr_plot), 95)) * 2)

        for row, k in enumerate(ordered_idx):
            ax.plot(
                time_s,
                arr_plot[k] + step * row,
                color=roi_colors[k],
                lw=0.6,
            )

        ax.set_title(title)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("stacked cells")
        ax.axis("tight")

    # 图例
    legend_handles = []
    legend_labels = []

    for lab in label_names:
        handle = plt.Line2D([0], [0], color=label_to_color[lab], lw=2)
        legend_handles.append(handle)
        legend_labels.append(lab)

    if any(len([lab for lab in label_names if lab in (ep.roi_labels[i] or set())]) >= 2 for i in range(n_cells)):
        legend_handles.append(plt.Line2D([0], [0], color="black", lw=2))
        legend_labels.append("multi-label")

    if not show_only_labeled:
        legend_handles.append(plt.Line2D([0], [0], color="lightgray", lw=2))
        legend_labels.append("unlabeled")

    axes[0].legend(legend_handles, legend_labels, fontsize=8, loc="upper right")

    fig.suptitle(
        f"Episode {episode_index}: {Path(ep.motherfile).name}\n"
        f"{ep.start_s:.3f}s - {ep.end_s:.3f}s"
    )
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
    return {
        "n_active_cells": int(np.sum(active))
    }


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


def plot_cell_heatmap_by_labels_ep(
    ep,
    episode_index: int,
    label_names: list[str] | None = None,
    use_zscore: bool = True,
    sort_within_label_by_peak: bool = True,
    include_unlabeled: bool = False,
    remove_population_mean: bool = False,
    sort_mode: str = "peak"   
):
    import numpy as np
    import matplotlib.pyplot as plt

    if ep.delta_ff is None:
        raise ValueError("ep.delta_ff is None.")

    time_s = np.arange(ep.delta_ff.shape[1]) / float(ep.fs)

    if label_names is None:
        label_names = list(ep.named_masks.keys())

    ordered_idx = []
    label_boundaries = []
    label_display_names = []

    assigned = set()
    start = 0

    for name in label_names:
        idx = ep.named_masks.get(name, np.array([], dtype=int))
        idx = np.array([i for i in idx if i not in assigned], dtype=int)

        if len(idx) == 0:
            continue

        if sort_mode is not None:
        
            if sort_mode == "peak":
                peak_times = np.nanargmax(ep.delta_ff[idx, :], axis=1)
                order = np.argsort(peak_times)
                idx = idx[order]
        
            elif sort_mode == "onset":
                latency_all = compute_latency_from_episode(
                    ep,
                    trace_type="delta_ff",
                    latency_type="onset",
                    threshold_z=2.0,
                )
        
                latency = latency_all[idx]
                valid = np.isfinite(latency)
        
                idx = idx[valid]
                latency = latency[valid]
        
                order = np.argsort(latency)
                idx = idx[order]
        
            else:
                raise ValueError("sort_mode must be 'peak', 'onset', or None")

        ordered_idx.extend(idx.tolist())
        assigned.update(idx.tolist())

        end = start + len(idx)
        label_boundaries.append((start, end))
        label_display_names.append(name)
        start = end

    if include_unlabeled:
        unlabeled_idx = np.array(
            [i for i in range(ep.delta_ff.shape[0]) if i not in assigned],
            dtype=int
        )

        if len(unlabeled_idx) > 0:
            ordered_idx.extend(unlabeled_idx.tolist())
            end = start + len(unlabeled_idx)
            label_boundaries.append((start, end))
            label_display_names.append("unlabeled")
            start = end

    if len(ordered_idx) == 0:
        raise ValueError("No cells available.")

    mat = ep.delta_ff[np.asarray(ordered_idx), :]
    
    if remove_population_mean:
        pop_mean = np.nanmean(mat, axis=0, keepdims=True)
        mat = mat - pop_mean
        
    if use_zscore:
        mu = np.nanmean(mat, axis=1, keepdims=True)
        sd = np.nanstd(mat, axis=1, keepdims=True)
        sd[sd == 0] = 1
        plot_mat = (mat - mu) / sd
        cbar_label = "z-score"
    else:
        plot_mat = mat
        cbar_label = "ΔF/F"


    
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(
        plot_mat,
        aspect="auto",
        cmap="RdBu_r",
        extent=[time_s[0], time_s[-1], plot_mat.shape[0], 0],
    )

    for _, end in label_boundaries[:-1]:
        ax.axhline(end, color="w", lw=1)

    yticks = []
    ylabels = []
    for (s, e), label in zip(label_boundaries, label_display_names):
        yticks.append((s + e) / 2)
        ylabels.append(label)

    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("cells")
    ax.set_title(f"Episode {episode_index}: heatmap by labels")

    plt.colorbar(im, ax=ax, label=cbar_label)
    plt.tight_layout()
    plt.show()
    
    return fig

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
        "recording_id": rec.recording_id,
        "fish_id": rec.fish_id,
    }
    
def episode_to_summary_row(ep: Episode, idx: int) -> dict[str, Any]:
    return {
        "episode_index": idx,
        "recording_index": ep.recording_index,
        "motherfile": ep.motherfile,
        "start_s": ep.start_s,
        "end_s": ep.end_s,
        "duration_s": ep.end_s - ep.start_s,
        "n_cells": ep.delta_ff.shape[0],
    }


def label_summary_rows_for_episode(ep: Episode, episode_index: int) -> list[dict[str, Any]]:
    rows = []

    for name, idx in ep.named_masks.items():
        rows.append({
            "episode_index": episode_index,
            "recording_index": ep.recording_index,
            "motherfile": ep.motherfile,
            "label_name": name,
            "n_cells": int(len(idx)),
        })

    return rows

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

# ============================================================================
# SECTION 16. FUNCTIONAL CLUSTERING BY CORRELATION
# ============================================================================

def get_episode_trace_matrix(
    ep: Episode,
    trace_type: str = "denoised",
    preprocess: str | None = None,
    smooth_sigma: float = 1.0,
    remove_population_mean: bool = False,
) -> np.ndarray:
    """
    Backward-compatible wrapper.
    """
    return prepare_trace_matrix(
        ep,
        trace_type=trace_type,
        preprocess=preprocess,
        smooth_sigma=smooth_sigma,
        remove_population_mean=remove_population_mean,
    )
    
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform
from scipy.stats import zscore


def cluster_episode_by_correlation(
    ep: Episode,
    n_clusters: int = 3,
    trace_type: str = "delta_ff",
    preprocess: str | None = "zscore",
    smooth_sigma: float = 1.0,
    remove_population_mean: bool = True,
):
    """
    Cluster cells within one episode based on correlation of activity traces.

    Parameters
    ----------
    ep : Episode
        One selected activity episode.
    n_clusters : int
        Number of functional clusters.
    use_zscore : bool
        Z-score each cell trace across time before correlation.
    remove_population_mean : bool
        Remove global population activity shared by all cells.

    Returns
    -------
    cluster_id : np.ndarray
        Cluster label for each cell, shape = (n_cells,)
    corr : np.ndarray
        Cell-cell correlation matrix.
    Z : linkage matrix
        Hierarchical clustering linkage.
    X_used : np.ndarray
        Processed activity matrix used for clustering.
    """
    X = prepare_trace_matrix(
        ep,
        trace_type=trace_type,
        preprocess=preprocess,
        smooth_sigma=smooth_sigma,
        remove_population_mean=remove_population_mean,
    )

    corr = np.corrcoef(X)
    corr = np.nan_to_num(corr, nan=0.0)

    dist = 1 - corr
    np.fill_diagonal(dist, 0)
    dist = np.clip(dist, 0, 2)

    condensed_dist = squareform(dist, checks=False)
    Z = linkage(condensed_dist, method="complete")
    cluster_id = fcluster(Z, t=n_clusters, criterion="maxclust")

    return cluster_id, corr, Z, X

def plot_episode_functional_clusters(
    ep: Episode,
    episode_index: int,
    n_clusters: int = 3,
    trace_type: str = "denoised",
    preprocess: str | None = "zscore",
    smooth_sigma: float = 1.0,
    remove_population_mean: bool = True,
):
    """
    Full visualization for one episode:
    1) correlation matrix
    2) activity heatmap sorted by cluster
    3) spatial cluster map
    4) cluster mean traces
    """
    cluster_id, corr, Z, X_used = cluster_episode_by_correlation(
        ep,
        n_clusters=n_clusters,
        trace_type=trace_type,
        preprocess=preprocess,
        smooth_sigma=smooth_sigma,
        remove_population_mean=remove_population_mean,
    )

    time_s = np.arange(X_used.shape[1]) / float(ep.fs)

    # sort cells by cluster, then by peak time
    peak_time = np.nanargmax(X_used, axis=1)
    order = np.lexsort((peak_time, cluster_id))
    sorted_clusters = cluster_id[order]
    # cluster boundaries
    boundaries = np.where(np.diff(sorted_clusters) != 0)[0] + 1
    centers = []
    labels = []
    start = 0
    for b in list(boundaries) + [len(sorted_clusters)]:
        centers.append((start + b) / 2)
        labels.append(str(sorted_clusters[start]))
        start = b
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. correlation matrix
    im0 = axes[0, 0].imshow(
        corr[np.ix_(order, order)],
        aspect="auto",
        #cmap="viridis",
        cmap = 'RdBu_r',
        vmin=-1,
        vmax=1,
    )
    axes[0, 0].set_title("Cell-cell correlation matrix")
    axes[0, 0].set_xlabel("cells sorted by cluster")
    axes[0, 0].set_ylabel("cells sorted by cluster")
    plt.colorbar(im0, ax=axes[0, 0], label="correlation")
    for b in boundaries:
        axes[0, 0].axhline(b - 0.5, color="black", lw=1.2)
        axes[0, 0].axvline(b - 0.5, color="black", lw=1.2)

    axes[0, 0].set_xticks(centers)
    axes[0, 0].set_yticks(centers)
    axes[0, 0].set_xticklabels(labels)
    axes[0, 0].set_yticklabels(labels)

    # 2. activity heatmap
    im1 = axes[0, 1].imshow(
        X_used[order],
        aspect="auto",
        cmap="RdBu_r",
        extent=[time_s[0], time_s[-1], len(order), 0],
    )
    axes[0, 1].set_title("Activity heatmap sorted by cluster")
    axes[0, 1].set_xlabel("time (s)")
    axes[0, 1].set_ylabel("cells")
    plt.colorbar(im1, ax=axes[0, 1], label="activity")
    for b in boundaries:
        axes[0, 1].axhline(b, color="black", lw=1.2)

    axes[0, 1].set_yticks(centers)
    axes[0, 1].set_yticklabels(labels)

    # 3. spatial map
    sc = axes[1, 0].scatter(
        ep.roi_x,
        ep.roi_y,
        c=cluster_id,
        s=40,
        cmap="Paired",
        alpha=0.85,
    )
    axes[1, 0].invert_yaxis()
    axes[1, 0].set_title("Spatial map of functional clusters")
    axes[1, 0].set_xlabel("x")
    axes[1, 0].set_ylabel("y")
    plt.colorbar(sc, ax=axes[1, 0], label="cluster")

    # 4. cluster mean traces
    X_plot = ep.denoised if ep.denoised is not None else X_used
    
    for c in sorted(np.unique(cluster_id)):
        idx = np.where(cluster_id == c)[0]
        mean_trace = np.nanmean(X_plot[idx], axis=0)
        axes[1, 1].plot(time_s, mean_trace, lw=1.5, label=f"cluster {c} n={len(idx)}")

    axes[1, 1].set_title("Mean activity per cluster")
    axes[1, 1].set_xlabel("time (s)")
    axes[1, 1].set_ylabel("mean activity")
    axes[1, 1].legend()

    fig.suptitle(
        f"Episode {episode_index}: functional clustering\n"
        f"{ep.start_s:.2f}s - {ep.end_s:.2f}s"
    )

    fig.tight_layout()
    plt.show(block=False)

    return cluster_id, corr, Z, X_used,fig


# ------------------------------------------------------------------------------# 
# --------------------------     PLOTING     -----------------------------------# 
# ------------------------------------------------------------------------------# 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def cluster_label_latency_analysis(
    ep,
    episode_index: int,
    n_clusters: int = 6,
    trace_type: str = "delta_ff",
    use_zscore: bool = True,
    remove_population_mean: bool = False,
    label_names=None,
    min_cells_per_label: int = 3,
):
    """
    Quantify relationship between functional clusters and biological labels.

    Outputs:
    1) cluster x label count matrix
    2) P(label | cluster)
    3) P(cluster | label)
    4) per-cell latency table
    5) summary latency by cluster and label
    """

    cluster_id, corr, Z, X_used = cluster_episode_by_correlation(
        ep,
        n_clusters=n_clusters,
        trace_type=trace_type,
        use_zscore=use_zscore,
        remove_population_mean=remove_population_mean,
    )

    time_s = np.arange(X_used.shape[1]) / float(ep.fs)

    if label_names is None:
        label_names = sorted(ep.named_masks.keys(), key=str.lower)

    label_names = [normalize_label_name(x) for x in label_names]

    n_cells = X_used.shape[0]

    # ------------------------------------------------------------
    # 1. assign one biological label per cell
    #    multi-label cells are assigned to the first matching label
    #    unlabeled cells are ignored in label-based matrices
    # ------------------------------------------------------------
    cell_label = np.array(["unlabeled"] * n_cells, dtype=object)

    for lab in label_names:
        idx = np.asarray(ep.named_masks.get(lab, []), dtype=int)
        idx = idx[(idx >= 0) & (idx < n_cells)]

        for i in idx:
            if cell_label[i] == "unlabeled":
                cell_label[i] = lab
            else:
                cell_label[i] = "multi_label"

    valid_label_mask = np.isin(cell_label, label_names)

    # ------------------------------------------------------------
    # 2. latency per cell
    # ------------------------------------------------------------
    peak_idx = np.nanargmax(X_used, axis=1)
    peak_time_s = time_s[peak_idx]
    peak_value = np.nanmax(X_used, axis=1)

    # onset latency: first time point crossing z-threshold
    threshold_z = 2.0
    onset_time_s = np.full(n_cells, np.nan)
    
    for i in range(n_cells):
        trace = X_used[i]
    
        mu = np.nanmean(trace)
        sd = np.nanstd(trace)
    
        if sd <= 0 or not np.isfinite(sd):
            continue
    
        z = (trace - mu) / sd
        above = np.where(z >= threshold_z)[0]
    
        if len(above) > 0:
            onset_time_s[i] = time_s[above[0]]
            

    cell_table = pd.DataFrame({
        "episode_index": episode_index,
        "cell_index": np.arange(n_cells),
        "cluster": cluster_id.astype(int),
        "label": cell_label,
        "peak_time_s": peak_time_s,
        "onset_time_s": onset_time_s,
        "peak_value": peak_value,
    })

    # ------------------------------------------------------------
    # 3. cluster x label count matrix
    # ------------------------------------------------------------
    cluster_values = sorted(np.unique(cluster_id).astype(int))

    count_mat = pd.DataFrame(
        0,
        index=[f"cluster_{c}" for c in cluster_values],
        columns=label_names,
        dtype=int,
    )

    for c in cluster_values:
        for lab in label_names:
            count_mat.loc[f"cluster_{c}", lab] = int(
                np.sum((cluster_id == c) & (cell_label == lab))
            )

    # P(label | cluster)
    p_label_given_cluster = count_mat.div(
        count_mat.sum(axis=1).replace(0, np.nan),
        axis=0,
    )

    # P(cluster | label)
    p_cluster_given_label = count_mat.div(
        count_mat.sum(axis=0).replace(0, np.nan),
        axis=1,
    )

    # ------------------------------------------------------------
    # 4. latency summary
    # ------------------------------------------------------------
    latency_by_cluster = (
        cell_table
        .groupby("cluster")
        .agg(
            n_cells=("cell_index", "count"),
    
            median_peak_time_s=("peak_time_s", "median"),
            q25_peak_time_s=("peak_time_s", lambda x: np.nanpercentile(x, 25)),
            q75_peak_time_s=("peak_time_s", lambda x: np.nanpercentile(x, 75)),
    
            median_onset_time_s=("onset_time_s", "median"),
            q25_onset_time_s=("onset_time_s", lambda x: np.nanpercentile(x.dropna(), 25) if len(x.dropna()) else np.nan),
            q75_onset_time_s=("onset_time_s", lambda x: np.nanpercentile(x.dropna(), 75) if len(x.dropna()) else np.nan),
    
            median_peak_value=("peak_value", "median"),
        )
        .reset_index()
    )

    labeled_cell_table = cell_table[cell_table["label"].isin(label_names)].copy()

    latency_by_label = (
        labeled_cell_table
        .groupby("label")
        .agg(
            n_cells=("cell_index", "count"),
            median_peak_time_s=("peak_time_s", "median"),
            q25_peak_time_s=("peak_time_s", lambda x: np.nanpercentile(x, 25)),
            q75_peak_time_s=("peak_time_s", lambda x: np.nanpercentile(x, 75)),
            median_peak_value=("peak_value", "median"),
        )
        .reset_index()
    )

    latency_by_label = latency_by_label[
        latency_by_label["n_cells"] >= min_cells_per_label
    ].copy()

    results = {
        "cluster_id": cluster_id,
        "corr": corr,
        "X_used": X_used,
        "cell_table": cell_table,
        "count_mat": count_mat,
        "p_label_given_cluster": p_label_given_cluster,
        "p_cluster_given_label": p_cluster_given_label,
        "latency_by_cluster": latency_by_cluster,
        "latency_by_label": latency_by_label,
    }

    return results

from scipy.stats import kruskal


def test_latency_difference_between_clusters(
    results,
    latency_col: str = "onset_time_s",
):
    """
    Test whether functional clusters have different latencies.

    latency_col:
    - "onset_time_s" recommended
    - "peak_time_s" also possible
    """

    cell_table = results["cell_table"]

    groups = []
    cluster_ids = sorted(cell_table["cluster"].unique())

    for c in cluster_ids:
        vals = cell_table.loc[
            cell_table["cluster"] == c,
            latency_col
        ].dropna().values

        if len(vals) > 0:
            groups.append(vals)

    if len(groups) < 2:
        return {
            "latency_col": latency_col,
            "kruskal_H": np.nan,
            "p_value": np.nan,
            "n_clusters": len(groups),
        }

    H, p = kruskal(*groups)

    return {
        "latency_col": latency_col,
        "kruskal_H": float(H),
        "p_value": float(p),
        "n_clusters": len(groups),
    }
    
def plot_cluster_label_latency_results(results, episode_index: int):
    count_mat = results["count_mat"]
    p_label_given_cluster = results["p_label_given_cluster"]
    p_cluster_given_label = results["p_cluster_given_label"]
    cell_table = results["cell_table"]
    latency_by_cluster = results["latency_by_cluster"]
    latency_by_label = results["latency_by_label"]

    # ------------------------------------------------------------
    # 1. count matrix
    # ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(count_mat.values, aspect="auto", cmap="Reds")
    ax.set_xticks(np.arange(count_mat.shape[1]))
    ax.set_xticklabels(count_mat.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(count_mat.shape[0]))
    ax.set_yticklabels(count_mat.index)
    ax.set_title(f"Episode {episode_index}: cluster × label counts")
    plt.colorbar(im, ax=ax, label="cell count")
    plt.tight_layout()
    plt.show()

    # ------------------------------------------------------------
    # 2. P(label | cluster)
    # ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(p_label_given_cluster.values, aspect="auto", cmap="Reds", vmin=0, vmax=1)
    ax.set_xticks(np.arange(p_label_given_cluster.shape[1]))
    ax.set_xticklabels(p_label_given_cluster.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(p_label_given_cluster.shape[0]))
    ax.set_yticklabels(p_label_given_cluster.index)
    ax.set_title(f"Episode {episode_index}: P(label | cluster)")
    plt.colorbar(im, ax=ax, label="fraction")
    plt.tight_layout()
    plt.show()

    # ------------------------------------------------------------
    # 3. P(cluster | label)
    # ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(p_cluster_given_label.values, aspect="auto", cmap="Reds", vmin=0, vmax=1)
    ax.set_xticks(np.arange(p_cluster_given_label.shape[1]))
    ax.set_xticklabels(p_cluster_given_label.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(p_cluster_given_label.shape[0]))
    ax.set_yticklabels(p_cluster_given_label.index)
    ax.set_title(f"Episode {episode_index}: P(cluster | label)")
    plt.colorbar(im, ax=ax, label="fraction")
    plt.tight_layout()
    plt.show()

    # ------------------------------------------------------------
    # 4. latency by cluster
    # ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(
        latency_by_cluster["cluster"],
        latency_by_cluster["median_peak_time_s"],
        yerr=[
            latency_by_cluster["median_peak_time_s"] - latency_by_cluster["q25_peak_time_s"],
            latency_by_cluster["q75_peak_time_s"] - latency_by_cluster["median_peak_time_s"],
        ],
        fmt="o-",
        capsize=4,
    )
    ax.set_xlabel("functional cluster")
    ax.set_ylabel("peak time within episode (s)")
    ax.set_title(f"Episode {episode_index}: latency by cluster")
    plt.tight_layout()
    plt.show()

    # ------------------------------------------------------------
    # 5. latency by biological label
    # ------------------------------------------------------------
    if len(latency_by_label) > 0:
        fig, ax = plt.subplots(figsize=(8, 4))
        x = np.arange(len(latency_by_label))
        ax.errorbar(
            x,
            latency_by_label["median_peak_time_s"],
            yerr=[
                latency_by_label["median_peak_time_s"] - latency_by_label["q25_peak_time_s"],
                latency_by_label["q75_peak_time_s"] - latency_by_label["median_peak_time_s"],
            ],
            fmt="o",
            capsize=4,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(latency_by_label["label"], rotation=45, ha="right")
        ax.set_ylabel("peak time within episode (s)")
        ax.set_title(f"Episode {episode_index}: latency by biological label")
        plt.tight_layout()
        plt.show()

    return

# ============================================================================
# SECTION 16. WITHIN-LABEL FUNCTIONAL SUBTYPE ANALYSIS
# ============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.signal import find_peaks
from scipy.stats import kruskal

def prepare_trace_matrix(
    source,
    trace_type: str = "delta_ff",
    preprocess: str | None = None,
    smooth_sigma: float = 1.0,
    remove_population_mean: bool = False,
) -> np.ndarray:
    """
    This function provides a unified preprocessing pipeline for:
    
    - ROI plotting
    - functional clustering
    - latency clustering
    - annotation
    - spatial firing sequence analysis
    
    All analysis/plotting functions should use this function
    to ensure consistent data handling.
    
    
    Parameters
    ----------
    source :
        Recording or Episode object.
    
    trace_type : str
        Which signal source to use.
    
        Options:
        - "delta_ff"
            Raw ΔF/F traces.
    
        - "denoised"
            Denoised traces.
            Recommended for most analyses.
    
        - "detrended"
            Detrended traces.
    
        - "raw"
            Raw fluorescence (c_raw).
    
    
    preprocess : str or None
        Optional preprocessing.
    
        Options:
        - None
            No preprocessing.
    
        - "zscore"
            Z-score each ROI independently.
            Useful for:
                - functional clustering
                - correlation analysis
                - heatmaps
    
        - "smooth"
            Temporal Gaussian smoothing only.
    
        - "zscore_smooth"
            Apply smoothing + z-score.
    
        Recommended:
        - clustering:
            preprocess="zscore"
    
        - annotation / latency:
            preprocess=None
    
    
    smooth_sigma : float or None
        Gaussian smoothing sigma (frames).
    
        Examples:
        - None
            No smoothing.
    
        - 1.0
            Mild smoothing.
    
        - 2.0
            Stronger smoothing.
    
        Recommended:
        - denoised traces:
            smooth_sigma=None
    
        - noisy delta_ff:
            smooth_sigma=1.0
    
    
    remove_population_mean : bool
        Remove global population activity.
    
        If True:
            subtract mean activity across all ROIs at each timepoint.
    
        Useful for:
            - functional clustering
            - correlation structure
            - detecting subnetworks
    
        Not recommended for:
            - manual annotation
            - amplitude interpretation
    
    
    Typical presets
    ----------------
    
    # Functional clustering
    trace_type="denoised"
    preprocess="zscore"
    smooth_sigma=None
    remove_population_mean=True
    
    
    # Latency analysis
    trace_type="denoised"
    preprocess=None
    smooth_sigma=None
    remove_population_mean=False
    
    
    # Manual annotation
    trace_type="denoised"
    preprocess=None
    smooth_sigma=None
    remove_population_mean=False
    
    
    # Noisy raw delta_ff
    trace_type="delta_ff"
    preprocess="smooth"
    smooth_sigma=1.0
    remove_population_mean=False
    """

    trace_type = trace_type.lower()

    if trace_type in {"delta_ff", "dff", "deltaff"}:
        arr = source.delta_ff
    elif trace_type in {"denoised", "denoise"}:
        arr = source.denoised
    elif trace_type in {"detrended", "detrend"}:
        arr = source.detrended
    elif trace_type in {"raw", "c_raw"}:
        arr = source.c_raw
    else:
        raise ValueError(
            "trace_type must be 'delta_ff', 'denoised', 'detrended', or 'raw'"
        )

    if arr is None:
        raise ValueError(f"source.{trace_type} is None")

    out = np.asarray(arr, dtype=float).copy()

    if remove_population_mean:
        pop = np.nanmean(out, axis=0, keepdims=True)
        out = out - pop

    if preprocess is None:
        return out

    preprocess = preprocess.lower()

    if (
    preprocess is not None
    and "smooth" in preprocess
    and smooth_sigma is not None
    and smooth_sigma > 0
):
        out = ndimage.gaussian_filter1d(
            out,
            sigma=smooth_sigma,
            axis=1,
            mode="nearest",
        )

    if "zscore" in preprocess:
        mu = np.nanmean(out, axis=1, keepdims=True)
        sd = np.nanstd(out, axis=1, keepdims=True)
        sd[sd == 0] = 1.0
        out = (out - mu) / sd

    return out
# ----------------------------------------------------------------------------
# 16.1 Basic feature extraction: peak time
# ----------------------------------------------------------------------------
def compute_peak_times_ep(
    ep: Episode,
    use_denoised: bool = True,
) -> np.ndarray:
    """
    Compute peak time for every ROI within one episode.
    Peak time is relative to episode start.
    """
    arr = ep.denoised if use_denoised and ep.denoised is not None else ep.delta_ff

    if arr is None:
        raise ValueError("ep.delta_ff / ep.denoised missing.")

    peak_idx = np.nanargmax(arr, axis=1)
    peak_time = peak_idx / float(ep.fs)

    return peak_time

def compute_cell_latency_ep(
    ep: Episode,
    trace_type: str = "delta_ff",
    latency_type: str = "onset",   # "onset" or "peak"
    threshold_z: float = 2.0,
) -> np.ndarray:
    """
    Compute latency for each cell within one episode.

    latency_type:
    - "peak": time of maximum activity
    - "onset": first time trace crosses threshold_z after z-scoring
    """

    if trace_type == "delta_ff":
        arr = ep.delta_ff
    elif trace_type == "denoised":
        arr = ep.denoised
    elif trace_type == "detrended":
        arr = ep.detrended
    else:
        raise ValueError("trace_type must be 'delta_ff', 'denoised', or 'detrended'.")

    if arr is None:
        raise ValueError(f"ep.{trace_type} is None.")

    n_cells, n_frames = arr.shape
    time_s = np.arange(n_frames) / float(ep.fs)

    latency = np.full(n_cells, np.nan)

    for i in range(n_cells):
        trace = arr[i].astype(float)

        if latency_type == "peak":
            latency[i] = time_s[np.nanargmax(trace)]

        elif latency_type == "onset":
            mu = np.nanmean(trace)
            sd = np.nanstd(trace)

            if sd <= 0 or not np.isfinite(sd):
                continue

            z = (trace - mu) / sd
            above = np.where(z >= threshold_z)[0]

            if len(above) > 0:
                latency[i] = time_s[above[0]]

        else:
            raise ValueError("latency_type must be 'onset' or 'peak'.")

    return latency
    
def get_label_peak_times_ep(
    ep: Episode,
    label_name: str,
    use_denoised: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Get ROI indices and peak times for one label within one episode.
    """
    label_name = normalize_label_name(label_name)

    if ep.named_masks is None or label_name not in ep.named_masks:
        raise ValueError(f"No ROI found for label '{label_name}'.")

    idx = ep.named_masks[label_name]

    if len(idx) == 0:
        raise ValueError(f"No ROI found for label '{label_name}'.")

    peak_time = compute_peak_times_ep(ep, use_denoised=use_denoised)

    return idx, peak_time[idx]


# ----------------------------------------------------------------------------
# 16.2 First inspection: histogram
# ----------------------------------------------------------------------------

def plot_label_peak_histogram(
    ep: Episode,
    label_name: str,
    bins: int = 30,
    use_denoised: bool = True,
) -> None:
    """
    Plot peak-time distribution for one label.
    """
    idx, label_peak_time = get_label_peak_times_ep(
        ep,
        label_name,
        use_denoised=use_denoised,
    )

    fig, ax = plt.subplots(figsize=(7, 4))

    ax.hist(label_peak_time, bins=bins, alpha=0.8)
    ax.set_title(f"{label_name}: peak time distribution, n={len(idx)}")
    ax.set_xlabel("peak time (s)")
    ax.set_ylabel("cell count")

    plt.tight_layout()
    plt.show(block=False)


# ----------------------------------------------------------------------------
# 16.3 Decide k by silhouette score
# ----------------------------------------------------------------------------

def evaluate_label_peak_k(
    rec: Recording,
    label_name: str,
    k_range: range = range(2, 6),
    use_denoised: bool = True,
) -> pd.DataFrame:
    """
    Test different k values using 1D peak-time clustering.

    Returns
    -------
    pd.DataFrame with k and silhouette score.
    """
    idx, label_peak_time = get_label_peak_times_ep(
        rec,
        label_name,
        use_denoised=use_denoised,
    )

    X = label_peak_time.reshape(-1, 1)

    rows = []

    for k in k_range:
        if len(X) <= k:
            continue

        km = KMeans(n_clusters=k, random_state=0, n_init="auto")
        sublabels = km.fit_predict(X)

        score = silhouette_score(X, sublabels)

        rows.append({
            "label": label_name,
            "k": k,
            "silhouette": float(score),
            "n_cells": int(len(idx)),
        })

    return pd.DataFrame(rows)


def choose_best_k_by_peak(
    rec: Recording,
    label_name: str,
    k_range: range = range(2, 6),
    min_silhouette: float = 0.35,
    use_denoised: bool = True,
) -> int:
    """
    Choose best k based on silhouette score.

    If no k passes min_silhouette, return 1.
    """
    df = evaluate_label_peak_k(
        rec,
        label_name,
        k_range=k_range,
        use_denoised=use_denoised,
    )

    if len(df) == 0:
        return 1

    best_row = df.sort_values("silhouette", ascending=False).iloc[0]

    if best_row["silhouette"] < min_silhouette:
        return 1

    return int(best_row["k"])


# ----------------------------------------------------------------------------
# 16.4 Cluster within one label by peak time
# ----------------------------------------------------------------------------

def cluster_within_label_by_peak(
    rec: Recording,
    label_name: str,
    k: int | None = None,
    use_denoised: bool = True,
    min_silhouette: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Cluster cells within one anatomical label by peak time.

    Returns
    -------
    idx : np.ndarray
        Original ROI indices.
    sublabels : np.ndarray
        Subtype label for each ROI in idx.
    summary : pd.DataFrame
        Per-subtype summary.
    """
    idx, label_peak_time = get_label_peak_times_ep(
        rec,
        label_name,
        use_denoised=use_denoised,
    )

    if k is None:
        k = choose_best_k_by_peak(
            rec,
            label_name,
            min_silhouette=min_silhouette,
            use_denoised=use_denoised,
        )

    if k <= 1:
        sublabels = np.zeros(len(idx), dtype=int)
    else:
        X = label_peak_time.reshape(-1, 1)
        km = KMeans(n_clusters=k, random_state=0, n_init="auto")
        sublabels = km.fit_predict(X)

        # reorder subtype labels by mean peak time: 0 = earliest
        subtype_means = {
            old_lab: np.nanmean(label_peak_time[sublabels == old_lab])
            for old_lab in np.unique(sublabels)
        }

        ordered_old = sorted(subtype_means, key=subtype_means.get)
        remap = {old: new for new, old in enumerate(ordered_old)}
        sublabels = np.array([remap[x] for x in sublabels], dtype=int)

    rows = []

    for s in np.unique(sublabels):
        mask = sublabels == s
        rows.append({
            "label": label_name,
            "subtype_id": int(s),
            "n_cells": int(np.sum(mask)),
            "mean_peak_time": float(np.nanmean(label_peak_time[mask])),
            "median_peak_time": float(np.nanmedian(label_peak_time[mask])),
            "std_peak_time": float(np.nanstd(label_peak_time[mask])),
        })

    summary = pd.DataFrame(rows)

    return idx, sublabels, summary


# ----------------------------------------------------------------------------
# 16.5 Auto-name subtypes: early / mid / late
# ----------------------------------------------------------------------------

def name_subtypes_by_peak(summary: pd.DataFrame) -> dict[int, str]:
    """
    Name subtypes based on peak-time order.
    """
    subtype_ids = summary.sort_values("mean_peak_time")["subtype_id"].tolist()
    n = len(subtype_ids)

    if n == 1:
        names = ["single"]
    elif n == 2:
        names = ["early", "late"]
    elif n == 3:
        names = ["early", "mid", "late"]
    else:
        names = [f"subtype_{i}" for i in range(n)]

    return {
        int(subtype_id): name
        for subtype_id, name in zip(subtype_ids, names)
    }


# ----------------------------------------------------------------------------
# 16.6 Visualization: spatial subtype map
# ----------------------------------------------------------------------------

def plot_label_subtypes_spatial(
    rec: Recording,
    label_name: str,
    idx: np.ndarray,
    sublabels: np.ndarray,
    subtype_names: dict[int, str] | None = None,
) -> None:
    """
    Plot spatial distribution of subtypes within one label.
    """
    fig, ax = plt.subplots(figsize=(7, 6))

    scatter = ax.scatter(
        rec.roi_x[idx],
        rec.roi_y[idx],
        c=sublabels,
        cmap="tab10",
        s=45,
        alpha=0.9,
    )

    ax.invert_yaxis()
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"{label_name}: spatial subtypes")

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("subtype")

    if subtype_names is not None:
        handles = []
        labels = []

        for subtype_id in sorted(subtype_names):
            handles.append(
                plt.Line2D(
                    [0],
                    [0],
                    marker="o",
                    linestyle="",
                    markersize=8,
                    label=subtype_names[subtype_id],
                )
            )
            labels.append(f"{subtype_id}: {subtype_names[subtype_id]}")

        ax.legend(handles, labels, fontsize=8, loc="best")

    plt.tight_layout()
    plt.show(block=False)


# ----------------------------------------------------------------------------
# 16.7 Visualization: subtype mean traces
# ----------------------------------------------------------------------------

def plot_label_subtype_mean_traces(
    ep: Episode,
    label_name: str,
    idx: np.ndarray,
    sublabels: np.ndarray,
    subtype_names: dict[int, str] | None = None,
    use_denoised: bool = True,
) -> None:
    """
    Plot average trace of each subtype within ONE episode.
    """

    arr = ep.denoised if use_denoised and ep.denoised is not None else ep.delta_ff

    if arr is None:
        raise ValueError("ep.delta_ff / ep.denoised missing.")

    # ❗Episode 没有 time_s → 自己构建
    time_s = np.arange(arr.shape[1], dtype=float) / float(ep.fs)

    fig, ax = plt.subplots(figsize=(9, 4))

    for s in sorted(np.unique(sublabels)):
        sub_idx = idx[sublabels == s]
        mean_trace = np.nanmean(arr[sub_idx], axis=0)

        name = subtype_names.get(int(s), f"subtype {s}") if subtype_names else f"subtype {s}"

        ax.plot(
            time_s,
            mean_trace,
            lw=2,
            label=f"{name}, n={len(sub_idx)}",
        )

    ax.set_title(f"{label_name}: subtype mean traces (episode)")
    ax.set_xlabel("time within episode (s)")
    ax.set_ylabel("mean ΔF/F")
    ax.axhline(0, ls="--", lw=0.8)
    ax.legend()

    plt.tight_layout()
    plt.show(block=False)

# ----------------------------------------------------------------------------
# 16.8 Statistical test: do subtypes differ in peak time?
# ----------------------------------------------------------------------------

def test_subtype_peak_time_difference(
    rec: Recording,
    label_name: str,
    idx: np.ndarray,
    sublabels: np.ndarray,
    use_denoised: bool = True,
) -> dict[str, float]:
    """
    Kruskal-Wallis test for peak-time difference among subtypes.
    """
    peak_time = compute_peak_times_ep(rec, use_denoised=use_denoised)
    label_peak_time = peak_time[idx]

    groups = [
        label_peak_time[sublabels == s]
        for s in sorted(np.unique(sublabels))
    ]

    if len(groups) < 2:
        return {
            "label": label_name,
            "n_subtypes": 1,
            "kruskal_H": np.nan,
            "p_value": np.nan,
        }

    stat, p = kruskal(*groups)

    return {
        "label": label_name,
        "n_subtypes": int(len(groups)),
        "kruskal_H": float(stat),
        "p_value": float(p),
    }


# ----------------------------------------------------------------------------
# 16.9 One-command full analysis for one label
# ----------------------------------------------------------------------------

def analyze_label_subtypes_ep(
    ep: Episode,
    label_name: str,
    k: int | None = None,
    bins: int = 30,
    min_silhouette: float = 0.35,
    use_denoised: bool = True,
) -> dict[str, Any]:

    plot_label_peak_histogram(
        ep,
        label_name,
        bins=bins,
        use_denoised=use_denoised,
    )

    k_eval = evaluate_label_peak_k(
        ep,
        label_name,
        use_denoised=use_denoised,
    )

    idx, sublabels, summary = cluster_within_label_by_peak(
        ep,
        label_name,
        k=k,
        use_denoised=use_denoised,
        min_silhouette=min_silhouette,
    )

    subtype_names = name_subtypes_by_peak(summary)
    summary["subtype_name"] = summary["subtype_id"].map(subtype_names)

    plot_label_subtypes_spatial(
        ep,
        label_name,
        idx,
        sublabels,
        subtype_names=subtype_names,
    )

    plot_label_subtype_mean_traces(
        ep,
        label_name,
        idx,
        sublabels,
        subtype_names=subtype_names,
        use_denoised=use_denoised,
    )

    stat_result = test_subtype_peak_time_difference(
        ep,
        label_name,
        idx,
        sublabels,
        use_denoised=use_denoised,
    )

    print("K evaluation:")
    print(k_eval)

    print("\nSubtype summary:")
    print(summary)

    print("\nPeak-time statistical test:")
    print(stat_result)

    return {
        "label": label_name,
        "idx": idx,
        "sublabels": sublabels,
        "summary": summary,
        "subtype_names": subtype_names,
        "k_eval": k_eval,
        "stat_result": stat_result,
    }



def compute_latency_from_episode(
    ep,
    trace_type="delta_ff",
    latency_type="onset", # onset or peak
    threshold_z=2.0,
    use_zscore_for_onset=True,
    preprocess=None,
    smooth_sigma=1.0,
    remove_population_mean=False,
):
    """
    Compute cell latency directly from episode traces.

    This is label-based / absolute timing analysis.
    It does NOT use cluster_result.
    """
    
    arr = prepare_trace_matrix(
        ep,
        trace_type=trace_type,
        preprocess=preprocess,
        smooth_sigma=smooth_sigma,
        remove_population_mean=remove_population_mean,
    )

    n_cells, n_frames = arr.shape
    time_s = np.arange(n_frames) / float(ep.fs)

    latency = np.full(n_cells, np.nan)

    for i in range(n_cells):
        trace = arr[i].astype(float)

        if latency_type == "peak":
            latency[i] = time_s[np.nanargmax(trace)]

        elif latency_type == "onset":
            if use_zscore_for_onset:
                mu = np.nanmean(trace)
                sd = np.nanstd(trace)

                if sd <= 0 or not np.isfinite(sd):
                    continue

                trace_for_threshold = (trace - mu) / sd
                threshold = threshold_z
            else:
                trace_for_threshold = trace
                threshold = threshold_z

            above = np.where(trace_for_threshold >= threshold)[0]

            if len(above) > 0:
                latency[i] = time_s[above[0]]

        else:
            raise ValueError("latency_type must be 'onset' or 'peak'.")

    return latency

def plot_label_firing_sequence_spatial_ep(
    ep,
    label_name: str,
    latency_type: str = "onset",
    trace_type: str = "delta_ff",
    threshold_z: float = 2.0,
    show_all_cells_background: bool = True,
    use_global_axis: bool = True,
    connect_sequence: bool = True,
):
    """
    Plot spatial firing sequence within one anatomical label.

    Cells are connected according to latency computed directly from ep traces.
    This is label-based and does not use cluster_result.
    """

    label_name = normalize_label_name(label_name)

    if ep.named_masks is None or label_name not in ep.named_masks:
        raise ValueError(f"Label '{label_name}' not found.")

    idx = np.asarray(ep.named_masks[label_name], dtype=int)

    if len(idx) < 2:
        raise ValueError(f"Need at least 2 cells in label '{label_name}'.")

    latency_all = compute_latency_from_episode(
        ep,
        trace_type=trace_type,
        latency_type=latency_type,
        threshold_z=threshold_z,
    )

    latency = latency_all[idx]

    valid = np.isfinite(latency)
    idx = idx[valid]
    latency = latency[valid]

    if len(idx) < 2:
        raise ValueError(f"Not enough valid latency values for label '{label_name}'.")

    order = np.argsort(latency)
    idx_ordered = idx[order]
    latency_ordered = latency[order]

    x = ep.roi_x[idx_ordered]
    y = ep.roi_y[idx_ordered]

    fig, ax = plt.subplots(figsize=(6, 7))

    if show_all_cells_background:
        ax.scatter(
            ep.roi_x,
            ep.roi_y,
            s=15,
            c="lightgray",
            alpha=0.3,
            zorder=1,
            label="all cells",
        )

    sc = ax.scatter(
        ep.roi_x[idx],
        ep.roi_y[idx],
        c=latency,
        cmap="Wistia",
        s=55,
        zorder=3,
    )
    
    if connect_sequence:
        ax.plot(
            x,
            y,
            "-k",
            lw=1.2,
            alpha=0.7,
            zorder=2,
        )

    ax.scatter(
        x[0],
        y[0],
        s=130,
        marker="*",
        color="lime",
        edgecolor="black",
        label="first",
        zorder=4,
    )

    ax.scatter(
        x[-1],
        y[-1],
        s=120,
        marker="X",
        color="red",
        edgecolor="black",
        label="last",
        zorder=4,
    )

    if use_global_axis:
        ax.set_xlim(np.nanmin(ep.roi_x) - 20, np.nanmax(ep.roi_x) + 20)
        ax.set_ylim(np.nanmax(ep.roi_y) + 20, np.nanmin(ep.roi_y) - 20)
    else:
        ax.invert_yaxis()

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"{label_name}: spatial firing sequence ({latency_type})")

    plt.colorbar(sc, ax=ax, label=f"{latency_type} latency (s)")
    ax.legend()
    plt.tight_layout()
    plt.show()

    return {
        "label": label_name,
        "latency_type": latency_type,
        "idx_ordered": idx_ordered,
        "latency_ordered": latency_ordered,
    }

# cluster based on time and position 
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd


def cluster_episode_by_latency_space(
    ep,
    n_clusters: int = 3,
    latency_type: str = "onset",   # "onset" or "peak"
    trace_type: str = "delta_ff",
    threshold_z: float = 2.0,
    include_space: bool = False,
    space_weight: float = 1.0,
    random_state: int = 0,
    preprocess: str | None = None,
    smooth_sigma: float = 1.0,
    remove_population_mean: bool = False,
):
    """
    Cluster cells based on activation latency, optionally including spatial position.

    This is different from correlation-based clustering:
    - correlation clustering: full trace pattern
    - this function: latency / firing order, optionally spatial organization
    """

    latency = compute_latency_from_episode(
        ep,
        trace_type=trace_type,
        latency_type=latency_type,
        threshold_z=threshold_z,
    )

    valid = np.isfinite(latency)

    features = [latency[valid].reshape(-1, 1)]
    feature_names = [f"{latency_type}_latency_s"]

    if include_space:
        xy = np.column_stack([ep.roi_x[valid], ep.roi_y[valid]])
        xy = xy * float(space_weight)
        features.append(xy)
        feature_names.extend(["x", "y"])

    X = np.column_stack(features)

    X_scaled = StandardScaler().fit_transform(X)

    km = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init="auto",
    )

    cluster_valid = km.fit_predict(X_scaled)

    cluster_id = np.full(ep.delta_ff.shape[0], -1, dtype=int)
    cluster_id[np.where(valid)[0]] = cluster_valid

    cell_table = pd.DataFrame({
        "cell_index": np.arange(ep.delta_ff.shape[0]),
        "valid_latency": valid,
        "cluster": cluster_id,
        f"{latency_type}_latency_s": latency,
        "x": ep.roi_x,
        "y": ep.roi_y,
    })

    return {
        "cluster_id": cluster_id,
        "cell_table": cell_table,
        "latency": latency,
        "valid": valid,
        "X": X,
        "X_scaled": X_scaled,
        "feature_names": feature_names,
        "include_space": include_space,
        "space_weight": space_weight,
        "latency_type": latency_type,
    }

def plot_latency_space_clusters(
    ep,
    result,
    episode_index: int | None = None,
    trace_type: str = "delta_ff",
    preprocess: str | None = None,
    smooth_sigma: float = 1.0,
):
    import numpy as np
    import matplotlib.pyplot as plt

    cluster_id = result["cluster_id"]
    valid = result["valid"]
    latency = result["latency"]

    idx = np.where(valid)[0]
    clusters = sorted(np.unique(cluster_id[idx]))

    cmap = plt.get_cmap("Set2")

    fig1, ax = plt.subplots(figsize=(6, 7))

    for i, c in enumerate(clusters):
        mask = idx[cluster_id[idx] == c]

        ax.scatter(
            ep.roi_x[mask],
            ep.roi_y[mask],
            s=50,
            color=cmap(i),
            label=f"cluster {c}",
            alpha=0.9,
        )

    ax.invert_yaxis()
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    title = "Latency-space clusters"
    if episode_index is not None:
        title += f" | episode {episode_index}"

    ax.set_title(title)
    ax.legend(title="cluster", fontsize=9)

    plt.tight_layout()
    plt.show()

    fig2, ax = plt.subplots(figsize=(6, 4))

    for i, c in enumerate(clusters):
        vals = latency[(cluster_id == c) & valid]
        ax.hist(
            vals,
            bins=20,
            alpha=0.5,
            label=f"cluster {c}",
            color=cmap(i),
        )

    ax.set_xlabel("latency (s)")
    ax.set_ylabel("cell count")
    ax.set_title("Latency distribution by cluster")
    ax.legend()
    plt.tight_layout()
    plt.show()

    fig3, ax = plt.subplots(figsize=(8, 4))
    
    X_plot = prepare_trace_matrix(
        ep,
        trace_type=trace_type,
        preprocess=preprocess,
        smooth_sigma=smooth_sigma,
    )
    
    time_s = np.arange(X_plot.shape[1]) / ep.fs
    
    for i, c in enumerate(clusters):
        sub_idx = np.where((cluster_id == c) & valid)[0]
    
        if len(sub_idx) == 0:
            continue

        
        mean_trace = np.nanmean(X_plot[sub_idx], axis=0)
    
        ax.plot(
            time_s,
            mean_trace,
            color=cmap(i),
            lw=2,
            label=f"cluster {c}, n={len(sub_idx)}",
        )
    
    ax.axhline(0, ls="--", lw=0.8)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("mean ΔF/F")
    ax.set_title("Mean activity per cluster")
    ax.legend()
    
    plt.tight_layout()
    plt.show()

    return fig1, fig2,fig3

def plot_latency_cluster_matrix(ep, result, episode_index: int | None = None):
    """
    Plot cell-cell latency difference matrix sorted by latency-based cluster.

    This visualizes whether latency-based clusters are internally similar
    and separated from other clusters.
    """

    import numpy as np
    import matplotlib.pyplot as plt

    cluster_id = result["cluster_id"]
    latency = result["latency"]
    valid = result["valid"]

    idx = np.where(valid)[0]

    # sort by cluster, then latency
    order = sorted(
        idx,
        key=lambda i: (cluster_id[i], latency[i])
    )
    order = np.asarray(order, dtype=int)

    lat_sorted = latency[order]
    cluster_sorted = cluster_id[order]

    # pairwise latency difference
    mat = np.abs(lat_sorted[:, None] - lat_sorted[None, :])

    fig, ax = plt.subplots(figsize=(6, 5))

    im = ax.imshow(
        mat,
        aspect="auto",
        cmap="RdBu",
        interpolation="nearest",
    )

    # cluster boundaries
    boundaries = []
    for c in sorted(np.unique(cluster_sorted)):
        where = np.where(cluster_sorted == c)[0]
        boundaries.append((where[0], where[-1] + 1))

    for start, end in boundaries[:-1]:
        ax.axhline(end - 0.5, color="w", lw=1.2)
        ax.axvline(end - 0.5, color="w", lw=1.2)

    yticks = [(s + e) / 2 for s, e in boundaries]
    ylabels = [f"cluster {c}" for c in sorted(np.unique(cluster_sorted))]

    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels)
    ax.set_xticks(yticks)
    ax.set_xticklabels(ylabels, rotation=45, ha="right")

    title = "Cell-cell latency difference matrix"
    if episode_index is not None:
        title += f" | episode {episode_index}"

    ax.set_title(title)
    plt.colorbar(im, ax=ax, label="absolute latency difference (s)")
    plt.tight_layout()
    plt.show()

    return fig


def plot_activity_correlation_sorted_by_latency_cluster(
    ep,
    result,
    trace_type: str = "denoised",
    preprocess: str | None = "zscore",
    smooth_sigma: float = 1.0,
    remove_population_mean: bool = False,
    episode_index: int | None = None,
):
    """
    Plot activity correlation matrix sorted by latency-based cluster.
    This tests whether latency clusters also correspond to similar activity traces.
    """

    import numpy as np
    import matplotlib.pyplot as plt

    X = prepare_trace_matrix(
        ep,
        trace_type=trace_type,
        preprocess=preprocess,
        smooth_sigma=smooth_sigma,
        remove_population_mean=remove_population_mean,
    )

    cluster_id = result["cluster_id"]
    latency = result["latency"]
    valid = result["valid"]

    idx = np.where(valid)[0]

    order = sorted(
        idx,
        key=lambda i: (cluster_id[i], latency[i])
    )
    order = np.asarray(order, dtype=int)

    X_sorted = X[order, :].astype(float)

    corr = np.corrcoef(X_sorted)

    cluster_sorted = cluster_id[order]

    fig, ax = plt.subplots(figsize=(6, 5))

    im = ax.imshow(
        corr,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        interpolation="nearest",
    )

    boundaries = []
    for c in sorted(np.unique(cluster_sorted)):
        where = np.where(cluster_sorted == c)[0]
        boundaries.append((where[0], where[-1] + 1))

    for start, end in boundaries[:-1]:
        ax.axhline(end - 0.5, color="k", lw=1.0)
        ax.axvline(end - 0.5, color="k", lw=1.0)

    yticks = [(s + e) / 2 for s, e in boundaries]
    ylabels = [f"cluster {c}" for c in sorted(np.unique(cluster_sorted))]

    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels)
    ax.set_xticks(yticks)
    ax.set_xticklabels(ylabels, rotation=45, ha="right")

    title = "Activity correlation sorted by latency cluster"
    if episode_index is not None:
        title += f" | episode {episode_index}"

    ax.set_title(title)
    plt.colorbar(im, ax=ax, label="correlation")
    plt.tight_layout()
    plt.show()

    return fig

def plot_cell_spatiotemporal_similarity_matrix(
    ep,
    result,
    alpha: float = 0.001,
    episode_index: int | None = None,
):
    """
    Cell-level block matrix using latency + spatial position.

    Rows/columns are individual cells sorted by cluster, then latency.
    Red = cells are similar in timing + spatial position.
    Blue = cells are different in timing + spatial position.
    """

    import numpy as np
    import matplotlib.pyplot as plt

    cluster_id = result["cluster_id"]
    latency = result["latency"]
    valid = result["valid"]

    idx = np.where(valid)[0]

    # cell-level sorting: cluster first, then latency
    order = sorted(idx, key=lambda i: (cluster_id[i], latency[i]))
    order = np.asarray(order, dtype=int)

    t = latency[order]
    x = ep.roi_x[order]
    y = ep.roi_y[order]
    cluster_sorted = cluster_id[order]

    # pairwise latency + spatial distance
    dt = t[:, None] - t[None, :]
    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]

    D = np.sqrt(dt**2 + alpha * (dx**2 + dy**2))

    # convert distance to similarity, so it looks like correlation matrix
    D_norm = D / np.nanmax(D)
    S = 1 - 2 * D_norm   # 1 = most similar, -1 = most different

    fig, ax = plt.subplots(figsize=(4, 3))

    im = ax.imshow(
        S,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        interpolation="nearest",
    )

    # cluster boundaries
    boundaries = []
    cluster_values = sorted(np.unique(cluster_sorted))

    for c in cluster_values:
        where = np.where(cluster_sorted == c)[0]
        boundaries.append((where[0], where[-1] + 1))

    for _, end in boundaries[:-1]:
        ax.axhline(end - 0.5, color="k", lw=1)
        ax.axvline(end - 0.5, color="k", lw=1)

    ticks = [(s + e) / 2 for s, e in boundaries]
    labels = [f"cluster {c}" for c in cluster_values]

    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)

    title = "Cell-level spatiotemporal similarity matrix"
    if episode_index is not None:
        title += f" | episode {episode_index}"

    ax.set_title(title)
    ax.set_xlabel("cells sorted by cluster")
    ax.set_ylabel("cells sorted by cluster")

    plt.colorbar(im, ax=ax, label="similarity")
    plt.tight_layout()
    plt.show()

    return fig


# ---------------------- subpeak ----------------------------------


def move_roi_label(obj, roi_id, old_label=None, new_label="lrg"):
    new_label = normalize_label_name(new_label)

    if old_label is not None:
        old_label = normalize_label_name(old_label)
        obj.roi_labels[roi_id].discard(old_label)

    obj.roi_labels[roi_id].add(new_label)

    # 同步 named_masks
    all_labels = sorted({lab for labs in obj.roi_labels for lab in labs})
    obj.named_masks = {
        lab: np.array(
            [i for i, labs in enumerate(obj.roi_labels) if lab in labs],
            dtype=int
        )
        for lab in all_labels
    }


# check ID
def plot_roi_id_inspector(rec, recording_index=None, pick_radius=6):
    import numpy as np
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 7))

    sc = ax.scatter(
        rec.roi_x,
        rec.roi_y,
        s=35,
        picker=pick_radius,
        alpha=0.8,
    )

    ax.invert_yaxis()
    ax.set_title(
        f"Recording {recording_index}: click ROI"
        if recording_index is not None else
        "Click ROI"
    )

    info = ax.text(
        0.02, 0.98,
        "Click a point",
        transform=ax.transAxes,
        va="top",
        ha="left",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
    )

    highlight = ax.scatter(
        [], [], s=160,
        facecolors="none",
        edgecolors="red",
        linewidths=2,
    )

    def on_pick(event):
        if event.artist != sc:
            return

        candidates = event.ind
        if len(candidates) == 0:
            return

        # 多个点被点中时，取离鼠标最近的 ROI
        mx, my = event.mouseevent.xdata, event.mouseevent.ydata
        d = (rec.roi_x[candidates] - mx) ** 2 + (rec.roi_y[candidates] - my) ** 2
        roi_id = int(candidates[np.argmin(d)])

        labels = []
        if getattr(rec, "roi_labels", None) is not None:
            labels = sorted(list(rec.roi_labels[roi_id]))

        label_id = labels if labels else ["unlabeled"]

        cluster_id = None
        if hasattr(rec, "cluster_id"):
            cluster_id = rec.cluster_id[roi_id]
        elif hasattr(rec, "cluster_ids"):
            cluster_id = rec.cluster_ids[roi_id]
        elif getattr(rec, "notes", None) is not None and "cluster_id" in rec.notes:
            cluster_id = rec.notes["cluster_id"][roi_id]

        msg = f"ROI ID: {roi_id}\nLabel ID: {label_id}"
        if cluster_id is not None:
            msg += f"\nCluster ID: {cluster_id}"

        print(msg)
        info.set_text(msg)

        highlight.set_offsets([[rec.roi_x[roi_id], rec.roi_y[roi_id]]])
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("pick_event", on_pick)
    plt.tight_layout()
    plt.show(block=True)


# plot target ROI
def collect_selected_traces(
    rec,
    arr,
    roi_ids=None,
    label_names=None,
    merge=False,
):
    """
    Select traces from ROI IDs or label names.

    Rules
    -----
    roi_ids provided:
        plot each ROI separately

    label_names provided, merge=False:
        plot every ROI inside each label separately

    label_names provided, merge=True:
        plot one mean trace per label

    neither provided:
        plot all ROIs separately
    """
    import numpy as np

    n_rois = arr.shape[0]

    traces = []
    trace_ids = []
    trace_labels = []
    roi_indices = []

    if roi_ids is not None:
        roi_ids = np.atleast_1d(roi_ids).astype(int)

        bad = roi_ids[(roi_ids < 0) | (roi_ids >= n_rois)]
        if len(bad) > 0:
            raise ValueError(
                f"Invalid ROI IDs: {bad.tolist()}. "
                f"Valid range: 0 to {n_rois - 1}"
            )

        for rid in roi_ids:
            traces.append(arr[rid])
            trace_ids.append(f"roi_{rid}")
            trace_labels.append("selected_roi")
            roi_indices.append([int(rid)])

    elif label_names is not None:
        label_names = np.atleast_1d(label_names).astype(str)

        if getattr(rec, "named_masks", None) is None:
            raise ValueError("rec.named_masks is missing.")

        for label in label_names:
            if label not in rec.named_masks:
                raise ValueError(
                    f"Label '{label}' not found. "
                    f"Available labels: {list(rec.named_masks.keys())}"
                )

            idx = np.asarray(rec.named_masks[label], dtype=int)

            if len(idx) == 0:
                continue

            if merge:
                traces.append(np.nanmean(arr[idx], axis=0))
                trace_ids.append(str(label))
                trace_labels.append(str(label))
                roi_indices.append(idx.tolist())
            else:
                for rid in idx:
                    traces.append(arr[rid])
                    trace_ids.append(f"{label}__roi_{rid}")
                    trace_labels.append(str(label))
                    roi_indices.append([int(rid)])

    else:
        for rid in range(n_rois):
            traces.append(arr[rid])
            trace_ids.append(f"roi_{rid}")
            trace_labels.append("all_roi")
            roi_indices.append([int(rid)])

    if len(traces) == 0:
        raise ValueError("No traces selected.")

    return {
        "traces": np.asarray(traces),
        "trace_ids": trace_ids,
        "trace_labels": trace_labels,
        "roi_indices": roi_indices,
    }


def plot_rois_by_selection(
    rec,
    roi_ids=None,
    label_names=None,
    merge=False,
    recording_index=None,
    show_trace=True,
    trace_type="denoised",
    preprocess=None,
    smooth_sigma=1.0,
    remove_population_mean=False,
    show_map=True,
):
    """
    Plot selected ROIs or labels.

    Examples
    --------
    plot_rois_by_selection(rec, roi_ids=[1, 5, 8])

    plot_rois_by_selection(rec, label_names=["pmn"], merge=False)
        -> plot every ROI inside pmn separately

    plot_rois_by_selection(rec, label_names=["pmn", "mn"], merge=True)
        -> plot mean trace for pmn and mn
    """
    import numpy as np
    import matplotlib.pyplot as plt

    arr = prepare_trace_matrix(
        rec,
        trace_type=trace_type,
        preprocess=preprocess,
        smooth_sigma=smooth_sigma,
        remove_population_mean=remove_population_mean,
    )

    selected = collect_selected_traces(
        rec=rec,
        arr=arr,
        roi_ids=roi_ids,
        label_names=label_names,
        merge=merge,
    )

    traces = selected["traces"]
    trace_ids = selected["trace_ids"]
    trace_labels = selected["trace_labels"]
    roi_indices = selected["roi_indices"]

    if getattr(rec, "time_s", None) is not None:
        x = rec.time_s
        xlabel = "time (s)"
    else:
        x = np.arange(arr.shape[1])
        xlabel = "frame"

    if show_map and show_trace:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        ax_map, ax_trace = axes
    elif show_map:
        fig, ax_map = plt.subplots(figsize=(7, 6))
        ax_trace = None
    else:
        fig, ax_trace = plt.subplots(figsize=(10, 5))
        ax_map = None

    # -------------------------
    # Spatial map
    # -------------------------
    if show_map:
        ax_map.scatter(
            rec.roi_x,
            rec.roi_y,
            s=25,
            c="lightgray",
            alpha=0.6,
        )

        # collect all individual ROI IDs for map display
        flat_roi_ids = sorted({
            rid
            for group in roi_indices
            for rid in group
        })

        ax_map.scatter(
            rec.roi_x[flat_roi_ids],
            rec.roi_y[flat_roi_ids],
            s=120,
            marker="x",
            linewidths=2,
        )

        for rid in flat_roi_ids:
            ax_map.text(
                rec.roi_x[rid],
                rec.roi_y[rid],
                str(rid),
                fontsize=9,
            )

        ax_map.invert_yaxis()
        ax_map.set_xlabel("x")
        ax_map.set_ylabel("y")

        title = "Selected ROIs"
        if recording_index is not None:
            title = f"Recording {recording_index}: {title}"

        if label_names is not None:
            title += f" | labels={label_names}"
        if roi_ids is not None:
            title += f" | roi_ids={roi_ids}"
        if merge:
            title += " | merged"

        ax_map.set_title(title)


    # -------------------------
    # Trace plot
    # -------------------------
    if show_trace:
    
        for i, trace in enumerate(traces):
    
            if merge:
                color = f"C{i % 10}"
            else:
                color = f"C{i % 20}"
    
            if merge:
                legend_name = (
                    f"{trace_ids[i]} | "
                    f"mean n={len(roi_indices[i])}"
                )
            else:
                legend_name = trace_ids[i]
    
            ax_trace.plot(
                x,
                trace,
                lw=1,
                color=color,
                alpha=0.8,
                label=legend_name,
            )
    
        ax_trace.set_title(f"{trace_type} traces")
        ax_trace.set_xlabel(xlabel)
        ax_trace.set_ylabel(trace_type)
    
        if len(traces) <= 20:
            ax_trace.legend(fontsize=8)

    plt.tight_layout()
    plt.show(block=True)

    return selected, fig


def plot_rois_by_id(
    rec,
    roi_ids,
    recording_index=None,
    show_trace=True,
    trace_type="delta_ff",
):
    """
    Backward-compatible helper.
    """
    return plot_rois_by_selection(
        rec=rec,
        roi_ids=roi_ids,
        label_names=None,
        merge=False,
        recording_index=recording_index,
        show_trace=show_trace,
        trace_type=trace_type,
        show_map=True,
    )
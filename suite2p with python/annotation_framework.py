from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

# ============================================================
# Data structure
# ============================================================

@dataclass
class AnnotationInput:
    """Data prepared for event annotation."""

    source_type: str
    recording_id: str | None
    episode_id: str | None

    time_s: np.ndarray
    traces: np.ndarray

    trace_ids: list[str]
    trace_display_names: list[str]

    grouping: str
    trace_source: str
    metadata: dict = field(default_factory=dict)


@dataclass
class ManualAnnotationStore:
    """Container for manual peak/valley annotations."""

    events: list[dict] = field(default_factory=list)

    def add_event(self, event: dict) -> None:
        self.events.append(event)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.events)

    def load_dataframe(self, df: pd.DataFrame) -> None:
        self.events = df.to_dict(orient="records")


# ============================================================
# Build annotation input
# ============================================================


def build_annotation_input(
    source,
    
    roi_ids=None,
    label_names=None,
    
    grouping="label",
    merge=False,
    
    trace_source="denoised",

    source_id: str | None = None,
    
    preprocess=None,
    smooth_sigma=None,
    remove_population_mean=False,
    prepare_trace_matrix_fn=None,
) -> AnnotationInput:
    """
    Convert Recording/Episode into annotation-ready traces.

    roi_ids=[...] 
    → 标这些 ROI，每个 ROI 一条 trace
    
    label_names=["lrg"], merge=False
    → 标 lrg 里的每个 ROI，每个 ROI 一条 trace
    
    label_names=["lrg"], merge=True
    → 标 lrg mean trace，一条 trace
    
    label_names=None, roi_ids=None, grouping="label", merge=True
    → 所有 label mean traces
    
    label_names=None, roi_ids=None, grouping="roi"
    → 所有 ROI traces

    trace_source:
        'denoised', 'delta_ff', 'detrended', or 'raw'
    """

    # get trace matrix using CAF.prepare_trace_matrix if provided
    if prepare_trace_matrix_fn is not None:
        arr = prepare_trace_matrix_fn(
            source,
            trace_type=trace_source,
            preprocess=preprocess,
            smooth_sigma=smooth_sigma,
            remove_population_mean=remove_population_mean,
        )
    else:
        if trace_source == "denoised":
            arr = source.denoised
        elif trace_source == "delta_ff":
            arr = source.delta_ff
        elif trace_source == "detrended":
            arr = source.detrended
        elif trace_source == "raw":
            arr = source.c_raw
        else:
            raise ValueError("trace_source must be denoised, delta_ff, detrended, or raw")

    if arr is None:
        raise ValueError(f"source.{trace_source} is None")

    if getattr(source, "time_s", None) is not None:
        time_s = np.asarray(source.time_s)
    else:
        time_s = np.arange(arr.shape[1]) / float(source.fs)

    traces = []
    trace_ids = []
    trace_display_names = []

    n_rois = arr.shape[0]
    
    # -----------------------------
    # Case 1: selected ROI IDs
    # -----------------------------
    if roi_ids is not None:
        roi_ids = np.atleast_1d(roi_ids).astype(int)

        bad = roi_ids[(roi_ids < 0) | (roi_ids >= n_rois)]
        if len(bad) > 0:
            raise ValueError(
                f"Invalid ROI IDs: {bad.tolist()}. "
                f"Valid range: 0 to {n_rois - 1}"
            )

        for rid in roi_ids:
            traces.append(arr[rid, :])
            trace_ids.append(f"roi_{rid:04d}")
            trace_display_names.append(f"ROI {rid}")

        grouping_used = "roi_selected"

    # -----------------------------
    # Case 2: selected labels
    # -----------------------------
    elif label_names is not None:
        if not hasattr(source, "named_masks") or source.named_masks is None:
            raise ValueError("source.named_masks is missing")

        label_names = np.atleast_1d(label_names).astype(str)

        for label in label_names:
            if label not in source.named_masks:
                raise ValueError(
                    f"Label '{label}' not found. "
                    f"Available labels: {list(source.named_masks.keys())}"
                )

            idx = np.asarray(source.named_masks[label], dtype=int)

            if len(idx) == 0:
                continue

            if merge:
                traces.append(np.nanmean(arr[idx, :], axis=0))
                trace_ids.append(str(label))
                trace_display_names.append(str(label))
            else:
                for rid in idx:
                    traces.append(arr[rid, :])
                    trace_ids.append(f"{label}__roi_{rid:04d}")
                    trace_display_names.append(f"{label} ROI {rid}")

        grouping_used = "label_mean" if merge else "label_roi"

    # -----------------------------
    # Case 3: no explicit selection
    # -----------------------------
    else:
        if grouping == "label":
            if not hasattr(source, "named_masks") or source.named_masks is None:
                raise ValueError("source.named_masks is missing")

            for label in sorted(source.named_masks.keys()):
                idx = np.asarray(source.named_masks[label], dtype=int)

                if len(idx) == 0:
                    continue

                traces.append(np.nanmean(arr[idx, :], axis=0))
                trace_ids.append(str(label))
                trace_display_names.append(str(label))

            grouping_used = "label_mean_all"

        elif grouping == "roi":
            for rid in range(n_rois):
                traces.append(arr[rid, :])
                trace_ids.append(f"roi_{rid:04d}")
                trace_display_names.append(f"ROI {rid}")

            grouping_used = "roi_all"

        else:
            raise ValueError("grouping must be 'label' or 'roi'")

    
    if len(traces) == 0:
        raise ValueError("No traces were created for annotation")

    traces = np.asarray(traces, dtype=float)

    return AnnotationInput(
        source_type=type(source).__name__,
    
        recording_id=getattr(
            source,
            "recording_index",
            source_id,
        ),
    
        episode_id=getattr(
            source,
            "episode_id",
            None,
        ),
    
        time_s=time_s,
        traces=traces,
        trace_ids=trace_ids,
        trace_display_names=trace_display_names,
        grouping=grouping_used,
        trace_source=trace_source,
    
        metadata={
            "motherfile": getattr(source, "motherfile", None),
    
            "fs": float(source.fs),
    
            "source_id": source_id,
    
            "recording_index": getattr(
                source,
                "recording_index",
                None,
            ),
    
            "episode_id": getattr(
                source,
                "episode_id",
                None,
            ),
    
            "roi_ids": (
                None
                if roi_ids is None
                else roi_ids.tolist()
            ),
    
            "label_names": (
                None
                if label_names is None
                else list(label_names)
            ),

            "roi_labels": {
                str(int(r)): sorted(list(source.roi_labels[int(r)]))
                for r in roi_ids
            } if roi_ids is not None and getattr(source, "roi_labels", None) is not None else None,
            
                
            "merge": bool(merge),
            "preprocess": preprocess,
            "smooth_sigma": smooth_sigma,
            "remove_population_mean": remove_population_mean,
        },
    )


# ============================================================
# Refinement
# ============================================================


def nearest_frame(time_s: np.ndarray, clicked_time: float) -> int:
    """Find closest frame to clicked time."""
    return int(np.argmin(np.abs(time_s - clicked_time)))


def refine_event_frame(
    trace: np.ndarray,
    frame_idx: int,
    search_radius: int = 5,
    mode: str = "peak",
) -> int:
    """
    Snap click to nearest local peak/valley,
    not simply the largest/smallest value.
    """

    start = max(0, frame_idx - search_radius)
    end = min(len(trace), frame_idx + search_radius + 1)

    local = trace[start:end]

    if len(local) == 0:
        return int(frame_idx)

    center_local_idx = frame_idx - start

    if mode == "peak":

        peaks, _ = find_peaks(local)

        if len(peaks) == 0:
            return int(frame_idx)

        nearest_peak = peaks[
            np.argmin(np.abs(peaks - center_local_idx))
        ]

        return int(start + nearest_peak)

    elif mode == "valley":

        valleys, _ = find_peaks(-local)

        if len(valleys) == 0:
            return int(frame_idx)

        nearest_valley = valleys[
            np.argmin(np.abs(valleys - center_local_idx))
        ]

        return int(start + nearest_valley)

    else:
        raise ValueError("mode must be peak or valley")

# ============================================================
# IO
# ============================================================


def save_annotation_package(
    output_dir: str | Path,
    store: ManualAnnotationStore,
    annotation_input: AnnotationInput,
) -> None:
    """Save manual annotations and metadata."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = store.to_dataframe()
    
    keep_cols = [
        "motherfile",
        "recording_id",
        "episode_id",
        "label_name",
        "roi_id",
        "trace_source",
        "event_type",
        "clicked_time",
        "refined_time",
        "frame_idx",
        "signal_value",
    ]
    
    for col in keep_cols:
        if col not in df.columns:
            df[col] = None
    
    df = df[keep_cols]
    
    df.to_csv(output_dir / "manual_annotations.csv", index=False)

    metadata = {
        "saved_at": datetime.now().isoformat(),
        "source_type": annotation_input.source_type,
        "recording_id": annotation_input.recording_id,
        "episode_id": annotation_input.episode_id,
        "grouping": annotation_input.grouping,
        "trace_source": annotation_input.trace_source,
        "trace_ids": annotation_input.trace_ids,
        "trace_display_names": annotation_input.trace_display_names,
        "metadata": annotation_input.metadata,
    }

    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)



def load_manual_annotations(path: str | Path) -> ManualAnnotationStore:
    """Load existing manual annotations if available."""

    path = Path(path)
    store = ManualAnnotationStore()

    if path.exists():
        df = pd.read_csv(path)
        store.load_dataframe(df)

    return store


# ============================================================
# Simple matplotlib GUI
# ============================================================


def annotate_events_simple(
    annotation_input: AnnotationInput,
    output_dir: str | Path,
    search_radius_frames: int = 2,
    load_existing: bool = True,
    overwrite_existing=False,
) -> ManualAnnotationStore:
    
    """
    Simple keyboard-driven annotation GUI.

    Controls
    --------
    p : peak mode
    v : valley mode
    left click : add event
    z : undo last event in current cluster + current mode
    c : confirm current cluster
    w : save all
    q : quit
    """

    output_dir = Path(output_dir)
    annotation_path = output_dir / "manual_annotations.csv"

    if overwrite_existing:
        print("Starting new annotation session (overwrite mode).")
        store = ManualAnnotationStore()
    
    elif load_existing:
        store = load_manual_annotations(annotation_path)
        print(
            f"Loaded existing events: "
            f"{len(store.events)}"
        )
    
    else:
        store = ManualAnnotationStore()

    n_traces = len(annotation_input.trace_display_names)
    
    if n_traces == 1:
        trace_idx = 0
        selected_name = annotation_input.trace_display_names[0]
        print(f"Auto-selected: {selected_name}")
    
    else:
        print("Available traces:")
        for i, name in enumerate(annotation_input.trace_display_names):
            trace_id = annotation_input.trace_ids[i]
            print(f"  [{i}] {name}  |  id={trace_id}")
    
        choice = input("Select trace index to annotate: ").strip()
    
        try:
            trace_idx = int(choice)
        except ValueError:
            raise ValueError("Please enter a numeric index, e.g. 0, 1, 2.")
    
        if trace_idx < 0 or trace_idx >= n_traces:
            raise ValueError(f"Invalid index {trace_idx}. Valid range: 0 to {n_traces - 1}")
    
    selected_name = annotation_input.trace_display_names[trace_idx]
    cluster_id = annotation_input.trace_ids[trace_idx]  # 可以留着不用
    
    selected_roi_id = int(annotation_input.metadata["roi_ids"][trace_idx])
    
    trace = annotation_input.traces[trace_idx]
    time_s = annotation_input.time_s

    current_mode = {"value": "peak"}
    confirmed = {"value": False}

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(time_s, trace, lw=1.2, color="black")
    ax.set_title(
        f"Annotating {selected_name}\n"
        "p=peak, v=valley, click=add, z=undo, c=confirm, s=save, q=quit"
    )
    ax.set_xlabel("time (s)")
    ax.set_ylabel(annotation_input.trace_source)

    peak_scatter = ax.scatter([], [], c="red", s=45, label="peak")
    valley_scatter = ax.scatter([], [], c="blue", s=45, label="valley")
    ax.legend(loc="best")

    mode_text = ax.text(
        0.01,
        0.95,
        "mode: peak",
        transform=ax.transAxes,
        fontsize=10,
        bbox=dict(facecolor="white", alpha=0.8),
    )

    def get_current_events():
        return [
            e for e in store.events
            if int(e.get("roi_id")) == selected_roi_id
        ]

    def redraw_points():
        events = get_current_events()

        peak_xy = []
        valley_xy = []

        for e in events:
            frame_idx = int(e["frame_idx"])
            xy = (time_s[frame_idx], trace[frame_idx])

            if e["event_type"] == "peak":
                peak_xy.append(xy)
            elif e["event_type"] == "valley":
                valley_xy.append(xy)

        peak_xy = np.asarray(peak_xy) if len(peak_xy) else np.empty((0, 2))
        valley_xy = np.asarray(valley_xy) if len(valley_xy) else np.empty((0, 2))

        peak_scatter.set_offsets(peak_xy)
        valley_scatter.set_offsets(valley_xy)
        fig.canvas.draw_idle()

    def add_event(clicked_time: float):
        raw_idx = nearest_frame(time_s, clicked_time)
        refined_idx = refine_event_frame(
            trace=trace,
            frame_idx=raw_idx,
            search_radius=search_radius_frames,
            mode=current_mode["value"],
        )

        roi_labels = annotation_input.metadata.get("roi_labels", {})
        labs = roi_labels.get(str(selected_roi_id), [])
        
        label_name = ",".join(labs) if len(labs) else f"ROI {selected_roi_id}"

        event = {
            "motherfile": annotation_input.metadata.get("motherfile", None),
        
            "recording_id": annotation_input.recording_id,
        
            "episode_id": annotation_input.episode_id,
        
            "label_name": label_name,
            
            "roi_id": selected_roi_id,
        
            "trace_source": annotation_input.trace_source,
        
            "event_type": current_mode["value"],
        
            "clicked_time": float(clicked_time),
        
            "refined_time": float(time_s[refined_idx]),
        
            "frame_idx": int(refined_idx),
        
            "signal_value": float(trace[refined_idx]),
        }

        store.add_event(event)
        print(
            f"Added {event['event_type']} | "
            f"clicked={event['clicked_time']:.3f}s, "
            f"refined={event['refined_time']:.3f}s, "
            f"value={event['signal_value']:.4f}"
        )
        redraw_points()

    def undo_last_current_mode():
        for i in range(len(store.events) - 1, -1, -1):
            e = store.events[i]
            if (
                int(e.get("roi_id")) == selected_roi_id
                and e.get("event_type") == current_mode["value"]
            ):
                removed = store.events.pop(i)
                print(
                    f"Undo {removed['event_type']} at "
                    f"{removed['refined_time']:.3f}s"
                )
                redraw_points()
                return

        print("Nothing to undo for current mode.")

    def on_click(event):
        if event.inaxes != ax:
            return
        if event.xdata is None:
            return
        add_event(event.xdata)

    def on_key(event):
        if event.key == "p":
            current_mode["value"] = "peak"
            mode_text.set_text("mode: peak")
            print("Mode = peak")
            fig.canvas.draw_idle()

        elif event.key == "v":
            current_mode["value"] = "valley"
            mode_text.set_text("mode: valley")
            print("Mode = valley")
            fig.canvas.draw_idle()

        elif event.key == "z":
            undo_last_current_mode()

        elif event.key == "c":
            confirmed["value"] = True
            print(f"Confirmed cluster/label: {selected_name}")

        elif event.key == "w":
            save_annotation_package(output_dir, store, annotation_input)
            print(f"Saved to {output_dir}")

        elif event.key == "q":
            save_annotation_package(output_dir, store, annotation_input)
            print(f"Saved to {output_dir}")
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)

    redraw_points()
    plt.show(block=True)

    return store


# ============================================================
# Add derived features later
# ============================================================


def add_basic_event_features(
    annotation_df: pd.DataFrame,
    annotation_input: AnnotationInput,
) -> pd.DataFrame:
    """
    Add simple features later using existing annotations.
    No re-annotation needed.
    """

    out = annotation_df.copy()

    values = []
    z_values = []

    for _, row in out.iterrows():
        cluster_id = str(row["cluster_id"])
        frame_idx = int(row["frame_idx"])

        trace_idx = annotation_input.trace_ids.index(cluster_id)
        trace = annotation_input.traces[trace_idx]

        value = float(trace[frame_idx])
        values.append(value)

        sd = np.nanstd(trace)
        if sd > 0:
            z_values.append(float((value - np.nanmean(trace)) / sd))
        else:
            z_values.append(np.nan)

    out["signal_value_recomputed"] = values
    out["signal_zscore"] = z_values

    return out


def plot_manual_annotations(
    annotation_input,
    store,
    trace_name=None,
    figsize=(12, 5),
):
    """
    Plot trace with annotated peaks/valleys.
    """

    import matplotlib.pyplot as plt

    # ----------------------------------
    # choose trace
    # ----------------------------------

    if trace_name is None:
        trace_idx = 0
    else:
        if trace_name not in annotation_input.trace_display_names:
            raise ValueError(f"Unknown trace: {trace_name}")

        trace_idx = annotation_input.trace_display_names.index(trace_name)

    trace = annotation_input.traces[trace_idx]
    time_s = annotation_input.time_s

    display_name = annotation_input.trace_display_names[trace_idx]
    roi_id = int(annotation_input.metadata["roi_ids"][trace_idx])

    # ----------------------------------
    # events
    # ----------------------------------

    events = [
        e for e in store.events
        if int(e.get("roi_id")) == roi_id
    ]

    # ----------------------------------
    # plot
    # ----------------------------------

    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(time_s, trace, c="black", lw=1)

    # peaks
    peak_events = [e for e in events if e["event_type"] == "peak"]

    if len(peak_events) > 0:

        peak_x = [e["refined_time"] for e in peak_events]
        peak_y = [e["signal_value"] for e in peak_events]

        ax.scatter(
            peak_x,
            peak_y,
            c="red",
            s=50,
            label="peak",
            zorder=10,
        )

    # valleys
    valley_events = [e for e in events if e["event_type"] == "valley"]

    if len(valley_events) > 0:

        valley_x = [e["refined_time"] for e in valley_events]
        valley_y = [e["signal_value"] for e in valley_events]

        ax.scatter(
            valley_x,
            valley_y,
            c="blue",
            s=50,
            label="valley",
            zorder=10,
        )

    ax.set_title(f"Annotated events: {display_name}")

    ax.set_xlabel("time (s)")
    ax.set_ylabel("signal")

    ax.legend()

    plt.tight_layout()

    return fig, ax


# ----------------------- Plotting and compare peak and valley -----------------------------
def plot_with_raster(
    annotation_input,
    store,
    trace_names=None,
    mode="both",
    peak_tick_lw=1.5,
    valley_dot_size=20,
    peak_color="red",
    valley_color="blue",
    tick_height=0.2,
    trace_lw=1.0,
    trace_marker_size=35,
    figsize=(14, 7),
    raster_spacing=0.55,
):
    import numpy as np
    import matplotlib.pyplot as plt
    import pandas as pd

    if mode not in {"both", "peak_only", "valley_only"}:
        raise ValueError("mode must be 'both', 'peak_only', or 'valley_only'")

    time_s = annotation_input.time_s
    traces = annotation_input.traces

    # 选择要画哪些 trace
    if trace_names is None:
        trace_indices = list(range(len(annotation_input.trace_display_names)))
    else:
        trace_indices = []
        for name in trace_names:
            if name not in annotation_input.trace_display_names:
                raise ValueError(
                    f"Unknown trace_name: {name}. "
                    f"Available: {annotation_input.trace_display_names}"
                )
            trace_indices.append(annotation_input.trace_display_names.index(name))

    # 建 figure：上面 trace，下面 raster
    fig, (ax_trace, ax_raster) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=figsize,
        gridspec_kw={"height_ratios": [4, 1.4]},
    )
    

    selected_traces = traces[trace_indices, :]
    step = np.nanpercentile(np.abs(selected_traces), 95) * 2 # ROI trace vertical spacing
    if not np.isfinite(step) or step == 0:
        step = 1.0

    # 每一行画一个 ROI
    for row, trace_idx in enumerate(trace_indices):
        trace = traces[trace_idx]
        display_name = annotation_input.trace_display_names[trace_idx]
        roi_id = int(annotation_input.metadata["roi_ids"][trace_idx])
        offset = row * step

        # 取这个 ROI 的 events
        events = []
        for e in store.events:
            rid = e.get("roi_id", None)
            if pd.isna(rid):
                continue
            if int(rid) == roi_id:
                events.append(e)

        # -------------------------
        # 上面：stacked trace
        # -------------------------
        ax_trace.plot(
            time_s,
            trace + offset,
            color="black",
            lw=trace_lw,
        )

        ax_trace.text(
            time_s[0],
            offset,
            display_name,
            ha="right",
            va="center",
            fontsize=9,
        )

        # 上面 peak/valley 点
        if mode in {"both", "peak_only"}:
            peak_events = [
                e for e in events
                if e.get("event_type") == "peak"
            ]

            peak_x = [float(e["refined_time"]) for e in peak_events]
            peak_y = [float(e["signal_value"]) + offset for e in peak_events]

            ax_trace.scatter(
                peak_x,
                peak_y,
                color=peak_color,
                s=trace_marker_size,
                zorder=10,
                label="peak" if row == 0 else None,
            )

        if mode in {"both", "valley_only"}:
            valley_events = [
                e for e in events
                if e.get("event_type") == "valley"
            ]

            valley_x = [float(e["refined_time"]) for e in valley_events]
            valley_y = [float(e["signal_value"]) + offset for e in valley_events]

            ax_trace.scatter(
                valley_x,
                valley_y,
                color=valley_color,
                s=trace_marker_size,
                zorder=10,
                label="valley" if row == 0 else None,
            )

        # -------------------------
        # 下面：raster
        # peak = 短竖线
        # valley = 点
        # -------------------------
        raster_spacing = 0.55

        raster_y = row * raster_spacing + 0.5

        if mode in {"both", "peak_only"}:
            peak_t = np.array([
                float(e["refined_time"])
                for e in events
                if e.get("event_type") == "peak"
            ])

            ax_raster.vlines(
                peak_t,
                raster_y - tick_height / 2,
                raster_y + tick_height / 2,
                color=peak_color,
                lw=peak_tick_lw,
            )

        if mode in {"both", "valley_only"}:
            valley_t = np.array([
                float(e["refined_time"])
                for e in events
                if e.get("event_type") == "valley"
            ])

            ax_raster.scatter(
                valley_t,
                np.full(len(valley_t), raster_y),
                color=valley_color,
                s=valley_dot_size,
                zorder=10,
            )

    # y 轴设置
    ytick_pos = (
        np.arange(len(trace_indices)) * raster_spacing
        + 0.5
    )
    ytick_labels = [
        annotation_input.trace_display_names[i]
        for i in trace_indices
    ]

    ax_raster.set_yticks(ytick_pos)
    ax_raster.set_yticklabels(ytick_labels)
    ax_raster.set_ylim(
        0,
        len(trace_indices) * raster_spacing + 0.5
    )

    ax_trace.set_ylabel(annotation_input.trace_source)
    ax_trace.set_title("Stacked traces with manual annotations")
    ax_trace.legend(loc="upper right")

    ax_raster.set_xlabel("time (s)")
    ax_raster.set_ylabel("events")
    ax_raster.set_title("Event raster: peak ticks + valley dots")

    ax_trace.grid(axis="x", alpha=0.2)
    ax_raster.grid(axis="x", alpha=0.2)

    plt.tight_layout()
    plt.show(block=False)

    return fig, (ax_trace, ax_raster)
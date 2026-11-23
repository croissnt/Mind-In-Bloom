"""
Obtain analytic indices that are printed and plotted live (focus, stress, engagement, relaxation, error/surprise).
"""

from __future__ import annotations

import argparse
import collections
import math
import sys
import time
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import importlib.machinery
import importlib.util

import matplotlib.pyplot as plt
import numpy as np
from pylsl import StreamInfo, StreamInlet, resolve_streams


def _load_processor_class():
    module_path = Path(__file__).with_name("metric-measure.py")
    if not module_path.exists():
        raise ImportError(f"Cannot locate {module_path}")
    loader = importlib.machinery.SourceFileLoader(
        "metric_measure", str(module_path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    if spec is None:
        raise ImportError("Failed to build import spec for metric-measure.py")
    module = importlib.util.module_from_spec(spec)
    # FIX: Register module in sys.modules before executing to avoid Python 3.13 dataclass issue
    sys.modules[spec.name] = module
    loader.exec_module(module)
    if not hasattr(module, "EEGRealTimeProcessor"):
        raise ImportError(
            "metric-measure.py does not define EEGRealTimeProcessor")
    return module.EEGRealTimeProcessor


EEGRealTimeProcessor = _load_processor_class()


def _select_stream(
    streams: List[StreamInfo], stream_name: Optional[str], stream_type: Optional[str]
) -> StreamInfo:
    if not streams:
        raise RuntimeError(
            "No LSL streams detected. Ensure the headset is streaming.")
    if stream_name:
        for info in streams:
            if info.name() == stream_name:
                return info
        raise RuntimeError(
            f"Could not find stream named '{stream_name}'. "
            f"Available streams: {[info.name() for info in streams]}"
        )
    if stream_type:
        for info in streams:
            if info.type() == stream_type:
                return info
    return streams[0]


def _collect_baseline(
    inlet: StreamInlet,
    processor: EEGRealTimeProcessor,
    duration: float,
    chunk_size: int,
) -> None:
    if duration <= 0:
        return
    print(f"Collecting baseline for {duration:.1f} s...")
    processor.start_baseline()
    deadline = time.time() + duration
    while time.time() < deadline:
        chunk, _ = inlet.pull_chunk(timeout=1.0, max_samples=chunk_size)
        if not chunk:
            continue
        samples = np.asarray(chunk, dtype=np.float64)
        processor.feed_samples(samples)
    processor.stop_baseline()
    print("Baseline collection complete.")


def _trim_history(
    timestamps: Deque[float], values: Tuple[Deque[float], ...], window: float
) -> None:
    while timestamps and timestamps[-1] - timestamps[0] > window:
        timestamps.popleft()
        for deque_ in values:
            deque_.popleft()


def _update_plot(
    axes,
    lines,
    timestamps: Deque[float],
    series_values: Tuple[Deque[float], ...],
    window: float,
) -> None:
    if not timestamps:
        return

    x = np.fromiter(timestamps, dtype=float)
    series_arrays = [np.fromiter(values, dtype=float)
                     for values in series_values]

    for ax, line, data in zip(axes, lines, series_arrays):
        line.set_data(x, data)
        if ax is axes[-1]:
            ax.set_ylim(0.0, 1.05)
        else:
            data_min = float(np.min(data))
            data_max = float(np.max(data))
            if math.isclose(data_min, data_max, rel_tol=1e-6, abs_tol=1e-6):
                data_min -= 0.5
                data_max += 0.5
            pad = max((data_max - data_min) * 0.15, 0.2)
            ax.set_ylim(data_min - pad, data_max + pad)

    x_end = x[-1]
    x_start = max(0.0, x_end - window)
    axes[-1].set_xlim(x_start, x_end)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot EEG focus/stress/engagement/relaxation/error-surprise metrics from an LSL EPOC X stream."
    )
    parser.add_argument("--stream-name", type=str, default=None)
    parser.add_argument("--stream-type", type=str, default="EEG")
    parser.add_argument("--wait-time", type=float, default=5.0)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--baseline-seconds", type=float, default=30.0)
    parser.add_argument("--window-seconds", type=float, default=60.0)
    parser.add_argument("--print-interval", type=float, default=1.0)
    parser.add_argument(
        "--index-smoothing",
        type=float,
        default=0.1,
        help="EMA smoothing factor for the indices (matches EEGRealTimeProcessor).",
    )
    parser.add_argument(
        "--amp-threshold",
        type=float,
        default=400.0,
        help="Amplitude threshold in microvolts for artifact detection (default: 400).",
    )
    parser.add_argument(
        "--grad-threshold",
        type=float,
        default=200.0,
        help="Gradient threshold in microvolts/sample for artifact detection (default: 200).",
    )
    parser.add_argument(
        "--disable-artifact-rejection",
        action="store_true",
        help="Disable artifact rejection entirely.",
    )
    args = parser.parse_args()

    processor = EEGRealTimeProcessor(
        index_smoothing=args.index_smoothing,
        amp_threshold=args.amp_threshold,
        grad_threshold=args.grad_threshold,
        disable_artifact_rejection=args.disable_artifact_rejection
    )

    print("Resolving LSL streams...")
    streams = resolve_streams(args.wait_time)
    info = _select_stream(streams, args.stream_name, args.stream_type)
    max_buflen = int(args.window_seconds * 2)
    inlet = StreamInlet(info, recover=True, max_buflen=max_buflen)
    print(
        f"Connected to '{info.name()}' ({info.type()}), {info.channel_count()} channels @ {info.nominal_srate()} Hz"
    )

    if args.baseline_seconds > 0:
        _collect_baseline(inlet, processor,
                          args.baseline_seconds, args.chunk_size)

    fig, axes = plt.subplots(
        6, 1, sharex=True, figsize=(10, 9), constrained_layout=True
    )
    titles = [
        "Focus index",
        "Stress index",
        "Engagement index",
        "Relaxation index",
        "Error/Surprise index",
        "Data quality",
    ]
    colors = ["tab:blue", "tab:red", "tab:orange",
              "tab:purple", "tab:pink", "tab:green"]
    lines = []
    for ax, label, color in zip(axes, titles, colors):
        line, = ax.plot([], [], color=color, lw=1.5)
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
        lines.append(line)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Real-time EEG metrics", fontsize=12)

    timestamps: Deque[float] = collections.deque()
    focus_values: Deque[float] = collections.deque()
    stress_values: Deque[float] = collections.deque()
    engagement_values: Deque[float] = collections.deque()
    relaxation_values: Deque[float] = collections.deque()
    error_surprise_values: Deque[float] = collections.deque()
    quality_values: Deque[float] = collections.deque()

    start_time = time.time()
    next_print = start_time

    print("Streaming... Press Ctrl+C to stop.")
    try:
        while True:
            chunk, _ = inlet.pull_chunk(
                timeout=1.0, max_samples=args.chunk_size)
            if not chunk:
                continue
            samples = np.asarray(chunk, dtype=np.float64)
            metrics = processor.feed_samples(samples)
            now = time.time()
            timestamps.append(now - start_time)
            focus_values.append(metrics["focus_index"])
            stress_values.append(metrics["stress_index"])
            engagement_values.append(metrics["engagement_index"])
            relaxation_values.append(metrics["relaxation_index"])
            error_surprise_values.append(metrics["error_surprise_index"])
            quality_values.append(metrics["data_quality"])

            _trim_history(
                timestamps,
                (
                    focus_values,
                    stress_values,
                    engagement_values,
                    relaxation_values,
                    error_surprise_values,
                    quality_values,
                ),
                args.window_seconds,
            )

            if now >= next_print:
                print(
                    f"[{timestamps[-1]:6.1f}s] "
                    f"Focus={metrics['focus_index']:+.3f}  "
                    f"Stress={metrics['stress_index']:+.3f}  "
                    f"Engagement={metrics['engagement_index']:+.3f}  "
                    f"Relaxation={metrics['relaxation_index']:+.3f}  "
                    f"Error/Surprise={metrics['error_surprise_index']:+.3f}  "
                    f"Quality={metrics['data_quality']:.2f}"
                )
                next_print = now + args.print_interval

            _update_plot(
                axes,
                lines,
                timestamps,
                (
                    focus_values,
                    stress_values,
                    engagement_values,
                    relaxation_values,
                    error_surprise_values,
                    quality_values,
                ),
                args.window_seconds,
            )
            plt.pause(0.001)
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        inlet.close_stream()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover
        print(f"metrics-plot failed: {exc}", file=sys.stderr)
        sys.exit(1)

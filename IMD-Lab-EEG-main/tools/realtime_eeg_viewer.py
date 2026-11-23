
"""
Real-time 14-channel plot
"""

import argparse
from collections import deque
import threading
from typing import List, Optional

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from pylsl import StreamInfo, StreamInlet, resolve_streams

DEFAULT_CHANNEL_NAMES = [
    "AF3", 
    "F7",
    "F3",
    "FC5",
    "T7",
    "P7",
    "O1",
    "O2",
    "P8",
    "T8",
    "FC6",
    "F4",
    "F8",
    "AF4",
]

DEFAULT_SAMPLING_RATE = 256.0
DEFAULT_WINDOW_SECONDS = 8.0
DEFAULT_REFRESH_MS = 50


def _pick_stream(
    streams: List[StreamInfo],
    stream_name: Optional[str],
    stream_type: Optional[str],
) -> StreamInfo:
    """Select the best matching stream by name, then type, then the first available."""
    if not streams:
        raise RuntimeError(
            "No active LSL streams were found. Make sure the headset is streaming."
        )

    chosen = None
    if stream_name:
        for info in streams:
            if info.name() == stream_name:
                chosen = info
                break
        if not chosen:
            raise RuntimeError(
                f"Could not find a stream with name '{stream_name}'. "
                f"Available: {[info.name() for info in streams]}"
            )

    if not chosen and stream_type:
        for info in streams:
            if info.type() == stream_type:
                chosen = info
                break

    if not chosen:
        chosen = streams[0]

    return chosen


def _extract_channel_labels(info: StreamInfo) -> List[str]:
    """Read explicit channel labels if the stream published them."""
    labels: List[str] = []
    desc = info.desc()
    channels = desc.child("channels")

    if not channels.empty():
        channel = channels.child("channel")
        while not channel.empty():
            label = channel.child_value("label")
            if label:
                labels.append(label.strip())
            channel = channel.next_sibling()

    if not labels:
        channel_count = info.channel_count()
        if channel_count == len(DEFAULT_CHANNEL_NAMES):
            labels = DEFAULT_CHANNEL_NAMES.copy()
        else:
            labels = [f"Ch{idx+1}" for idx in range(channel_count)]

    return labels


class RealTimeEEGPlotter:
    """Animate a scrolling 14-channel EEG plot using Matplotlib."""

    def __init__(
        self,
        inlet: StreamInlet,
        channel_names: List[str],
        sampling_rate: float,
        window_seconds: float,
        refresh_ms: int,
    ) -> None:
        self.inlet = inlet
        self.channel_names = channel_names
        self.sampling_rate = sampling_rate
        self.window_seconds = max(window_seconds, 1.0)
        self.refresh_ms = refresh_ms
        self.n_channels = len(channel_names)
        self.buffer_capacity = max(int(self.window_seconds * self.sampling_rate), 32)
        self.buffer: deque[List[float]] = deque(maxlen=self.buffer_capacity)
        self._latest_sample: Optional[List[float]] = None

        self._stop_event = threading.Event()
        self._reader_thread: Optional[threading.Thread] = None

        self.fig, self.axes = plt.subplots(
            self.n_channels,
            1,
            sharex=True,
            figsize=(10, max(6, self.n_channels * 0.8)),
            constrained_layout=True,
        )
        if self.n_channels == 1:
            # Ensure axes is always iterable
            self.axes = [self.axes]  # type: ignore[list-item]
        self.lines = []
        for ax, label in zip(self.axes, self.channel_names):
            line, = ax.plot([], [], lw=0.8)
            ax.set_ylabel(label, rotation=0, labelpad=30, va="center")
            ax.grid(True, linewidth=0.3, alpha=0.4)
            self.lines.append(line)
        self.axes[-1].set_xlabel("Time (s)")
        self.fig.suptitle(
            f"Real-time EEG stream: {self.inlet.info().name()} ({self.n_channels} ch)",
            fontsize=12,
        )
        self._anim: Optional[animation.FuncAnimation] = None

    def start(self) -> None:
        self._stop_event.clear()
        self._reader_thread = threading.Thread(
            target=self._reader_loop, daemon=True, name="LSLReader"
        )
        self._reader_thread.start()

        try:
            self._anim = animation.FuncAnimation(
                self.fig,
                self._update_plot,
                interval=self.refresh_ms,
                blit=False,
            )
            plt.show()
        finally:
            self.stop()

    def stop(self) -> None:
        self._stop_event.set()
        if self._reader_thread and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=1.0)
        try:
            self.inlet.close_stream()
        except Exception:
            pass

    def _reader_loop(self) -> None:
        while not self._stop_event.is_set():
            sample, _timestamp = self.inlet.pull_sample(timeout=0.05)
            if sample is None:
                continue

            if any(np.isnan(el) for el in sample):
                if self._latest_sample is not None:
                    sample = self._latest_sample
                else:
                    continue

            if len(sample) > self.n_channels:
                sample = sample[: self.n_channels]
            elif len(sample) < self.n_channels:
                sample = sample + [sample[-1]] * (self.n_channels - len(sample))

            self.buffer.append(sample)
            self._latest_sample = sample

    def _update_plot(self, _frame: int):
        if not self.buffer:
            return self.lines

        data = np.array(self.buffer).T  # shape: (channels, samples)
        buffer_len = data.shape[1]
        time_axis = np.linspace(
            -buffer_len / self.sampling_rate, 0, buffer_len, endpoint=False
        )

        for idx, line in enumerate(self.lines):
            trace = data[idx]
            line.set_data(time_axis, trace)

            finite = trace[np.isfinite(trace)]
            if finite.size:
                min_val = finite.min()
                max_val = finite.max()
                if min_val == max_val:
                    min_val -= 1.0
                    max_val += 1.0
                pad = max((max_val - min_val) * 0.1, 1.0)
                self.axes[idx].set_ylim(min_val - pad, max_val + pad)

        self.axes[-1].set_xlim(time_axis[0], time_axis[-1] if buffer_len > 1 else 0.0)
        return self.lines


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream and display the live 14-channel EEG trace over LSL."
    )
    parser.add_argument(
        "--stream-name",
        type=str,
        default=None,
        help="Exact LSL stream name to use (defaults to first EEG stream).",
    )
    parser.add_argument(
        "--stream-type",
        type=str,
        default="EEG",
        help="Fallback LSL stream type if no name is provided.",
    )
    parser.add_argument(
        "--wait-time",
        type=float,
        default=3.0,
        help="Seconds to wait for LSL streams to appear.",
    )
    parser.add_argument(
        "--window",
        type=float,
        default=DEFAULT_WINDOW_SECONDS,
        help="Visible history window in seconds.",
    )
    parser.add_argument(
        "--refresh-ms",
        type=int,
        default=DEFAULT_REFRESH_MS,
        help="Matplotlib animation refresh interval in milliseconds.",
    )
    parser.add_argument(
        "--sampling-rate",
        type=float,
        default=None,
        help="Override sampling rate if the stream metadata is missing it.",
    )
    args = parser.parse_args()

    streams = resolve_streams(args.wait_time)
    target_info = _pick_stream(streams, args.stream_name, args.stream_type)
    inlet = StreamInlet(target_info, recover=True)

    nominal_srate = target_info.nominal_srate()
    sampling_rate = args.sampling_rate or nominal_srate or DEFAULT_SAMPLING_RATE

    channel_names = _extract_channel_labels(target_info)
    print(
        f"Connected to '{target_info.name()}' "
        f"({target_info.type()}) at {sampling_rate:.1f} Hz "
        f"with {len(channel_names)} channels."
    )

    viewer = RealTimeEEGPlotter(
        inlet=inlet,
        channel_names=channel_names,
        sampling_rate=sampling_rate,
        window_seconds=args.window,
        refresh_ms=args.refresh_ms,
    )

    try:
        viewer.start()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

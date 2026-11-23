"""
Compute focus, stress, engagement, relaxation, error/surprise, and quality metrics.

When run as a script, this file can also stream metrics from an LSL EEG stream and
send them via OSC.
"""
# python tools/metric-measure.py --ip 127.0.0.1 --port 6969 --osc-prefix /eeg --plot
from __future__ import annotations

import math
from collections import deque
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np
from scipy import signal

import json
from pathlib import Path
from utils import log_metrics_to_csv, save_session_summary_to_csv, save_baseline_stats_to_csv


CHANNEL_NAMES: List[str] = [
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

EPS = 1e-8

ENTROPY_WINDOW_SECONDS = 7.0
ENTROPY_STD_REF = 0.03


def _design_bandpass(low_hz: float, high_hz: float, fs: float, order: int) -> np.ndarray:
    """Return SOS coefficients for a Butterworth band-pass filter."""
    if not 0 < low_hz < high_hz < fs / 2:
        raise ValueError("Invalid band edges for Butterworth design.")
    return signal.butter(order, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")


def _init_filter_state(n_sections: int, n_channels: int) -> np.ndarray:
    """Allocate zero initial conditions for sosfilt per channel."""
    return np.zeros((n_channels, n_sections, 2), dtype=np.float64)


def _avg(values: np.ndarray, indices: Iterable[int]) -> float:
    """Average helper for predefined channel groups."""
    idx = list(indices)
    if not idx:
        return 0.0
    return float(np.mean(values[idx]))


@dataclass
class BaselineStats:
    """Container holding baseline mean/std for a derived feature."""

    mean: float
    std: float


@dataclass
class EEGRealTimeProcessor:
    """
    Online processor that tracks band powers and produces focus, stress, engagement,
    relaxation, and error/surprise indices.

    Parameters mirror the architecture described for band-OSC.py but add steps
    for baseline normalization, artifact rejection, and analytic indices.
    """

    fs: float = 128.0
    channel_names: List[str] = field(
        default_factory=lambda: CHANNEL_NAMES.copy())
    wide_band: Tuple[float, float] = (1.0, 40.0)
    theta_band: Tuple[float, float] = (4.0, 7.0)
    alpha_band: Tuple[float, float] = (8.0, 12.0)
    beta_band: Tuple[float, float] = (13.0, 30.0)
    filter_order: int = 4
    ema_tau: float = 1.0  # seconds
    index_smoothing: float = 0.1  # EMA for focus/stress
    amp_threshold: float = 100.0  # microvolts
    grad_threshold: float = 50.0  # microvolts/sample
    noisy_fraction_threshold: float = 0.3
    noisy_channel_ratio: float = 0.5
    disable_artifact_rejection: bool = False

    def __post_init__(self) -> None:
        self.n_channels = len(self.channel_names)
        if self.n_channels != len(CHANNEL_NAMES):
            warnings.warn(
                "Unexpected channel count; default mappings assume 14 channels.",
                stacklevel=2,
            )

        self._lambda = 1.0 / (self.fs * max(self.ema_tau, EPS))

        # Filter designs and corresponding per-channel states.
        self._sos_filters: Dict[str, np.ndarray] = {}
        self._filter_states: Dict[str, np.ndarray] = {}
        self._register_filter("clean", self.wide_band)
        self._register_filter("theta", self.theta_band)
        self._register_filter("alpha", self.alpha_band)
        self._register_filter("beta", self.beta_band)

        # Band power states (per channel).
        self._band_powers: Dict[str, np.ndarray] = {
            "theta": np.zeros(self.n_channels, dtype=np.float64),
            "alpha": np.zeros(self.n_channels, dtype=np.float64),
            "beta": np.zeros(self.n_channels, dtype=np.float64),
        }
        self._relative_powers: Dict[str, np.ndarray] = {}
        self._channel_power: np.ndarray = np.zeros(self.n_channels, dtype=np.float64)

        # Baseline statistics.
        self._baseline_collecting: bool = False
        self._baseline_buffer: Dict[str, List[float]] = {}
        self._baseline_stats: Dict[str, BaselineStats] = {}
        self._baseline_warned: bool = False
        self.feature_names: List[str] = [
            "P_rel_theta_F",
            "P_rel_alpha_F",
            "P_rel_beta_F",
            "P_rel_alpha_P",
            "P_rel_alpha_O",
            "P_rel_alpha_PO",
            "theta_alpha_ratio_FP",
            "beta_alpha_ratio_F",
            "FAA",
        ]

        # Channel groups (indices into channel_names).
        idx = {name: i for i, name in enumerate(self.channel_names)}

        def _indices(names: Iterable[str]) -> List[int]:
            return [idx[ch] for ch in names if ch in idx]

        self.groups: Dict[str, List[int]] = {
            "left_frontal": _indices(["AF3", "F3", "F7", "FC5"]),
            "right_frontal": _indices(["AF4", "F4", "F8", "FC6"]),
            "frontal": _indices(["AF3", "F3", "F7", "FC5", "AF4", "F4", "F8", "FC6"]),
            "parietal": _indices(["P7", "P8"]),
            "occipital": _indices(["O1", "O2"]),
        }

        # State for indices and quality.
        self.current_focus_index: float = 0.0
        self.current_stress_index: float = 0.0
        self.current_engagement_index: float = 0.0
        self.current_relaxation_index: float = 0.0
        self.current_error_surprise_index: float = 0.0
        self.data_quality: float = 1.0
        self._last_noisy_fraction: np.ndarray = np.zeros(
            self.n_channels, dtype=np.float64
        )

        self.reset()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Reset filter states, band powers, indices, and baseline buffers."""
        for name, sos in self._sos_filters.items():
            self._filter_states[name] = _init_filter_state(
                sos.shape[0], self.n_channels
            )
        for arr in self._band_powers.values():
            arr.fill(0.0)
        self._relative_powers.clear()
        self._channel_power = np.zeros(self.n_channels, dtype=np.float64)
        self.current_focus_index = 0.0
        self.current_stress_index = 0.0
        self.current_engagement_index = 0.0
        self.current_relaxation_index = 0.0
        self.current_error_surprise_index = 0.0
        self.data_quality = 1.0
        self._last_noisy_fraction = np.zeros(self.n_channels, dtype=np.float64)
        if self._baseline_collecting:
            self._baseline_buffer = {feat: [] for feat in self.feature_names}

    def start_baseline(self) -> None:
        """Begin collecting baseline feature statistics."""
        self._baseline_collecting = True
        self._baseline_buffer = {feat: [] for feat in self.feature_names}

    def stop_baseline(self) -> Mapping[str, BaselineStats]:
        """Finalize baseline stats and return mapping for inspection."""
        self._baseline_collecting = False
        stats: Dict[str, BaselineStats] = {}
        for feat, values in self._baseline_buffer.items():
            if not values:
                continue
            arr = np.asarray(values, dtype=np.float64)
            mean = float(np.mean(arr))
            std = float(np.std(arr, ddof=1)
                        ) if arr.size > 1 else float(np.std(arr))
            if std < 1e-6:
                std = 1e-6
            stats[feat] = BaselineStats(mean=mean, std=std)
        if not stats:
            warnings.warn(
                "Baseline collection produced no samples; indices will remain unnormalized.",
                stacklevel=2,
            )
        self._baseline_stats = stats
        return stats

    def feed_samples(self, samples: np.ndarray) -> Dict[str, float]:
        """
        Process a block of samples and return the latest indices.

        Parameters
        ----------
        samples:
            Array of shape (n_samples, n_channels). Values are assumed to be in
            microvolts, following the conventions from band-OSC.py.
        """

        # Example: converts ~8000 units to ~100 µV
        samples = (samples - 4201.0) * 0.024
        samples = np.asarray(samples, dtype=np.float64)
        if samples.ndim != 2 or samples.shape[1] != self.n_channels:
            raise ValueError(
                f"samples must be (n, {self.n_channels}) but received {samples.shape}"
            )
        if samples.size == 0:
            return self._build_output()

        self.data_quality = self._evaluate_artifacts(samples)
        if not self.disable_artifact_rejection and self._block_is_too_noisy(samples.shape[0]):
            return self._build_output()

        referenced = samples - np.mean(samples, axis=1, keepdims=True)
        clean = self._apply_filter_block(referenced, "clean")
        theta_block = self._apply_filter_block(clean, "theta")
        alpha_block = self._apply_filter_block(clean, "alpha")
        beta_block = self._apply_filter_block(clean, "beta")

        for i in range(samples.shape[0]):
            theta = theta_block[i]
            alpha = alpha_block[i]
            beta = beta_block[i]
            self._band_powers["theta"] = (1.0 - self._lambda) * self._band_powers[
                "theta"
            ] + self._lambda * theta**2
            self._band_powers["alpha"] = (1.0 - self._lambda) * self._band_powers[
                "alpha"
            ] + self._lambda * alpha**2
            self._band_powers["beta"] = (1.0 - self._lambda) * self._band_powers[
                "beta"
            ] + self._lambda * beta**2

        total_power = (
            self._band_powers["theta"]
            + self._band_powers["alpha"]
            + self._band_powers["beta"]
            + EPS
        )
        self._channel_power = total_power.copy()
        self._relative_powers = {
            "theta": self._band_powers["theta"] / total_power,
            "alpha": self._band_powers["alpha"] / total_power,
            "beta": self._band_powers["beta"] / total_power,
        }

        features = self._compute_features()
        self._update_baseline_buffer(features)

        focus_raw = (
            1.0 * self._feature_z("P_rel_theta_F", features["P_rel_theta_F"])
            - 0.5 * self._feature_z("P_rel_alpha_P", features["P_rel_alpha_P"])
            - 0.5 * self._feature_z("P_rel_alpha_O", features["P_rel_alpha_O"])
            + 0.5
            * self._feature_z(
                "theta_alpha_ratio_FP", features["theta_alpha_ratio_FP"]
            )
        )
        stress_raw = (
            1.0 * self._feature_z("P_rel_beta_F", features["P_rel_beta_F"])
            - 1.0 * self._feature_z("P_rel_alpha_F", features["P_rel_alpha_F"])
            + 0.5 * self._feature_z("beta_alpha_ratio_F",
                                    features["beta_alpha_ratio_F"])
            + 0.3 * self._feature_z("FAA", features["FAA"])
        )
        engagement_raw = (
            0.8
            * self._feature_z(
                "beta_alpha_ratio_F", features["beta_alpha_ratio_F"]
            )
            + 0.6 * self._feature_z("P_rel_beta_F", features["P_rel_beta_F"])
            - 0.4 * self._feature_z("P_rel_alpha_F", features["P_rel_alpha_F"])
            - 0.3 * self._feature_z("P_rel_theta_F", features["P_rel_theta_F"])
        )
        relaxation_raw = (
            0.9 * self._feature_z("P_rel_alpha_PO", features["P_rel_alpha_PO"])
            + 0.4 * self._feature_z("P_rel_alpha_P", features["P_rel_alpha_P"])
            + 0.4 * self._feature_z("P_rel_alpha_O", features["P_rel_alpha_O"])
            - 0.4 * self._feature_z("P_rel_beta_F", features["P_rel_beta_F"])
            - 0.2 * self._feature_z("beta_alpha_ratio_F",
                                    features["beta_alpha_ratio_F"])
        )
        error_surprise_raw = (
            1.0 * self._feature_z("P_rel_theta_F", features["P_rel_theta_F"])
            - 0.6 * self._feature_z("P_rel_alpha_F", features["P_rel_alpha_F"])
            + 0.5
            * self._feature_z(
                "theta_alpha_ratio_FP", features["theta_alpha_ratio_FP"]
            )
            + 0.3 * self._feature_z("beta_alpha_ratio_F",
                                    features["beta_alpha_ratio_F"])
        )

        self.current_focus_index += self.index_smoothing * (
            focus_raw - self.current_focus_index
        )
        self.current_stress_index += self.index_smoothing * (
            stress_raw - self.current_stress_index
        )
        self.current_engagement_index += self.index_smoothing * (
            engagement_raw - self.current_engagement_index
        )
        self.current_relaxation_index += self.index_smoothing * (
            relaxation_raw - self.current_relaxation_index
        )
        self.current_error_surprise_index += self.index_smoothing * (
            error_surprise_raw - self.current_error_surprise_index
        )

        return self._build_output(features)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _register_filter(self, name: str, band: Tuple[float, float]) -> None:
        sos = _design_bandpass(band[0], band[1], self.fs, self.filter_order)
        self._sos_filters[name] = sos
        self._filter_states[name] = _init_filter_state(
            sos.shape[0], self.n_channels)

    def _apply_filter_block(self, data: np.ndarray, name: str) -> np.ndarray:
        """Apply sos filter to all channels, maintaining streaming state."""
        sos = self._sos_filters[name]
        states = self._filter_states[name]
        out = np.empty_like(data)
        for ch in range(self.n_channels):
            out[:, ch], states[ch] = signal.sosfilt(
                sos, data[:, ch], zi=states[ch])
        self._filter_states[name] = states
        return out

    def _evaluate_artifacts(self, samples: np.ndarray) -> float:
        """Return data quality score in [0, 1] based on amplitude and gradient."""
        amp_mask = np.abs(samples) > self.amp_threshold
        diff = np.diff(samples, axis=0, prepend=samples[[0], :])
        grad_mask = np.abs(diff) > self.grad_threshold
        noisy_mask = np.logical_or(amp_mask, grad_mask)
        self._last_noisy_fraction = np.mean(noisy_mask, axis=0)
        noisy_ratio = float(np.mean(noisy_mask))
        quality = 1.0 - noisy_ratio
        return max(0.0, min(1.0, quality))

    def _block_is_too_noisy(self, n_samples: int) -> bool:
        noisy_channels = np.sum(
            self._last_noisy_fraction > self.noisy_fraction_threshold
        )
        if noisy_channels >= self.noisy_channel_ratio * self.n_channels:
            return True
        if n_samples < 8 and self.data_quality < 0.5:
            return True
        return False

    def _compute_features(self) -> Dict[str, float]:
        rel_theta = self._relative_powers["theta"]
        rel_alpha = self._relative_powers["alpha"]
        rel_beta = self._relative_powers["beta"]

        feats = {
            "P_rel_theta_F": _avg(rel_theta, self.groups["frontal"]),
            "P_rel_alpha_F": _avg(rel_alpha, self.groups["frontal"]),
            "P_rel_beta_F": _avg(rel_beta, self.groups["frontal"]),
            "P_rel_alpha_P": _avg(rel_alpha, self.groups["parietal"]),
            "P_rel_alpha_O": _avg(rel_alpha, self.groups["occipital"]),
        }
        feats["P_rel_alpha_PO"] = 0.5 * (
            feats["P_rel_alpha_P"] + feats["P_rel_alpha_O"]
        )
        feats["theta_alpha_ratio_FP"] = feats["P_rel_theta_F"] / (
            feats["P_rel_alpha_P"] + EPS
        )
        feats["beta_alpha_ratio_F"] = feats["P_rel_beta_F"] / (
            feats["P_rel_alpha_F"] + EPS
        )
        alpha_left = _avg(rel_alpha, self.groups["left_frontal"])
        alpha_right = _avg(rel_alpha, self.groups["right_frontal"])
        feats["FAA"] = math.log((alpha_right + EPS) / (alpha_left + EPS))
        return feats

    def _update_baseline_buffer(self, features: Mapping[str, float]) -> None:
        if not self._baseline_collecting:
            return
        for feat in self.feature_names:
            if feat not in features:
                continue
            self._baseline_buffer.setdefault(feat, []).append(features[feat])

    def _feature_z(self, feat: str, value: float) -> float:
        stats = self._baseline_stats.get(feat)
        if stats is None:
            if not self._baseline_warned:
                warnings.warn(
                    "Baseline statistics unavailable; raw feature values are used.",
                    stacklevel=2,
                )
                self._baseline_warned = True
            return value
        return (value - stats.mean) / (stats.std + EPS)

    def _build_output(
        self, features: Optional[Mapping[str, float]] = None
    ) -> Dict[str, float]:
        out = {
            "focus_index": float(self.current_focus_index),
            "stress_index": float(self.current_stress_index),
            "engagement_index": float(self.current_engagement_index),
            "relaxation_index": float(self.current_relaxation_index),
            "error_surprise_index": float(self.current_error_surprise_index),
            "data_quality": float(self.data_quality),
        }
        if features:
            out.update(features)
        return out

    def channel_power(self) -> np.ndarray:
        return self._channel_power.copy()

    def channel_power_normalized(self) -> np.ndarray:
        if self._channel_power is None or self._channel_power.size == 0:
            return np.zeros(self.n_channels, dtype=np.float64)
        min_val = float(np.min(self._channel_power))
        max_val = float(np.max(self._channel_power))
        denom = max(max_val - min_val, EPS)
        normalized = (self._channel_power - min_val) / denom
        return np.clip(normalized, 0.0, 1.0)


def _simulate_eeg(n_samples: int, n_channels: int, fs: float) -> np.ndarray:
    """Generate smooth pseudo-EEG for demonstration purposes."""
    t = np.linspace(0, n_samples / fs, n_samples, endpoint=False)
    data = np.zeros((n_samples, n_channels), dtype=np.float64)
    base_freqs = np.linspace(8.0, 15.0, n_channels)
    for ch in range(n_channels):
        alpha = np.sin(
            2 * np.pi * base_freqs[ch] * t + np.random.rand() * 2 * np.pi)
        theta = 0.5 * np.sin(2 * np.pi * 5.5 * t +
                             np.random.rand() * 2 * np.pi)
        noise = 0.2 * np.random.randn(n_samples)
        data[:, ch] = 15 * (alpha + theta + noise)
    return data


OSC_METRIC_PATHS: Mapping[str, str] = {
    "focus": "focus_index",
    "stress": "stress_index",
    "engagement": "engagement_index",
    "relaxation": "relaxation_index",
    "error_surprise": "error_surprise_index",
    "quality": "data_quality",
}


def _osc_address(prefix: str, leaf: str) -> str:
    prefix = prefix.strip()
    leaf = leaf.lstrip("/")
    if not prefix:
        return f"/{leaf}"
    if not prefix.startswith("/"):
        prefix = "/" + prefix
    return f"{prefix.rstrip('/')}/{leaf}"


def send_metrics_via_osc(
    client: Any, metrics: Mapping[str, float], *, prefix: str = ""
) -> None:
    """
    Send key metrics via OSC.

    Address map (with optional `prefix`):
      /focus, /stress, /engagement, /relaxation, /error_surprise, /quality
    """
    for osc_name, metric_key in OSC_METRIC_PATHS.items():
        if metric_key not in metrics:
            continue
        client.send_message(_osc_address(prefix, osc_name),
                            float(metrics[metric_key]))


def send_timing_via_osc(
    client: Any,
    *,
    prefix: str = "",
    seq: Optional[int] = None,
    timestamp: Optional[float] = None,
) -> None:
    """
    Send a timing marker to estimate end-to-end latency and jitter.

    Address (with optional `prefix`): /time
    Payload: [timestamp_seconds, seq]
    """
    if timestamp is None:
        import time
        timestamp = time.time()
    payload = [float(timestamp)]
    if seq is not None:
        payload.append(int(seq))
    client.send_message(_osc_address(prefix, "time"), payload)


def send_channel_power_via_osc(
    client: Any,
    channel_names: Iterable[str],
    normalized_powers: Iterable[float],
    *,
    prefix: str = "",
    leaf: str = "power",
) -> None:
    """
    Send per-channel normalized power via OSC.

    Address map (with optional `prefix`):
      /power/AF3, /power/F7, ... (14 channels)
    """
    for name, value in zip(channel_names, normalized_powers):
        client.send_message(_osc_address(prefix, f"{leaf}/{name}"), float(value))


class RollingDiffStats:
    def __init__(self, window_seconds: float, std_ref: float) -> None:
        self.window_seconds = window_seconds
        self.std_ref = std_ref
        self.samples: deque = deque()
        self.last_value: Optional[float] = None

    def update(self, value: float, now: float) -> None:
        if self.last_value is None:
            self.last_value = value
            return
        diff = value - self.last_value
        self.last_value = value
        self.samples.append((now, diff))
        while self.samples and (now - self.samples[0][0]) > self.window_seconds:
            self.samples.popleft()

    def normalized(self) -> float:
        if len(self.samples) < 4:
            return 0.0
        diffs = [d for _, d in self.samples]
        mean = float(np.mean(diffs))
        var = float(np.mean([(d - mean) ** 2 for d in diffs]))
        std = math.sqrt(var)
        return max(0.0, min(1.0, std / max(EPS, self.std_ref)))


def send_symbolic_via_osc(
    client: Any, metrics: Mapping[str, float], *, prefix: str = ""
) -> None:
    for key in ("metastability", "entropy", "slope"):
        if key not in metrics:
            continue
        client.send_message(_osc_address(prefix, key), float(metrics[key]))


def _select_stream(
    streams: List[Any], stream_name: Optional[str], stream_type: Optional[str]
) -> Any:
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


def plot_metrics_history(
    metrics_history: Dict[str, List[float]],
    *,
    fs: float,
    chunk_size: int,
) -> None:
    """Plot the collected metrics history at the end of the session."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is required for plotting. Install: pip install matplotlib")
        return

    if not metrics_history or not any(metrics_history.values()):
        print("No metrics data to plot.")
        return

    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    fig.suptitle('EEG Metrics Over Time', fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])

    plot_configs = [
        ('focus_index', 'Focus Index', axes[0, 0], 'blue'),
        ('stress_index', 'Stress Index', axes[0, 1], 'red'),
        ('engagement_index', 'Engagement Index', axes[1, 0], 'green'),
        ('relaxation_index', 'Relaxation Index', axes[1, 1], 'purple'),
        ('error_surprise_index', 'Error/Surprise Index', axes[2, 0], 'orange'),
        ('data_quality', 'Data Quality', axes[2, 1], 'gray'),
    ]

    dt = chunk_size / fs  # seconds per metric update

    for metric_key, title, ax, color in plot_configs:
        if metric_key not in metrics_history or not metrics_history[metric_key]:
            ax.set_title(title)
            ax.text(0.5, 0.5, 'No data', ha='center',
                    va='center', transform=ax.transAxes)
            continue

        values = np.asarray(metrics_history[metric_key])
        time_points = np.arange(len(values)) * dt

        ax.plot(time_points, values, color=color, linewidth=1.5, alpha=0.8)
        ax.set_title(title)
        ax.set_xlabel('Time (seconds)')
        ax.set_ylabel('Value')
        ax.grid(True, alpha=0.3)

        mean_val = values.mean()
        ax.axhline(mean_val, color=color, linestyle='--', alpha=0.5,
                   label=f'Mean: {mean_val:.3f}')
        ax.legend(loc='upper right', fontsize=8)

    plt.show()


def main() -> None:
    import argparse
    import sys
    import time

    parser = argparse.ArgumentParser(
        description=(
            "Compute focus/stress/engagement/relaxation/error-surprise/quality metrics "
            "and send them via OSC."
        )
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use simulated EEG data instead of an LSL stream.",
    )
    parser.add_argument("--seconds", type=float,
                        default=30.0, help="Demo duration.")
    parser.add_argument(
        "--fs",
        type=float,
        default=256.0,
        help="Sampling rate for demo/fallback when LSL stream has unknown nominal rate.",
    )
    parser.add_argument("--stream-name", type=str, default=None)
    parser.add_argument("--stream-type", type=str, default="EEG")
    parser.add_argument("--wait-time", type=float, default=5.0)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--baseline-seconds", type=float, default=30.0)

    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="File saving",
    )

    parser.add_argument(
        "--index-smoothing",
        type=float,
        default=0.1,
        help="EMA smoothing factor for the indices (matches EEGRealTimeProcessor).",
    )
    parser.add_argument(
        "--ip", default="127.0.0.1", help="The IP of the OSC server."
    )
    parser.add_argument(
        "--port", type=int, default=5555, help="The port the OSC server is listening on."
    )
    parser.add_argument(
        "--osc-prefix",
        type=str,
        default="",
        help="Optional OSC address prefix (e.g., '/eeg').",
    )
    parser.add_argument(
        "--print-interval",
        type=float,
        default=1.0,
        help="Seconds between console prints (set <=0 to disable).",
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
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Duration in seconds to collect data (default: run indefinitely until Ctrl+C).",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Display plots of metrics at the end of the session.",
    )
    args = parser.parse_args()

    try:
        from pythonosc import udp_client
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "python-osc is required for OSC output. Install: pip install python-osc") from exc

    client = udp_client.SimpleUDPClient(args.ip, args.port)

    if args.demo:
        processor = EEGRealTimeProcessor(
            fs=args.fs,
            index_smoothing=args.index_smoothing,
            amp_threshold=args.amp_threshold,
            grad_threshold=args.grad_threshold,
            disable_artifact_rejection=args.disable_artifact_rejection
        )
        total_samples = max(0, int(args.seconds * processor.fs))
        simulated = _simulate_eeg(
            total_samples, processor.n_channels, processor.fs)

        baseline_samples = 0
        if args.baseline_seconds > 0 and processor.fs > 0:
            baseline_samples = max(
                0, min(total_samples, int(args.baseline_seconds * processor.fs)))

        if baseline_samples > 0:
            processor.start_baseline()
            for start in range(0, baseline_samples, args.chunk_size):
                processor.feed_samples(
                    simulated[start: start + args.chunk_size])
            stats = processor.stop_baseline()

        print("Streaming metrics (demo). Press Ctrl+C to stop.")
        start_time = time.time()
        next_print = start_time

        # Track metrics for statistics
        metrics_history = {
            'focus_index': [],
            'stress_index': [],
            'engagement_index': [],
            'relaxation_index': [],
            'error_surprise_index': [],
            'data_quality': []
        }

        seq = 0
        diff_stats = RollingDiffStats(ENTROPY_WINDOW_SECONDS, ENTROPY_STD_REF)
        try:
            for start in range(baseline_samples, total_samples, args.chunk_size):
                metrics = processor.feed_samples(
                    simulated[start: start + args.chunk_size])
                now = time.time()
                combined = 0.5 * (
                    metrics.get("engagement_index", 0.0)
                    + metrics.get("stress_index", 0.0)
                )
                diff_stats.update(combined, now)
                metrics["entropy"] = diff_stats.normalized()
                metrics["metastability"] = metrics["entropy"]
                metrics["slope"] = 0.5
                send_metrics_via_osc(client, metrics, prefix=args.osc_prefix)
                send_channel_power_via_osc(
                    client,
                    processor.channel_names,
                    processor.channel_power_normalized(),
                    prefix=args.osc_prefix,
                )
                send_symbolic_via_osc(client, metrics, prefix=args.osc_prefix)
                send_timing_via_osc(client, prefix=args.osc_prefix, seq=seq)
                seq += 1

                # Store metrics for statistics
                for key in metrics_history:
                    if key in metrics:
                        metrics_history[key].append(metrics[key])

                now = time.time()
                if args.print_interval > 0 and now >= next_print:
                    elapsed = now - start_time
                    print(
                        f"[{elapsed:6.1f}s] "
                        f"Focus={metrics['focus_index']:+.3f}  "
                        f"Stress={metrics['stress_index']:+.3f}  "
                        f"Engagement={metrics['engagement_index']:+.3f}  "
                        f"Relaxation={metrics['relaxation_index']:+.3f}  "
                        f"Error/Surprise={metrics['error_surprise_index']:+.3f}  "
                        f"Quality={metrics['data_quality']:.2f}"
                    )
                    next_print = now + args.print_interval
        except KeyboardInterrupt:
            print("\nStopped by user.")

        # Print summary statistics
        print("\n" + "="*60)
        print("SESSION SUMMARY")
        print("="*60)
        for key, values in metrics_history.items():
            if not values:
                continue
            arr = np.array(values)
            mean_val = np.mean(arr)
            std_val = np.std(arr)
            min_val = np.min(arr)
            max_val = np.max(arr)

            # Format key name nicely
            display_name = key.replace('_', ' ').title()
            print(
                f"{display_name:20s}: Mean={mean_val:+.3f}  Std={std_val:.3f}  Min={min_val:+.3f}  Max={max_val:+.3f}")

        print("="*60)

        # Plot if requested
        if args.plot:
            plot_metrics_history(
                metrics_history,
                fs=processor.fs,
                chunk_size=args.chunk_size,
            )

        return

    try:
        from pylsl import StreamInlet, resolve_streams
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "pylsl is required for LSL input. Install: pip install pylsl") from exc

    print("Resolving LSL streams...")
    streams = resolve_streams(args.wait_time)
    info = _select_stream(streams, args.stream_name, args.stream_type)
    nominal_fs = float(info.nominal_srate())
    fs = nominal_fs if nominal_fs > 0 else args.fs
    processor = EEGRealTimeProcessor(
        fs=fs,
        index_smoothing=args.index_smoothing,
        amp_threshold=args.amp_threshold,
        grad_threshold=args.grad_threshold,
        disable_artifact_rejection=args.disable_artifact_rejection
    )

    # FIX: Convert max_buflen to integer
    max_buflen = int(max(args.baseline_seconds, 10.0) * 2)
    inlet = StreamInlet(info, recover=True, max_buflen=max_buflen)
    print(
        f"Connected to '{info.name()}' ({info.type()}), {info.channel_count()} channels @ {nominal_fs} Hz"
    )

    if args.baseline_seconds > 0:
        print(f"Collecting baseline for {args.baseline_seconds:.1f} s...")
        processor.start_baseline()

        baseline_start = time.time()
        next_log = baseline_start
        deadline = baseline_start + args.baseline_seconds

        while time.time() < deadline:
            chunk, _ = inlet.pull_chunk(
                timeout=1.0, max_samples=args.chunk_size
            )
            if not chunk:
                continue

            samples = np.asarray(chunk, dtype=np.float64)
            metrics = processor.feed_samples(samples)

            now = time.time()
            if now >= next_log:
                elapsed = now - baseline_start
                log_metrics_to_csv(
                    metrics,
                    elapsed,
                    args.save + ".csv",
                    is_baseline=True,
                )
                next_log = now + args.print_interval

        stats = processor.stop_baseline()
        print(f"Baseline stats: {stats}")
        save_baseline_stats_to_csv(stats, args.save +"_baseline_stats.csv")

    print("Streaming metrics. Press Ctrl+C to stop.")
    start_time = time.time()
    next_print = start_time
    deadline = start_time + args.duration if args.duration else None

    # Track metrics for statistics
    metrics_history = {
        'focus_index': [],
        'stress_index': [],
        'engagement_index': [],
        'relaxation_index': [],
        'error_surprise_index': [],
        'data_quality': []
    }

    seq = 0
    diff_stats = RollingDiffStats(ENTROPY_WINDOW_SECONDS, ENTROPY_STD_REF)
    try:
        while True:
            now = time.time()
            if deadline and now >= deadline:
                elapsed = now - start_time
                print(f"\nCompleted {elapsed:.1f}s data collection.")
                break

            chunk, _ = inlet.pull_chunk(
                timeout=1.0, max_samples=args.chunk_size)
            if not chunk:
                continue
            samples = np.asarray(chunk, dtype=np.float64)

            metrics = processor.feed_samples(samples)
            now = time.time()
            combined = 0.5 * (
                metrics.get("engagement_index", 0.0)
                + metrics.get("stress_index", 0.0)
            )
            diff_stats.update(combined, now)
            metrics["entropy"] = diff_stats.normalized()
            metrics["metastability"] = metrics["entropy"]
            metrics["slope"] = 0.5
            send_metrics_via_osc(client, metrics, prefix=args.osc_prefix)
            send_channel_power_via_osc(
                client,
                processor.channel_names,
                processor.channel_power_normalized(),
                prefix=args.osc_prefix,
            )
            send_symbolic_via_osc(client, metrics, prefix=args.osc_prefix)
            send_timing_via_osc(client, prefix=args.osc_prefix, seq=seq)
            seq += 1

            # Store metrics for statistics
            for key in metrics_history:
                if key in metrics:
                    metrics_history[key].append(metrics[key])

            now = time.time()
            if args.print_interval > 0 and now >= next_print:
                elapsed = now - start_time
                remaining = f" ({deadline - now:.0f}s remaining)" if deadline else ""
                print(
                    f"[{elapsed:6.1f}s{remaining}] "
                    f"Focus={metrics['focus_index']:+.3f}  "
                    f"Stress={metrics['stress_index']:+.3f}  "
                    f"Engagement={metrics['engagement_index']:+.3f}  "
                    f"Relaxation={metrics['relaxation_index']:+.3f}  "
                    f"Error/Surprise={metrics['error_surprise_index']:+.3f}  "
                    f"Quality={metrics['data_quality']:.2f}"
                )
                log_metrics_to_csv(metrics, elapsed, args.save + ".csv")
                next_print = now + args.print_interval
    except KeyboardInterrupt:
        print("\nStopped by user.")
    except Exception as exc:  # pragma: no cover
        print(f"metric-measure failed: {exc}", file=sys.stderr)
        raise
    finally:
        inlet.close_stream()

        # Print summary statistics
        print("\n" + "="*60)
        for key, values in metrics_history.items():
            if not values:
                continue
            arr = np.array(values)
            mean_val = np.mean(arr)
            std_val = np.std(arr)
            min_val = np.min(arr)
            max_val = np.max(arr)

            # Format key name nicely
            display_name = key.replace('_', ' ').title()
            print(
                f"{display_name:20s}: Mean={mean_val:+.3f}  Std={std_val:.3f}  Min={min_val:+.3f}  Max={max_val:+.3f}")

        print("="*60)

        save_session_summary_to_csv(
            metrics_history, args.save + "_summary_stats.csv")

        # Plot if requested
        if args.plot:
            plot_metrics_history(
                metrics_history,
                fs=fs,
                chunk_size=args.chunk_size,
            )


if __name__ == "__main__":
    main()

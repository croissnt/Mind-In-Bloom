"""
Compute focus, stress, engagement, relaxation, error/surprise, and quality metrics.

This variant adds streaming ICA denoising before band-power feature extraction.
When run as a script, this file can also stream metrics from an LSL EEG stream and
send them via OSC.
"""
# python tools/ica-metric-measure.py --ip 127.0.0.1 --port 6970 --osc-prefix /eeg --plot
from __future__ import annotations

from collections import deque
from datetime import datetime
import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np
from scipy import signal

import json
from pathlib import Path
from utils import log_metrics_to_csv, save_session_summary_to_csv, save_baseline_stats_to_csv, calculate_metric_thresholds, identify_most_outlier_metric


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


class StreamingICA:
    """Streaming FastICA denoiser using a rolling fit buffer."""

    def __init__(
        self,
        *,
        fs: float,
        n_channels: int,
        n_components: Optional[int] = None,
        fit_seconds: float = 20.0,
        refit_seconds: float = 30.0,
        component_z_threshold: float = 3.0,
        component_bad_fraction: float = 0.2,
        max_components_to_remove: int = 4,
        max_iter: int = 400,
        random_state: int = 42,
    ) -> None:
        try:
            from sklearn.decomposition import FastICA
            from sklearn.exceptions import ConvergenceWarning
        except ImportError as exc:
            raise RuntimeError(
                "scikit-learn is required for ICA denoising. Install: pip install scikit-learn"
            ) from exc

        self._FastICA = FastICA
        self._ConvergenceWarning = ConvergenceWarning
        self.fs = float(fs)
        self.n_channels = int(n_channels)
        self.requested_n_components = (
            int(n_components) if n_components is not None else None
        )
        self.fit_samples = max(128, int(max(fit_seconds, 1.0) * self.fs))
        self.refit_samples = max(0, int(max(refit_seconds, 0.0) * self.fs))
        self.component_z_threshold = max(float(component_z_threshold), 0.5)
        self.component_bad_fraction = min(max(float(component_bad_fraction), 0.0), 1.0)
        self.max_components_to_remove = max(0, int(max_components_to_remove))
        self.max_iter = max(50, int(max_iter))
        self.random_state = int(random_state)

        self._history: deque[np.ndarray] = deque()
        self._history_samples = 0
        self._ica: Optional[Any] = None
        self._component_std: Optional[np.ndarray] = None
        self._samples_since_fit = 0
        self._last_effective_rank = 0
        self._last_n_components = 0

    @property
    def is_ready(self) -> bool:
        return self._ica is not None and self._component_std is not None

    def reset(self) -> None:
        self._history.clear()
        self._history_samples = 0
        self._ica = None
        self._component_std = None
        self._samples_since_fit = 0
        self._last_effective_rank = 0
        self._last_n_components = 0

    def _push_history(self, block: np.ndarray) -> None:
        if block.size == 0:
            return
        self._history.append(block.copy())
        self._history_samples += block.shape[0]

        while self._history and self._history_samples > self.fit_samples:
            head = self._history[0]
            excess = self._history_samples - self.fit_samples
            if head.shape[0] <= excess:
                self._history.popleft()
                self._history_samples -= head.shape[0]
            else:
                self._history[0] = head[excess:, :]
                self._history_samples -= excess
                break

    def _history_array(self) -> np.ndarray:
        if not self._history:
            return np.empty((0, self.n_channels), dtype=np.float64)
        return np.concatenate(list(self._history), axis=0)

    def _estimate_effective_rank(self, fit_data: np.ndarray) -> int:
        """
        Estimate effective rank from singular values.

        EEG blocks entering this class are already common-average referenced
        in this project, so the theoretical maximum rank is n_channels - 1.
        """
        if fit_data.size == 0:
            return 0
        centered = fit_data - np.mean(fit_data, axis=0, keepdims=True)
        singular_values = np.linalg.svd(centered, compute_uv=False)
        if singular_values.size == 0:
            return 0
        tol = float(singular_values[0]) * 1e-7
        effective_rank = int(np.sum(singular_values > tol))
        max_rank_after_car = max(1, self.n_channels - 1)
        return max(1, min(effective_rank, max_rank_after_car))

    def _select_n_components(self, effective_rank: int) -> int:
        if self.requested_n_components is not None:
            return max(1, min(self.requested_n_components, effective_rank))
        return max(1, effective_rank)

    def _fit(self, fit_data: np.ndarray) -> bool:
        effective_rank = self._estimate_effective_rank(fit_data)
        n_components = self._select_n_components(effective_rank)
        if n_components < 2:
            return False

        min_required = max(n_components * 20, 256)
        if fit_data.shape[0] < min_required:
            return False

        try:
            ica = self._FastICA(
                n_components=n_components,
                whiten="unit-variance",
                max_iter=self.max_iter,
                random_state=self.random_state,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=self._ConvergenceWarning)
                sources = ica.fit_transform(fit_data)
        except Exception as exc:
            warnings.warn(f"ICA fit failed: {exc}", stacklevel=2)
            return False

        component_std = np.std(sources, axis=0, ddof=1)
        component_std = np.where(component_std < 1e-6, 1e-6, component_std)
        self._ica = ica
        self._component_std = component_std
        self._samples_since_fit = 0
        self._last_effective_rank = int(effective_rank)
        self._last_n_components = int(n_components)
        return True

    def maybe_refit(self, *, force: bool = False) -> bool:
        if self._history_samples == 0:
            return False

        need_fit = not self.is_ready
        if not need_fit and not force:
            if self.refit_samples <= 0:
                return False
            if self._samples_since_fit < self.refit_samples:
                return False

        fit_data = self._history_array()
        if fit_data.size == 0:
            return False
        return self._fit(fit_data)

    def process(self, block: np.ndarray) -> Tuple[np.ndarray, int]:
        block = np.asarray(block, dtype=np.float64)
        if block.ndim != 2 or block.shape[1] != self.n_channels:
            raise ValueError(
                f"ICA block must be (n, {self.n_channels}) but received {block.shape}"
            )
        if block.size == 0:
            return block, 0

        self._push_history(block)
        self._samples_since_fit += block.shape[0]
        self.maybe_refit(force=False)
        if not self.is_ready:
            return block, 0

        assert self._ica is not None
        assert self._component_std is not None

        sources = self._ica.transform(block)
        z = np.abs(sources) / (self._component_std + EPS)
        bad_fraction = np.mean(z > self.component_z_threshold, axis=0)
        bad_components = bad_fraction > self.component_bad_fraction

        removed = int(np.sum(bad_components))
        if removed > self.max_components_to_remove > 0:
            ranked = np.argsort(-bad_fraction)
            keep_mask = np.zeros_like(bad_components, dtype=bool)
            keep_mask[ranked[: self.max_components_to_remove]] = True
            bad_components = keep_mask
            removed = int(np.sum(bad_components))

        if removed > 0:
            sources = sources.copy()
            sources[:, bad_components] = 0.0

        clip_limit = self.component_z_threshold * self._component_std
        sources = np.clip(sources, -clip_limit, clip_limit)
        cleaned = self._ica.inverse_transform(sources)
        return cleaned, removed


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
    use_ica: bool = True
    ica_fit_seconds: float = 20.0
    ica_refit_seconds: float = 30.0
    ica_n_components: Optional[int] = None
    ica_component_z_threshold: float = 3.0
    ica_component_bad_fraction: float = 0.2
    ica_max_components_to_remove: int = 4
    ica_max_iter: int = 400
    ica_random_state: int = 42
    normalization_std_scale: float = 1.5

    def __post_init__(self) -> None:
        self.n_channels = len(self.channel_names)
        self.normalization_std_scale = max(
            0.1, float(self.normalization_std_scale)
        )
        if self.n_channels != len(CHANNEL_NAMES):
            warnings.warn(
                "Unexpected channel count; default mappings assume 14 channels.",
                stacklevel=2,
            )

        self._ica_denoiser: Optional[StreamingICA] = None
        self._last_removed_components = 0
        if self.use_ica:
            try:
                self._ica_denoiser = StreamingICA(
                    fs=self.fs,
                    n_channels=self.n_channels,
                    n_components=self.ica_n_components,
                    fit_seconds=self.ica_fit_seconds,
                    refit_seconds=self.ica_refit_seconds,
                    component_z_threshold=self.ica_component_z_threshold,
                    component_bad_fraction=self.ica_component_bad_fraction,
                    max_components_to_remove=self.ica_max_components_to_remove,
                    max_iter=self.ica_max_iter,
                    random_state=self.ica_random_state,
                )
            except RuntimeError as exc:
                warnings.warn(f"{exc}. ICA denoising will be disabled.", stacklevel=2)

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
        self.current_focus_index = 0.0
        self.current_stress_index = 0.0
        self.current_engagement_index = 0.0
        self.current_relaxation_index = 0.0
        self.current_error_surprise_index = 0.0
        self.data_quality = 1.0
        self._last_noisy_fraction = np.zeros(self.n_channels, dtype=np.float64)
        self._last_removed_components = 0
        if self._ica_denoiser is not None:
            self._ica_denoiser.reset()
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
        if self._ica_denoiser is not None:
            self._ica_denoiser.maybe_refit(force=True)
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
        # During baseline collection, keep processing blocks even if noisy so
        # baseline stats are not left empty by aggressive gating.
        if (
            not self.disable_artifact_rejection
            and not self._baseline_collecting
            and self._block_is_too_noisy(samples.shape[0])
        ):
            return self._build_output()

        referenced = samples - np.mean(samples, axis=1, keepdims=True)
        if self._ica_denoiser is not None:
            referenced, self._last_removed_components = self._ica_denoiser.process(
                referenced
            )
        else:
            self._last_removed_components = 0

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
        scaled_std = stats.std * self.normalization_std_scale
        return (value - stats.mean) / (scaled_std + EPS)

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
            "ica_enabled": float(1.0 if self._ica_denoiser is not None else 0.0),
            "ica_ready": float(
                1.0 if self._ica_denoiser is not None and self._ica_denoiser.is_ready else 0.0
            ),
            "ica_removed_components": float(self._last_removed_components),
            "ica_effective_rank": float(
                self._ica_denoiser._last_effective_rank if self._ica_denoiser is not None else 0.0
            ),
            "ica_components_used": float(
                self._ica_denoiser._last_n_components if self._ica_denoiser is not None else 0.0
            ),
        }
        if features:
            out.update(features)
        return out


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
            "Compute EEG metrics with streaming ICA denoising and send them via OSC."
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
        help="Optional output filename stem (without .csv). Default: current date_time (YYYYMMDD_HHMMSS).",
    )

    parser.add_argument(
        "--index-smoothing",
        type=float,
        default=0.1,
        help="EMA smoothing factor for the indices (matches EEGRealTimeProcessor).",
    )
    parser.add_argument(
        "--normalization-std-scale",
        type=float,
        default=1.5,
        help=(
            "Scale factor for baseline std used in z-normalization "
            "(default: 1.5, larger = wider normalization range)."
        ),
    )
    parser.add_argument(
        "--ip", default="127.0.0.1", help="The IP of the OSC server."
    )
    parser.add_argument(
        "--port", type=int, default=6970, help="The port the OSC server is listening on."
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
        "--disable-ica",
        action="store_true",
        help="Disable ICA denoising (enabled by default in this script).",
    )
    parser.add_argument(
        "--ica-fit-seconds",
        type=float,
        default=20.0,
        help="Seconds of recent data used to fit ICA (default: 20.0).",
    )
    parser.add_argument(
        "--ica-refit-seconds",
        type=float,
        default=30.0,
        help="Seconds between ICA refits (default: 30.0, <=0 disables refit).",
    )
    parser.add_argument(
        "--ica-n-components",
        type=int,
        default=None,
        help="ICA component count (default: auto = effective rank after CAR).",
    )
    parser.add_argument(
        "--ica-z-threshold",
        type=float,
        default=3.0,
        help="Per-component z threshold for artifact detection (default: 3.0).",
    )
    parser.add_argument(
        "--ica-bad-fraction",
        type=float,
        default=0.2,
        help="Flag a component if artifact ratio exceeds this value (default: 0.2).",
    )
    parser.add_argument(
        "--ica-max-remove",
        type=int,
        default=4,
        help="Maximum ICA components to remove per chunk (default: 4, <=0 means unlimited).",
    )
    parser.add_argument(
        "--ica-max-iter",
        type=int,
        default=400,
        help="FastICA max iterations (default: 400).",
    )
    parser.add_argument(
        "--ica-random-state",
        type=int,
        default=42,
        help="FastICA random state (default: 42).",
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
    parser.add_argument("--outlier-interval", type=float, default=30.0,
                        help="Seconds between outlier detection updates (default: 30.0, set to 0 for every update).")
    args = parser.parse_args()

    save_stem = (args.save or "").strip()
    if save_stem.lower().endswith(".csv"):
        save_stem = save_stem[:-4]
    if not save_stem:
        save_stem = datetime.now().strftime("%Y%m%d_%H%M%S")
    metrics_csv_path = f"{save_stem}.csv"

    print(f"CSV output: {metrics_csv_path}")

    try:
        from pythonosc import udp_client
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "python-osc is required for OSC output. Install: pip install python-osc") from exc

    client = udp_client.SimpleUDPClient(args.ip, args.port)
    print(
        f"OSC destination: {args.ip}:{args.port}, prefix='{args.osc_prefix or '/'}'"
    )

    if args.demo:
        processor = EEGRealTimeProcessor(
            fs=args.fs,
            index_smoothing=args.index_smoothing,
            normalization_std_scale=args.normalization_std_scale,
            amp_threshold=args.amp_threshold,
            grad_threshold=args.grad_threshold,
            disable_artifact_rejection=args.disable_artifact_rejection,
            use_ica=not args.disable_ica,
            ica_fit_seconds=args.ica_fit_seconds,
            ica_refit_seconds=args.ica_refit_seconds,
            ica_n_components=args.ica_n_components,
            ica_component_z_threshold=args.ica_z_threshold,
            ica_component_bad_fraction=args.ica_bad_fraction,
            ica_max_components_to_remove=args.ica_max_remove,
            ica_max_iter=args.ica_max_iter,
            ica_random_state=args.ica_random_state,
        )
        print(
            "ICA mode:",
            "enabled" if processor._ica_denoiser is not None else "disabled",
        )
        print(
            f"Normalization std scale: {processor.normalization_std_scale:.3f} (larger = wider)"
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

        try:
            for start in range(baseline_samples, total_samples, args.chunk_size):
                metrics = processor.feed_samples(
                    simulated[start: start + args.chunk_size])
                send_metrics_via_osc(client, metrics, prefix=args.osc_prefix)

                # Store metrics for statistics
                for key in metrics_history:
                    if key in metrics:
                        metrics_history[key].append(metrics[key])

                now = time.time()
                elapsed = now - start_time
                log_metrics_to_csv(metrics, elapsed, metrics_csv_path)
                if args.print_interval > 0 and now >= next_print:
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
        normalization_std_scale=args.normalization_std_scale,
        amp_threshold=args.amp_threshold,
        grad_threshold=args.grad_threshold,
        disable_artifact_rejection=args.disable_artifact_rejection,
        use_ica=not args.disable_ica,
        ica_fit_seconds=args.ica_fit_seconds,
        ica_refit_seconds=args.ica_refit_seconds,
        ica_n_components=args.ica_n_components,
        ica_component_z_threshold=args.ica_z_threshold,
        ica_component_bad_fraction=args.ica_bad_fraction,
        ica_max_components_to_remove=args.ica_max_remove,
        ica_max_iter=args.ica_max_iter,
        ica_random_state=args.ica_random_state,
    )

    # FIX: Convert max_buflen to integer
    max_buflen = int(max(args.baseline_seconds, 10.0) * 2)
    inlet = StreamInlet(info, recover=True, max_buflen=max_buflen)
    print(
        f"Connected to '{info.name()}' ({info.type()}), {info.channel_count()} channels @ {nominal_fs} Hz"
    )
    print(
        "ICA mode:",
        "enabled" if processor._ica_denoiser is not None else "disabled",
    )
    print(
        f"Normalization std scale: {processor.normalization_std_scale:.3f} (larger = wider)"
    )

    thresholds = {}

    if args.baseline_seconds > 0:
        print(f"Collecting baseline for {args.baseline_seconds:.1f} s...")
        processor.start_baseline()

        baseline_start = None
        deadline = None
        first_sample_wait_start = time.time()
        first_sample_wait_timeout = max(10.0, args.baseline_seconds)
        baseline_samples_collected = 0
        baseline_chunks_collected = 0

        baseline_history = {
            'focus_index': [], 'stress_index': [], 'engagement_index': [],
            'relaxation_index': [], 'error_surprise_index': [], 'data_quality': []
        }

        while True:
            now = time.time()
            if baseline_start is not None and now >= deadline:
                break

            chunk, _ = inlet.pull_chunk(
                timeout=1.0, max_samples=args.chunk_size
            )
            if not chunk:
                if baseline_start is None and (time.time() - first_sample_wait_start) >= first_sample_wait_timeout:
                    warnings.warn(
                        f"No LSL samples arrived during baseline wait ({first_sample_wait_timeout:.1f}s). "
                        "Proceeding without baseline normalization.",
                        stacklevel=2,
                    )
                    break
                continue

            now = time.time()
            if baseline_start is None:
                baseline_start = now
                deadline = baseline_start + args.baseline_seconds
                print("Baseline data stream detected; timing starts now.")

            samples = np.asarray(chunk, dtype=np.float64)
            metrics = processor.feed_samples(samples)
            baseline_samples_collected += int(samples.shape[0])
            baseline_chunks_collected += 1
            for key in baseline_history:
                if key in metrics:
                    baseline_history[key].append(metrics[key])

            elapsed = now - baseline_start
            log_metrics_to_csv(
                metrics,
                elapsed,
                metrics_csv_path,
                is_baseline=True,
            )

        stats = processor.stop_baseline()

        thresholds = calculate_metric_thresholds(baseline_history)

        baseline_seconds_collected = baseline_samples_collected / max(processor.fs, 1e-6)
        print(
            f"Baseline chunks={baseline_chunks_collected}, samples={baseline_samples_collected}, "
            f"approx_data_seconds={baseline_seconds_collected:.2f}"
        )
        print(f"Baseline stats: {stats}")
        if args.save:
            save_baseline_stats_to_csv(
                stats, save_stem + "_baseline_stats.csv")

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
    next_outlier_check = start_time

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
            send_metrics_via_osc(client, metrics, prefix=args.osc_prefix)

            # Check for outliers at specified interval (or every update if interval is 0)
            if args.outlier_interval <= 0 or now >= next_outlier_check:
                outlier_metric, z_score, classification = identify_most_outlier_metric(
                    metrics, thresholds)
                client.send_message(
                    "outlier",
                    [outlier_metric, float(z_score), classification]
                )
                if args.outlier_interval > 0:
                    next_outlier_check = now + args.outlier_interval

            # Store metrics for statistics
            for key in metrics_history:
                if key in metrics:
                    metrics_history[key].append(metrics[key])

            now = time.time()
            elapsed = now - start_time
            log_metrics_to_csv(metrics, elapsed, metrics_csv_path)
            if args.print_interval > 0 and now >= next_print:
                remaining = f" ({deadline - now:.0f}s remaining)" if deadline else ""

                # Show outlier info only if we just checked for it
                outlier_info = ""
                if args.outlier_interval <= 0 or abs(now - next_outlier_check + args.outlier_interval) < 0.5:
                    outlier_metric, z_score, classification = identify_most_outlier_metric(
                        metrics, thresholds)
                    outlier_info = f"  | Outlier: {outlier_metric.replace('_index', '')}={classification} (z={z_score:.2f})"

                print(
                    f"[{elapsed:6.1f}s{remaining}] "
                    f"Focus={metrics['focus_index']:+.3f}  "
                    f"Stress={metrics['stress_index']:+.3f}  "
                    f"Engagement={metrics['engagement_index']:+.3f}  "
                    f"Relaxation={metrics['relaxation_index']:+.3f}  "
                    f"Error/Surprise={metrics['error_surprise_index']:+.3f}  "
                    f"Quality={metrics['data_quality']:.2f}"
                    f"{outlier_info}"
                )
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

        if args.save:
            save_session_summary_to_csv(
                metrics_history, save_stem + "_summary_stats.csv")

        # Plot if requested
        if args.plot:
            plot_metrics_history(
                metrics_history,
                fs=fs,
                chunk_size=args.chunk_size,
            )


if __name__ == "__main__":
    main()

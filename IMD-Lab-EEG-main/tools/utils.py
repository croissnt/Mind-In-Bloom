import csv
from dataclasses import dataclass
import os
from typing import Dict, List, Tuple
import numpy as np


@dataclass
class MetricThresholds:
    """Thresholds for classifying metric states."""
    metric_name: str
    baseline_mean: float
    baseline_std: float
    very_low: float
    low: float
    medium_low: float
    medium_high: float
    high: float
    very_high: float

    def classify(self, value: float) -> str:
        """Classify a metric value into a state category."""
        if value < self.very_low:
            return "very_low"
        elif value < self.low:
            return "low"
        elif value < self.medium_low:
            return "medium_low"
        elif value < self.medium_high:
            return "medium_high"
        elif value < self.high:
            return "high"
        elif value < self.very_high:
            return "high"
        else:
            return "very_high"

    def __str__(self) -> str:
        return (
            f"{self.metric_name}:\n"
            f"  Baseline: {self.baseline_mean:.3f} ± {self.baseline_std:.3f}\n"
            f"  Very Low:  < {self.very_low:.3f}\n"
            f"  Low:       < {self.low:.3f}\n"
            f"  Medium:    {self.medium_low:.3f} to {self.medium_high:.3f}\n"
            f"  High:      > {self.high:.3f}\n"
            f"  Very High: > {self.very_high:.3f}"
        )


def calculate_metric_thresholds(
    metrics_history: Dict[str, List[float]],
    sd_multipliers: Tuple[float, float, float, float] = (-1.0, -0.5, 0.5, 1.0)
) -> Dict[str, MetricThresholds]:
    """
    sd_multipliers : tuple
        Standard deviation multipliers for (very_low, low, high, very_high)
        Default: (-1.0, -0.5, 0.5, 1.0) creates these zones:
          - very_low:    value < mean - 1.0*std
          - low:         value < mean - 0.5*std
          - medium_low:  mean - 0.5*std <= value < mean
          - medium_high: mean <= value < mean + 0.5*std
          - high:        mean + 0.5*std <= value < mean + 1.0*std
          - very_high:   value >= mean + 1.0*std
    """
    thresholds = {}

    for metric_name, values in metrics_history.items():
        if not values:
            continue

        arr = np.array(values)
        mean_val = np.mean(arr)
        std_val = np.std(arr)

        # Ensure minimum std to avoid division issues
        if std_val < 1e-6:
            std_val = 1e-6

        thresholds[metric_name] = MetricThresholds(
            metric_name=metric_name,
            baseline_mean=mean_val,
            baseline_std=std_val,
            very_low=mean_val + sd_multipliers[0] * std_val,
            low=mean_val + sd_multipliers[1] * std_val,
            medium_low=mean_val + sd_multipliers[1] * std_val,
            medium_high=mean_val + sd_multipliers[2] * std_val,
            high=mean_val + sd_multipliers[2] * std_val,
            very_high=mean_val + sd_multipliers[3] * std_val,
        )

    return thresholds


EPS = 1e-8


def identify_most_outlier_metric(
    metrics: Dict[str, float],
    thresholds: Dict[str, MetricThresholds]
) -> Tuple[str, float, str]:
    """
    Identify which metric is the most outlier compared to others.

    Parameters
    ----------
    metrics : dict
        Current metric values
    thresholds : dict
        Threshold objects for each metric

    Returns
    -------
    tuple
        (metric_name, z_score, classification)
        - metric_name: Name of the most outlier metric
        - z_score: Absolute z-score (distance from baseline in standard deviations)
        - classification: State classification (e.g., "very_high", "low")
    """
    max_abs_z_score = 0.0
    most_outlier_metric = None
    most_outlier_classification = "medium_high"

    # Exclude data_quality from outlier detection (it's not a cognitive metric)
    cognitive_metrics = ['focus_index', 'stress_index', 'engagement_index',
                         'relaxation_index', 'error_surprise_index']

    for metric_name in cognitive_metrics:
        if metric_name not in metrics or metric_name not in thresholds:
            continue

        value = metrics[metric_name]
        threshold = thresholds[metric_name]

        # Calculate z-score (distance from baseline in standard deviations)
        z_score = (value - threshold.baseline_mean) / \
            (threshold.baseline_std + EPS)
        abs_z_score = abs(z_score)

        # Track the metric with the highest absolute z-score
        if abs_z_score > max_abs_z_score:
            max_abs_z_score = abs_z_score
            most_outlier_metric = metric_name
            most_outlier_classification = threshold.classify(value)

    if most_outlier_metric is None:
        most_outlier_metric = ""
        max_abs_z_score = 0.0

    return most_outlier_metric, max_abs_z_score, most_outlier_classification


def log_metrics_to_csv(metrics, elapsed, filename="eeg_metrics.csv", is_baseline=False):

    fieldnames = [
        "elapsed_s",
        "is_baseline",
        "focus",
        "stress",
        "engagement",
        "relaxation",
        "error_surprise",
        "data_quality",
    ]

    file_exists = os.path.exists(filename)

    row = {
        "elapsed_s": round(elapsed, 3),
        "is_baseline": int(is_baseline),
        "focus": metrics["focus_index"],
        "stress": metrics["stress_index"],
        "engagement": metrics["engagement_index"],
        "relaxation": metrics["relaxation_index"],
        "error_surprise": metrics["error_surprise_index"],
        "data_quality": metrics["data_quality"],
    }

    with open(filename, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def save_session_summary_to_csv(metrics_history, filename="session_01_summary.csv"):
    fieldnames = ["metric", "mean", "std", "min", "max"]

    file_exists = os.path.exists(filename)

    with open(filename, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        for key, values in metrics_history.items():
            if not values:
                continue

            arr = np.asarray(values)

            writer.writerow({
                "metric": key,
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
            })


def save_baseline_stats_to_csv(stats, filename="session_01_baseline_stats.csv"):
    """
    Save BaselineStats dict to CSV.

    stats format:
      {
        "P_rel_theta_F": BaselineStats(mean=..., std=...),
        ...
      }
    """
    fieldnames = ["feature", "mean", "std"]

    file_exists = os.path.exists(filename)

    with open(filename, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        for feature, baseline in stats.items():
            writer.writerow({
                "feature": feature,
                "mean": float(baseline.mean),
                "std": float(baseline.std),
            })

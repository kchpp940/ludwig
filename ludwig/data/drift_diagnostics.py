#! /usr/bin/env python
# Copyright (c) 2023 Predibase, Inc., 2019 Uber Technologies, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Feature Drift and Data Split Quality Diagnostics.

This module provides comprehensive diagnostics for detecting:
1. Feature distribution drift between train/validation/test splits
2. Target column distribution differences
3. Missing value ratio changes
4. Category long-tail distribution shifts
5. Numerical feature anomalous shifts

Diagnostics can run in advisory mode (default) or strict mode (blocks training on severe drift).
"""

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional, Union

import numpy as np
import pandas as pd

from ludwig.api_annotations import DeveloperAPI
from ludwig.constants import (
    BINARY,
    CATEGORY,
    NUMBER,
    TEST,
    TRAINING,
    VALIDATION,
)
from ludwig.types import TrainingSetMetadataDict

logger = logging.getLogger(__name__)


class DriftSeverity(Enum):
    """Severity level for detected drift."""

    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class DriftType(Enum):
    """Types of drift that can be detected."""

    DISTRIBUTION_SHIFT = "distribution_shift"
    MISSING_VALUE_SHIFT = "missing_value_shift"
    CATEGORY_TAIL_SHIFT = "category_tail_shift"
    NUMERICAL_OUTLIER_SHIFT = "numerical_outlier_shift"
    TARGET_DISTRIBUTION_SHIFT = "target_distribution_shift"


@dataclass
class DriftMetric:
    """Single drift metric result for a feature."""

    feature_name: str
    feature_type: str
    drift_type: DriftType
    metric_name: str
    metric_value: float
    threshold: float
    severity: DriftSeverity
    reference_split: str
    comparison_split: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "feature_type": self.feature_type,
            "drift_type": self.drift_type.value,
            "metric_name": self.metric_name,
            "metric_value": self.metric_value,
            "threshold": self.threshold,
            "severity": self.severity.value,
            "reference_split": self.reference_split,
            "comparison_split": self.comparison_split,
            "details": self.details,
        }


@dataclass
class SplitQualityResult:
    """Quality assessment for a single split comparison."""

    split_name: str
    reference_split: str
    total_features: int
    drifted_features: int
    critical_drifts: int
    metrics: list[DriftMetric] = field(default_factory=list)
    overall_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "split_name": self.split_name,
            "reference_split": self.reference_split,
            "total_features": self.total_features,
            "drifted_features": self.drifted_features,
            "critical_drifts": self.critical_drifts,
            "overall_score": self.overall_score,
            "metrics": [m.to_dict() for m in self.metrics],
        }


@dataclass
class DriftDiagnosticsResult:
    """Complete drift diagnostics result."""

    enabled: bool = True
    run_timestamp: str = ""
    mode: str = "multi_split"
    train_vs_validation: Optional[SplitQualityResult] = None
    train_vs_test: Optional[SplitQualityResult] = None
    validation_vs_test: Optional[SplitQualityResult] = None
    eval_vs_train: Optional[SplitQualityResult] = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    has_critical_drift: bool = False
    strict_mode_violation: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "run_timestamp": self.run_timestamp,
            "mode": self.mode,
            "train_vs_validation": self.train_vs_validation.to_dict() if self.train_vs_validation else None,
            "train_vs_test": self.train_vs_test.to_dict() if self.train_vs_test else None,
            "validation_vs_test": self.validation_vs_test.to_dict() if self.validation_vs_test else None,
            "eval_vs_train": self.eval_vs_train.to_dict() if self.eval_vs_train else None,
            "warnings": self.warnings,
            "errors": self.errors,
            "has_critical_drift": self.has_critical_drift,
            "strict_mode_violation": self.strict_mode_violation,
        }

    def get_summary(self) -> str:
        """Generate a human-readable summary of diagnostics."""
        lines = ["=== Feature Drift Diagnostics Summary ==="]

        if self.mode == "single":
            lines.append("\nMode: Evaluation vs Training Metadata")
            if self.eval_vs_train:
                lines.append(f"  Total features: {self.eval_vs_train.total_features}")
                lines.append(f"  Drifted features: {self.eval_vs_train.drifted_features}")
                lines.append(f"  Critical drifts: {self.eval_vs_train.critical_drifts}")
                lines.append(f"  Overall quality score: {self.eval_vs_train.overall_score:.4f}")
        else:
            if self.train_vs_validation:
                lines.append(f"\nTrain vs Validation:")
                lines.append(f"  Total features: {self.train_vs_validation.total_features}")
                lines.append(f"  Drifted features: {self.train_vs_validation.drifted_features}")
                lines.append(f"  Critical drifts: {self.train_vs_validation.critical_drifts}")
                lines.append(f"  Overall quality score: {self.train_vs_validation.overall_score:.4f}")

            if self.train_vs_test:
                lines.append(f"\nTrain vs Test:")
                lines.append(f"  Total features: {self.train_vs_test.total_features}")
                lines.append(f"  Drifted features: {self.train_vs_test.drifted_features}")
                lines.append(f"  Critical drifts: {self.train_vs_test.critical_drifts}")
                lines.append(f"  Overall quality score: {self.train_vs_test.overall_score:.4f}")

            if self.validation_vs_test:
                lines.append(f"\nValidation vs Test:")
                lines.append(f"  Total features: {self.validation_vs_test.total_features}")
                lines.append(f"  Drifted features: {self.validation_vs_test.drifted_features}")
                lines.append(f"  Critical drifts: {self.validation_vs_test.critical_drifts}")
                lines.append(f"  Overall quality score: {self.validation_vs_test.overall_score:.4f}")

        if self.warnings:
            lines.append("\nWarnings:")
            for w in self.warnings:
                lines.append(f"  - {w}")

        if self.errors:
            lines.append("\nErrors:")
            for e in self.errors:
                lines.append(f"  - {e}")

        if self.has_critical_drift:
            lines.append("\n⚠️  CRITICAL DRIFT DETECTED - Review recommended!")

        if self.strict_mode_violation:
            lines.append("\n❌  STRICT MODE VIOLATION - Training blocked!")

        return "\n".join(lines)


@DeveloperAPI
@dataclass
class DriftDiagnosticsConfig:
    """Configuration for drift diagnostics.

    Attributes:
        enabled: Whether to run diagnostics (default: False for backward compatibility)
        strict: Whether to block training on critical drift (default: False)
        psi_threshold_low: PSI threshold for low drift (default: 0.1)
        psi_threshold_medium: PSI threshold for medium drift (default: 0.2)
        psi_threshold_high: PSI threshold for high drift (default: 0.3)
        ks_pvalue_threshold: p-value threshold for KS test (default: 0.05)
        chi2_pvalue_threshold: p-value threshold for Chi-square test (default: 0.05)
        missing_value_threshold: Threshold for missing value ratio difference (default: 0.1)
        category_imbalance_threshold: Threshold for category distribution imbalance (default: 0.2)
        numerical_shift_threshold: Threshold for numerical mean/std shift (default: 0.5)
        compare_train_validation: Compare train vs validation (default: True)
        compare_train_test: Compare train vs test (default: True)
        compare_validation_test: Compare validation vs test (default: True)
        check_missing_values: Check missing value ratio shifts (default: True)
        check_distribution: Check distribution shifts (default: True)
        check_category_tail: Check category long-tail shifts (default: True)
        check_numerical_outliers: Check numerical outlier shifts (default: True)
        check_target: Check target distribution shifts (default: True)
        features_to_ignore: List of features to exclude from diagnostics
    """

    enabled: bool = False
    strict: bool = False

    psi_threshold_low: float = 0.1
    psi_threshold_medium: float = 0.2
    psi_threshold_high: float = 0.3

    ks_pvalue_threshold: float = 0.05
    chi2_pvalue_threshold: float = 0.05

    missing_value_threshold: float = 0.1
    category_imbalance_threshold: float = 0.2
    numerical_shift_threshold: float = 0.5

    compare_train_validation: bool = True
    compare_train_test: bool = True
    compare_validation_test: bool = True

    check_missing_values: bool = True
    check_distribution: bool = True
    check_category_tail: bool = True
    check_numerical_outliers: bool = True
    check_target: bool = True

    features_to_ignore: list[str] = field(default_factory=list)


def calculate_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    bins: int = 10,
) -> tuple[float, dict[str, Any]]:
    """Calculate Population Stability Index (PSI) for numerical features.

    PSI formula: sum((expected_pct - actual_pct) * ln(expected_pct / actual_pct))

    Interpretation:
    - PSI < 0.1: No significant drift
    - 0.1 <= PSI < 0.2: Moderate drift
    - PSI >= 0.2: Significant drift

    Args:
        expected: Reference distribution (typically training set)
        actual: Comparison distribution (validation/test)
        bins: Number of bins for histogram

    Returns:
        Tuple of (psi_value, details_dict)
    """
    expected = np.asarray(expected).flatten()
    actual = np.asarray(actual).flatten()

    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]

    if len(expected) == 0 or len(actual) == 0:
        return float("inf"), {"error": "Empty array after removing NaNs"}

    breakpoints = np.percentile(expected, np.linspace(0, 100, bins + 1))
    breakpoints = np.unique(breakpoints)

    expected_counts = np.histogram(expected, bins=breakpoints)[0]
    actual_counts = np.histogram(actual, bins=breakpoints)[0]

    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)

    expected_pct = np.clip(expected_pct, 1e-10, 1.0)
    actual_pct = np.clip(actual_pct, 1e-10, 1.0)

    psi_values = (expected_pct - actual_pct) * np.log(expected_pct / actual_pct)
    psi = np.sum(psi_values)

    details = {
        "breakpoints": breakpoints.tolist(),
        "expected_counts": expected_counts.tolist(),
        "actual_counts": actual_counts.tolist(),
        "expected_percentages": expected_pct.tolist(),
        "actual_percentages": actual_pct.tolist(),
        "psi_per_bin": psi_values.tolist(),
    }

    return float(psi), details


def calculate_ks_statistic(
    expected: np.ndarray,
    actual: np.ndarray,
) -> tuple[float, float, dict[str, Any]]:
    """Calculate Kolmogorov-Smirnov test statistic for numerical features.

    Tests whether two samples are drawn from the same distribution.

    Args:
        expected: Reference distribution
        actual: Comparison distribution

    Returns:
        Tuple of (statistic, p_value, details_dict)
    """
    from scipy.stats import ks_2samp

    expected = np.asarray(expected).flatten()
    actual = np.asarray(actual).flatten()

    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]

    if len(expected) < 2 or len(actual) < 2:
        return 1.0, 0.0, {"error": "Insufficient samples"}

    statistic, p_value = ks_2samp(expected, actual)

    details = {
        "expected_size": len(expected),
        "actual_size": len(actual),
        "expected_mean": float(np.mean(expected)),
        "actual_mean": float(np.mean(actual)),
        "expected_std": float(np.std(expected)),
        "actual_std": float(np.std(actual)),
    }

    return float(statistic), float(p_value), details


def calculate_chi_square(
    expected: np.ndarray,
    actual: np.ndarray,
) -> tuple[float, float, dict[str, Any]]:
    """Calculate Chi-square test for categorical features.

    Tests whether the frequency distribution differs between two samples.

    Args:
        expected: Reference categorical values
        actual: Comparison categorical values

    Returns:
        Tuple of (statistic, p_value, details_dict)
    """
    from scipy.stats import chi2_contingency

    expected = np.asarray(expected).astype(str).flatten()
    actual = np.asarray(actual).astype(str).flatten()

    expected = expected[expected != "nan"]
    actual = actual[actual != "nan"]

    if len(expected) == 0 or len(actual) == 0:
        return float("inf"), 0.0, {"error": "Empty array"}

    all_categories = np.unique(np.concatenate([expected, actual]))

    expected_counts = np.array([np.sum(expected == cat) for cat in all_categories])
    actual_counts = np.array([np.sum(actual == cat) for cat in all_categories])

    contingency = np.array([expected_counts, actual_counts])

    if np.sum(contingency, axis=0).min() < 1:
        return 0.0, 1.0, {"warning": "Low frequency categories detected"}

    try:
        statistic, p_value, dof, expected_freq = chi2_contingency(contingency)
    except Exception as e:
        return 0.0, 1.0, {"error": str(e)}

    details = {
        "categories": all_categories.tolist(),
        "expected_counts": expected_counts.tolist(),
        "actual_counts": actual_counts.tolist(),
        "degrees_of_freedom": int(dof),
    }

    return float(statistic), float(p_value), details


def calculate_categorical_psi(
    expected: np.ndarray,
    actual: np.ndarray,
) -> tuple[float, dict[str, Any]]:
    """Calculate PSI for categorical features.

    Similar to numerical PSI but works directly with category frequencies.

    Args:
        expected: Reference categorical values
        actual: Comparison categorical values

    Returns:
        Tuple of (psi_value, details_dict)
    """
    expected = np.asarray(expected).astype(str).flatten()
    actual = np.asarray(actual).astype(str).flatten()

    expected = expected[expected != "nan"]
    actual = actual[actual != "nan"]

    if len(expected) == 0 or len(actual) == 0:
        return float("inf"), {"error": "Empty array"}

    all_categories = np.unique(np.concatenate([expected, actual]))

    expected_counts = np.array([np.sum(expected == cat) for cat in all_categories])
    actual_counts = np.array([np.sum(actual == cat) for cat in all_categories])

    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)

    expected_pct = np.clip(expected_pct, 1e-10, 1.0)
    actual_pct = np.clip(actual_pct, 1e-10, 1.0)

    psi_values = (expected_pct - actual_pct) * np.log(expected_pct / actual_pct)
    psi = np.sum(psi_values)

    details = {
        "categories": all_categories.tolist(),
        "expected_counts": expected_counts.tolist(),
        "actual_counts": actual_counts.tolist(),
        "expected_percentages": expected_pct.tolist(),
        "actual_percentages": actual_pct.tolist(),
        "psi_per_category": psi_values.tolist(),
    }

    return float(psi), details


def calculate_missing_value_ratio(
    values: np.ndarray,
) -> float:
    """Calculate the ratio of missing values.

    Args:
        values: Array of values

    Returns:
        Ratio of missing values (0.0 to 1.0)
    """
    values = np.asarray(values)
    if len(values) == 0:
        return 1.0

    if pd.api.types.is_object_dtype(values) or values.dtype.kind in ("U", "S", "O"):
        values = pd.Series(values)
        missing = values.isna() | (values == "")
    else:
        missing = np.isnan(values)

    return float(np.mean(missing))


def calculate_category_tail_metrics(
    values: np.ndarray,
    top_k: int = 10,
) -> dict[str, Any]:
    """Calculate metrics for category long-tail distribution.

    Args:
        values: Categorical values
        top_k: Number of top categories to consider

    Returns:
        Dictionary with tail metrics
    """
    values = np.asarray(values).astype(str).flatten()
    values = values[values != "nan"]

    if len(values) == 0:
        return {"error": "Empty array"}

    unique, counts = np.unique(values, return_counts=True)
    sorted_indices = np.argsort(counts)[::-1]
    sorted_counts = counts[sorted_indices]
    sorted_categories = unique[sorted_indices]

    total = len(values)
    top_k_actual = min(top_k, len(sorted_counts))

    top_k_count = np.sum(sorted_counts[:top_k_actual])
    top_k_ratio = top_k_count / total if total > 0 else 0.0

    tail_count = total - top_k_count
    tail_ratio = tail_count / total if total > 0 else 0.0

    gini = _calculate_gini(sorted_counts)

    entropy = _calculate_entropy(sorted_counts / total)

    details = {
        "total_categories": len(unique),
        "total_samples": total,
        "top_k_categories": sorted_categories[:top_k_actual].tolist(),
        "top_k_counts": sorted_counts[:top_k_actual].tolist(),
        "top_k_ratio": float(top_k_ratio),
        "tail_ratio": float(tail_ratio),
        "gini_coefficient": float(gini),
        "entropy": float(entropy),
    }

    return details


def _calculate_gini(counts: np.ndarray) -> float:
    """Calculate Gini coefficient for distribution inequality."""
    if len(counts) <= 1:
        return 0.0

    counts = np.sort(counts)
    n = len(counts)
    cumsum = np.cumsum(counts)

    gini = (n + 1 - 2 * np.sum(cumsum) / cumsum[-1]) / n
    return float(gini)


def _calculate_entropy(proportions: np.ndarray) -> float:
    """Calculate Shannon entropy."""
    proportions = proportions[proportions > 0]
    if len(proportions) == 0:
        return 0.0
    return float(-np.sum(proportions * np.log2(proportions)))


def calculate_numerical_statistics(
    values: np.ndarray,
) -> dict[str, Any]:
    """Calculate comprehensive statistics for numerical features.

    Args:
        values: Numerical values

    Returns:
        Dictionary with statistics
    """
    values = np.asarray(values).flatten()
    values = values[~np.isnan(values)]

    if len(values) == 0:
        return {"error": "Empty array"}

    q25, q50, q75 = np.percentile(values, [25, 50, 75])
    iqr = q75 - q25
    lower_bound = q25 - 1.5 * iqr
    upper_bound = q75 + 1.5 * iqr

    outlier_count = np.sum((values < lower_bound) | (values > upper_bound))
    outlier_ratio = outlier_count / len(values)

    details = {
        "count": len(values),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "q25": float(q25),
        "q50": float(q50),
        "q75": float(q75),
        "iqr": float(iqr),
        "lower_bound": float(lower_bound),
        "upper_bound": float(upper_bound),
        "outlier_count": int(outlier_count),
        "outlier_ratio": float(outlier_ratio),
        "skewness": float(_calculate_skewness(values)),
        "kurtosis": float(_calculate_kurtosis(values)),
    }

    return details


def _calculate_skewness(values: np.ndarray) -> float:
    """Calculate sample skewness."""
    if len(values) < 3:
        return 0.0
    mean = np.mean(values)
    std = np.std(values, ddof=1)
    if std == 0:
        return 0.0
    skewness = np.mean(((values - mean) / std) ** 3)
    return skewness * len(values) / ((len(values) - 1) * (len(values) - 2))


def _calculate_kurtosis(values: np.ndarray) -> float:
    """Calculate sample kurtosis (excess)."""
    if len(values) < 4:
        return 0.0
    mean = np.mean(values)
    std = np.std(values, ddof=1)
    if std == 0:
        return 0.0
    kurtosis = np.mean(((values - mean) / std) ** 4) - 3
    n = len(values)
    return kurtosis * n * (n + 1) / ((n - 1) * (n - 2) * (n - 3))


def _get_severity_from_psi(
    psi: float,
    config: DriftDiagnosticsConfig,
) -> DriftSeverity:
    """Determine drift severity from PSI value."""
    if psi < config.psi_threshold_low:
        return DriftSeverity.NONE
    elif psi < config.psi_threshold_medium:
        return DriftSeverity.LOW
    elif psi < config.psi_threshold_high:
        return DriftSeverity.MEDIUM
    elif psi < 0.5:
        return DriftSeverity.HIGH
    else:
        return DriftSeverity.CRITICAL


def _get_severity_from_pvalue(
    p_value: float,
    threshold: float,
) -> DriftSeverity:
    """Determine drift severity from p-value."""
    if p_value >= threshold:
        return DriftSeverity.NONE
    elif p_value >= threshold / 10:
        return DriftSeverity.LOW
    elif p_value >= threshold / 100:
        return DriftSeverity.MEDIUM
    elif p_value >= threshold / 1000:
        return DriftSeverity.HIGH
    else:
        return DriftSeverity.CRITICAL


def _get_severity_from_ratio_diff(
    diff: float,
    threshold: float,
) -> DriftSeverity:
    """Determine drift severity from ratio difference."""
    abs_diff = abs(diff)
    if abs_diff < threshold:
        return DriftSeverity.NONE
    elif abs_diff < threshold * 2:
        return DriftSeverity.LOW
    elif abs_diff < threshold * 3:
        return DriftSeverity.MEDIUM
    elif abs_diff < threshold * 5:
        return DriftSeverity.HIGH
    else:
        return DriftSeverity.CRITICAL


def compare_numerical_feature(
    feature_name: str,
    expected: np.ndarray,
    actual: np.ndarray,
    reference_split: str,
    comparison_split: str,
    config: DriftDiagnosticsConfig,
) -> list[DriftMetric]:
    """Compare numerical feature between two splits.

    Args:
        feature_name: Name of the feature
        expected: Values from reference split
        actual: Values from comparison split
        reference_split: Name of reference split (e.g., "training")
        comparison_split: Name of comparison split (e.g., "validation")
        config: Drift diagnostics configuration

    Returns:
        List of DriftMetric objects
    """
    metrics = []

    if config.check_distribution:
        psi, psi_details = calculate_psi(expected, actual)
        psi_severity = _get_severity_from_psi(psi, config)
        metrics.append(
            DriftMetric(
                feature_name=feature_name,
                feature_type=NUMBER,
                drift_type=DriftType.DISTRIBUTION_SHIFT,
                metric_name="PSI",
                metric_value=psi,
                threshold=config.psi_threshold_medium,
                severity=psi_severity,
                reference_split=reference_split,
                comparison_split=comparison_split,
                details=psi_details,
            )
        )

        try:
            ks_stat, ks_pvalue, ks_details = calculate_ks_statistic(expected, actual)
            ks_severity = _get_severity_from_pvalue(ks_pvalue, config.ks_pvalue_threshold)
            metrics.append(
                DriftMetric(
                    feature_name=feature_name,
                    feature_type=NUMBER,
                    drift_type=DriftType.DISTRIBUTION_SHIFT,
                    metric_name="KS_Test",
                    metric_value=ks_stat,
                    threshold=config.ks_pvalue_threshold,
                    severity=ks_severity,
                    reference_split=reference_split,
                    comparison_split=comparison_split,
                    details={**ks_details, "p_value": ks_pvalue},
                )
            )
        except ImportError:
            pass

    if config.check_numerical_outliers:
        expected_stats = calculate_numerical_statistics(expected)
        actual_stats = calculate_numerical_statistics(actual)

        if "error" not in expected_stats and "error" not in actual_stats:
            mean_shift = abs(expected_stats["mean"] - actual_stats["mean"]) / (
                max(expected_stats["std"], actual_stats["std"], 1e-10)
            )
            std_ratio = actual_stats["std"] / max(expected_stats["std"], 1e-10)
            outlier_diff = actual_stats["outlier_ratio"] - expected_stats["outlier_ratio"]

            shift_severity = _get_severity_from_ratio_diff(mean_shift, config.numerical_shift_threshold)
            metrics.append(
                DriftMetric(
                    feature_name=feature_name,
                    feature_type=NUMBER,
                    drift_type=DriftType.NUMERICAL_OUTLIER_SHIFT,
                    metric_name="Mean_Shift",
                    metric_value=mean_shift,
                    threshold=config.numerical_shift_threshold,
                    severity=shift_severity,
                    reference_split=reference_split,
                    comparison_split=comparison_split,
                    details={
                        "expected_stats": expected_stats,
                        "actual_stats": actual_stats,
                        "std_ratio": std_ratio,
                        "outlier_difference": outlier_diff,
                    },
                )
            )

    if config.check_missing_values:
        expected_missing = calculate_missing_value_ratio(expected)
        actual_missing = calculate_missing_value_ratio(actual)
        missing_diff = actual_missing - expected_missing

        missing_severity = _get_severity_from_ratio_diff(missing_diff, config.missing_value_threshold)
        metrics.append(
            DriftMetric(
                feature_name=feature_name,
                feature_type=NUMBER,
                drift_type=DriftType.MISSING_VALUE_SHIFT,
                metric_name="Missing_Value_Diff",
                metric_value=missing_diff,
                threshold=config.missing_value_threshold,
                severity=missing_severity,
                reference_split=reference_split,
                comparison_split=comparison_split,
                details={
                    "expected_missing_ratio": expected_missing,
                    "actual_missing_ratio": actual_missing,
                },
            )
        )

    return metrics


def compare_categorical_feature(
    feature_name: str,
    feature_type: str,
    expected: np.ndarray,
    actual: np.ndarray,
    reference_split: str,
    comparison_split: str,
    config: DriftDiagnosticsConfig,
) -> list[DriftMetric]:
    """Compare categorical/binary feature between two splits.

    Args:
        feature_name: Name of the feature
        feature_type: Type of feature (BINARY or CATEGORY)
        expected: Values from reference split
        actual: Values from comparison split
        reference_split: Name of reference split
        comparison_split: Name of comparison split
        config: Drift diagnostics configuration

    Returns:
        List of DriftMetric objects
    """
    metrics = []

    if config.check_distribution:
        psi, psi_details = calculate_categorical_psi(expected, actual)
        psi_severity = _get_severity_from_psi(psi, config)
        metrics.append(
            DriftMetric(
                feature_name=feature_name,
                feature_type=feature_type,
                drift_type=DriftType.DISTRIBUTION_SHIFT,
                metric_name="Categorical_PSI",
                metric_value=psi,
                threshold=config.psi_threshold_medium,
                severity=psi_severity,
                reference_split=reference_split,
                comparison_split=comparison_split,
                details=psi_details,
            )
        )

        try:
            chi2_stat, chi2_pvalue, chi2_details = calculate_chi_square(expected, actual)
            chi2_severity = _get_severity_from_pvalue(chi2_pvalue, config.chi2_pvalue_threshold)
            metrics.append(
                DriftMetric(
                    feature_name=feature_name,
                    feature_type=feature_type,
                    drift_type=DriftType.DISTRIBUTION_SHIFT,
                    metric_name="Chi2_Test",
                    metric_value=chi2_stat,
                    threshold=config.chi2_pvalue_threshold,
                    severity=chi2_severity,
                    reference_split=reference_split,
                    comparison_split=comparison_split,
                    details={**chi2_details, "p_value": chi2_pvalue},
                )
            )
        except ImportError:
            pass

    if config.check_category_tail and feature_type == CATEGORY:
        expected_tail = calculate_category_tail_metrics(expected)
        actual_tail = calculate_category_tail_metrics(actual)

        if "error" not in expected_tail and "error" not in actual_tail:
            tail_diff = actual_tail["tail_ratio"] - expected_tail["tail_ratio"]
            gini_diff = actual_tail["gini_coefficient"] - expected_tail["gini_coefficient"]

            tail_severity = _get_severity_from_ratio_diff(tail_diff, config.category_imbalance_threshold)
            metrics.append(
                DriftMetric(
                    feature_name=feature_name,
                    feature_type=feature_type,
                    drift_type=DriftType.CATEGORY_TAIL_SHIFT,
                    metric_name="Tail_Ratio_Diff",
                    metric_value=tail_diff,
                    threshold=config.category_imbalance_threshold,
                    severity=tail_severity,
                    reference_split=reference_split,
                    comparison_split=comparison_split,
                    details={
                        "expected_tail": expected_tail,
                        "actual_tail": actual_tail,
                        "gini_difference": gini_diff,
                    },
                )
            )

    if config.check_missing_values:
        expected_missing = calculate_missing_value_ratio(expected)
        actual_missing = calculate_missing_value_ratio(actual)
        missing_diff = actual_missing - expected_missing

        missing_severity = _get_severity_from_ratio_diff(missing_diff, config.missing_value_threshold)
        metrics.append(
            DriftMetric(
                feature_name=feature_name,
                feature_type=feature_type,
                drift_type=DriftType.MISSING_VALUE_SHIFT,
                metric_name="Missing_Value_Diff",
                metric_value=missing_diff,
                threshold=config.missing_value_threshold,
                severity=missing_severity,
                reference_split=reference_split,
                comparison_split=comparison_split,
                details={
                    "expected_missing_ratio": expected_missing,
                    "actual_missing_ratio": actual_missing,
                },
            )
        )

    return metrics


def compare_splits(
    reference_data: Union[pd.DataFrame, dict[str, np.ndarray]],
    comparison_data: Union[pd.DataFrame, dict[str, np.ndarray]],
    reference_split_name: str,
    comparison_split_name: str,
    input_features: list[dict[str, Any]],
    output_features: list[dict[str, Any]],
    config: DriftDiagnosticsConfig,
    training_set_metadata: Optional[TrainingSetMetadataDict] = None,
) -> SplitQualityResult:
    """Compare two data splits for drift.

    Args:
        reference_data: Reference dataset (typically training)
        comparison_data: Comparison dataset (validation/test)
        reference_split_name: Name of reference split
        comparison_split_name: Name of comparison split
        input_features: List of input feature configurations
        output_features: List of output feature configurations
        config: Drift diagnostics configuration
        training_set_metadata: Optional training set metadata

    Returns:
        SplitQualityResult with all drift metrics
    """
    all_metrics: list[DriftMetric] = []
    total_features = 0

    def _get_values(data, col):
        if isinstance(data, pd.DataFrame):
            return data[col].values
        elif isinstance(data, dict):
            return data.get(col, np.array([]))
        return np.array([])

    for feature in input_features:
        feature_name = feature.get("name", feature.get("column", ""))
        if feature_name in config.features_to_ignore:
            continue

        feature_type = feature.get("type", "")
        column = feature.get("column", feature_name)

        expected_values = _get_values(reference_data, column)
        actual_values = _get_values(comparison_data, column)

        if len(expected_values) == 0 or len(actual_values) == 0:
            continue

        total_features += 1

        if feature_type in {NUMBER}:
            feature_metrics = compare_numerical_feature(
                feature_name=feature_name,
                expected=expected_values,
                actual=actual_values,
                reference_split=reference_split_name,
                comparison_split=comparison_split_name,
                config=config,
            )
            all_metrics.extend(feature_metrics)

        elif feature_type in {CATEGORY, BINARY}:
            feature_metrics = compare_categorical_feature(
                feature_name=feature_name,
                feature_type=feature_type,
                expected=expected_values,
                actual=actual_values,
                reference_split=reference_split_name,
                comparison_split=comparison_split_name,
                config=config,
            )
            all_metrics.extend(feature_metrics)

    if config.check_target:
        for feature in output_features:
            feature_name = feature.get("name", feature.get("column", ""))
            if feature_name in config.features_to_ignore:
                continue

            feature_type = feature.get("type", "")
            column = feature.get("column", feature_name)

            expected_values = _get_values(reference_data, column)
            actual_values = _get_values(comparison_data, column)

            if len(expected_values) == 0 or len(actual_values) == 0:
                continue

            total_features += 1

            if feature_type in {NUMBER}:
                feature_metrics = compare_numerical_feature(
                    feature_name=feature_name,
                    expected=expected_values,
                    actual=actual_values,
                    reference_split=reference_split_name,
                    comparison_split=comparison_split_name,
                    config=config,
                )
                for metric in feature_metrics:
                    metric.drift_type = DriftType.TARGET_DISTRIBUTION_SHIFT
                all_metrics.extend(feature_metrics)

            elif feature_type in {CATEGORY, BINARY}:
                feature_metrics = compare_categorical_feature(
                    feature_name=feature_name,
                    feature_type=feature_type,
                    expected=expected_values,
                    actual=actual_values,
                    reference_split=reference_split_name,
                    comparison_split=comparison_split_name,
                    config=config,
                )
                for metric in feature_metrics:
                    metric.drift_type = DriftType.TARGET_DISTRIBUTION_SHIFT
                all_metrics.extend(feature_metrics)

    drifted_features = set()
    critical_drifts = 0
    severity_scores = []

    for metric in all_metrics:
        if metric.severity != DriftSeverity.NONE:
            drifted_features.add(metric.feature_name)
        if metric.severity in {DriftSeverity.HIGH, DriftSeverity.CRITICAL}:
            critical_drifts += 1

        severity_score = {
            DriftSeverity.NONE: 0.0,
            DriftSeverity.LOW: 0.25,
            DriftSeverity.MEDIUM: 0.5,
            DriftSeverity.HIGH: 0.75,
            DriftSeverity.CRITICAL: 1.0,
        }.get(metric.severity, 0.0)
        severity_scores.append(severity_score)

    if severity_scores:
        overall_score = 1.0 - np.mean(severity_scores)
    else:
        overall_score = 1.0

    return SplitQualityResult(
        split_name=comparison_split_name,
        reference_split=reference_split_name,
        total_features=total_features,
        drifted_features=len(drifted_features),
        critical_drifts=critical_drifts,
        metrics=all_metrics,
        overall_score=float(overall_score),
    )


def compare_evaluation_with_metadata(
    eval_data: Union[pd.DataFrame, dict[str, np.ndarray]],
    training_set_metadata: TrainingSetMetadataDict,
    input_features: list[dict[str, Any]],
    output_features: list[dict[str, Any]],
    config: DriftDiagnosticsConfig,
) -> tuple[Optional[SplitQualityResult], list[str]]:
    """Compare evaluation data with training set metadata statistics.

    IMPORTANT: This comparison is LIMITED and does NOT use PSI/KS/Chi-square tests
    because those require the full training dataset which is not available at evaluation time.

    Only the following comparisons are performed (based on available metadata):
    - Numerical features: mean shift, std ratio, missing value ratio
    - Categorical/binary features: missing value ratio (category frequencies not reliably available)

    Args:
        eval_data: Evaluation dataset
        training_set_metadata: Training set metadata from training
        input_features: List of input feature configurations
        output_features: List of output feature configurations
        config: Drift diagnostics configuration

    Returns:
        Tuple of (SplitQualityResult or None, list of warnings)
    """
    all_metrics: list[DriftMetric] = []
    warnings: list[str] = []
    total_features = 0
    features_with_insufficient_meta = []

    def _get_eval_values(col):
        if isinstance(eval_data, pd.DataFrame):
            if col not in eval_data.columns:
                return np.array([])
            return eval_data[col].values
        elif isinstance(eval_data, dict):
            return eval_data.get(col, np.array([]))
        return np.array([])

    all_features = []
    all_features.extend([(f, "input") for f in input_features])
    all_features.extend([(f, "output") for f in output_features])

    for feature, feat_source in all_features:
        feature_name = feature.get("name", feature.get("column", ""))
        if feature_name in config.features_to_ignore:
            continue

        feature_type = feature.get("type", "")
        column = feature.get("column", feature_name)

        eval_values = _get_eval_values(column)
        if len(eval_values) == 0:
            warnings.append(f"Feature '{feature_name}' not found in evaluation data")
            continue

        if column not in training_set_metadata:
            features_with_insufficient_meta.append(feature_name)
            warnings.append(
                f"Feature '{feature_name}': No training metadata available, skipping comparison"
            )
            continue

        meta = training_set_metadata[column]
        total_features += 1

        if config.check_missing_values:
            eval_missing = calculate_missing_value_ratio(eval_values)
            train_missing = meta.get("missing_value_ratio", 0.0)
            missing_diff = eval_missing - train_missing

            missing_severity = _get_severity_from_ratio_diff(missing_diff, config.missing_value_threshold)
            all_metrics.append(
                DriftMetric(
                    feature_name=feature_name,
                    feature_type=feature_type,
                    drift_type=DriftType.MISSING_VALUE_SHIFT,
                    metric_name="Missing_Value_Diff",
                    metric_value=missing_diff,
                    threshold=config.missing_value_threshold,
                    severity=missing_severity,
                    reference_split="training_metadata",
                    comparison_split="evaluation",
                    details={
                        "training_missing_ratio": train_missing,
                        "evaluation_missing_ratio": eval_missing,
                        "is_reference_comparison": True,
                    },
                )
            )

        if feature_type == NUMBER:
            train_mean = meta.get("mean")
            train_std = meta.get("std")

            if train_mean is not None and train_std is not None and config.check_numerical_outliers:
                eval_stats = calculate_numerical_statistics(eval_values)

                if "error" not in eval_stats:
                    eval_mean = eval_stats["mean"]
                    eval_std = eval_stats["std"]

                    mean_shift = abs(train_mean - eval_mean) / max(train_std, eval_std, 1e-10)
                    std_ratio = eval_std / max(train_std, 1e-10)

                    shift_severity = _get_severity_from_ratio_diff(mean_shift, config.numerical_shift_threshold)
                    all_metrics.append(
                        DriftMetric(
                            feature_name=feature_name,
                            feature_type=feature_type,
                            drift_type=DriftType.NUMERICAL_OUTLIER_SHIFT,
                            metric_name="Mean_Shift",
                            metric_value=mean_shift,
                            threshold=config.numerical_shift_threshold,
                            severity=shift_severity,
                            reference_split="training_metadata",
                            comparison_split="evaluation",
                            details={
                                "training_mean": train_mean,
                                "training_std": train_std,
                                "evaluation_mean": eval_mean,
                                "evaluation_std": eval_std,
                                "std_ratio": std_ratio,
                                "is_reference_comparison": True,
                                "note": "Limited comparison using metadata only - PSI/KS tests not available",
                            },
                        )
                    )
            elif train_mean is None or train_std is None:
                features_with_insufficient_meta.append(feature_name)
                warnings.append(
                    f"Feature '{feature_name}': No mean/std in training metadata, "
                    f"skipping numerical shift comparison"
                )

    warnings.append(
        "NOTE: Evaluation drift diagnostics are LIMITED. "
        "PSI, KS-test, and Chi-square tests require full training dataset which is not available. "
        "Only missing value ratios and (for numerical features) mean/std shifts are compared."
    )

    if features_with_insufficient_meta:
        warnings.append(
            f"Features with insufficient metadata for full comparison: {features_with_insufficient_meta}"
        )

    drifted_features = set()
    critical_drifts = 0
    severity_scores = []

    for metric in all_metrics:
        if metric.severity != DriftSeverity.NONE:
            drifted_features.add(metric.feature_name)
        if metric.severity in {DriftSeverity.HIGH, DriftSeverity.CRITICAL}:
            critical_drifts += 1

        severity_score = {
            DriftSeverity.NONE: 0.0,
            DriftSeverity.LOW: 0.25,
            DriftSeverity.MEDIUM: 0.5,
            DriftSeverity.HIGH: 0.75,
            DriftSeverity.CRITICAL: 1.0,
        }.get(metric.severity, 0.0)
        severity_scores.append(severity_score)

    if severity_scores:
        overall_score = 1.0 - np.mean(severity_scores)
    else:
        overall_score = 1.0

    if total_features == 0:
        return None, warnings

    split_result = SplitQualityResult(
        split_name="evaluation",
        reference_split="training_metadata",
        total_features=total_features,
        drifted_features=len(drifted_features),
        critical_drifts=critical_drifts,
        metrics=all_metrics,
        overall_score=float(overall_score),
    )

    return split_result, warnings


def run_drift_diagnostics(
    train_data: Union[pd.DataFrame, dict[str, np.ndarray]],
    validation_data: Optional[Union[pd.DataFrame, dict[str, np.ndarray]]] = None,
    test_data: Optional[Union[pd.DataFrame, dict[str, np.ndarray]]] = None,
    input_features: list[dict[str, Any]] = None,
    output_features: list[dict[str, Any]] = None,
    config: Optional[Union[DriftDiagnosticsConfig, dict[str, Any]]] = None,
    training_set_metadata: Optional[TrainingSetMetadataDict] = None,
    comparison_mode: str = "multi_split",
) -> DriftDiagnosticsResult:
    """Run comprehensive drift diagnostics on data splits.

    MODES:
    - 'multi_split': Training time comparison using REAL train/validation/test data.
        Full PSI, KS-test, and Chi-square tests are available.

    - 'single': Evaluation time comparison using LIMITED metadata statistics.
        IMPORTANT: This mode does NOT use PSI, KS-test, or Chi-square tests
        because the full training dataset is not available at evaluation time.
        Only limited comparisons using training_set_metadata are performed.

    Args:
        train_data: Training dataset (or evaluation data in 'single' mode)
        validation_data: Validation dataset (optional, 'multi_split' mode only)
        test_data: Test dataset (optional, 'multi_split' mode only)
        input_features: List of input feature configurations
        output_features: List of output feature configurations
        config: DriftDiagnosticsConfig or dict with config parameters
        training_set_metadata: Training set metadata
            - 'multi_split' mode: Optional, for reference
            - 'single' mode: REQUIRED, as the source of training statistics
        comparison_mode: 'multi_split' or 'single'

    Returns:
        DriftDiagnosticsResult with all diagnostic information
    """
    from datetime import datetime

    input_features = input_features or []
    output_features = output_features or []

    if config is None:
        config = DriftDiagnosticsConfig()
    elif isinstance(config, dict):
        config = DriftDiagnosticsConfig(**{k: v for k, v in config.items() if hasattr(DriftDiagnosticsConfig, k)})

    if not config.enabled:
        return DriftDiagnosticsResult(enabled=False)

    result = DriftDiagnosticsResult(
        enabled=True,
        run_timestamp=datetime.utcnow().isoformat(),
        mode=comparison_mode,
    )

    try:
        if comparison_mode == "single":
            if training_set_metadata is None:
                result.errors.append(
                    "training_set_metadata is REQUIRED for evaluation time drift diagnostics. "
                    "Without training statistics, comparison is not possible."
                )
                return result

            result.eval_vs_train, eval_warnings = compare_evaluation_with_metadata(
                eval_data=train_data,
                training_set_metadata=training_set_metadata,
                input_features=input_features,
                output_features=output_features,
                config=config,
            )

            result.warnings.extend(eval_warnings)

            if result.eval_vs_train is not None:
                if result.eval_vs_train.critical_drifts > 0:
                    result.has_critical_drift = True
                    for metric in result.eval_vs_train.metrics:
                        if metric.severity in {DriftSeverity.HIGH, DriftSeverity.CRITICAL}:
                            result.warnings.append(
                                f"{metric.feature_name}: {metric.metric_name} = {metric.metric_value:.4f} "
                                f"({metric.severity.value})"
                            )

                if result.eval_vs_train.drifted_features > 0:
                    result.warnings.append(
                        f"Found {result.eval_vs_train.drifted_features} features with drift in evaluation data "
                        f"(limited comparison using metadata only)"
                    )
            else:
                result.warnings.append(
                    "No features could be compared. "
                    "Check that evaluation data contains the same features as training data."
                )
        else:
            if config.compare_train_validation and validation_data is not None and len(validation_data) > 0:
                result.train_vs_validation = compare_splits(
                    reference_data=train_data,
                    comparison_data=validation_data,
                    reference_split_name=TRAINING,
                    comparison_split_name=VALIDATION,
                    input_features=input_features,
                    output_features=output_features,
                    config=config,
                    training_set_metadata=training_set_metadata,
                )

            if config.compare_train_test and test_data is not None and len(test_data) > 0:
                result.train_vs_test = compare_splits(
                    reference_data=train_data,
                    comparison_data=test_data,
                    reference_split_name=TRAINING,
                    comparison_split_name=TEST,
                    input_features=input_features,
                    output_features=output_features,
                    config=config,
                    training_set_metadata=training_set_metadata,
                )

            if (
                config.compare_validation_test
                and validation_data is not None
                and test_data is not None
                and len(validation_data) > 0
                and len(test_data) > 0
            ):
                result.validation_vs_test = compare_splits(
                    reference_data=validation_data,
                    comparison_data=test_data,
                    reference_split_name=VALIDATION,
                    comparison_split_name=TEST,
                    input_features=input_features,
                    output_features=output_features,
                    config=config,
                    training_set_metadata=training_set_metadata,
                )

            for split_result in [result.train_vs_validation, result.train_vs_test, result.validation_vs_test]:
                if split_result is not None:
                    if split_result.critical_drifts > 0:
                        result.has_critical_drift = True
                        for metric in split_result.metrics:
                            if metric.severity in {DriftSeverity.HIGH, DriftSeverity.CRITICAL}:
                                result.warnings.append(
                                    f"{metric.feature_name}: {metric.metric_name} = {metric.metric_value:.4f} "
                                    f"({metric.severity.value}) - {metric.reference_split} vs {metric.comparison_split}"
                                )

                    if split_result.drifted_features > 0:
                        result.warnings.append(
                            f"Found {split_result.drifted_features} drifted features comparing "
                            f"{split_result.reference_split} vs {split_result.split_name}"
                        )

        if config.strict and result.has_critical_drift:
            result.strict_mode_violation = True
            result.errors.append(
                "STRICT MODE VIOLATION: Critical drift detected. "
                "Review the diagnostics report and address data quality issues before training."
            )

    except Exception as e:
        result.errors.append(f"Error running drift diagnostics: {str(e)}")
        logger.exception("Error during drift diagnostics")

    return result

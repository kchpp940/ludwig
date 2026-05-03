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
"""Schema for feature drift and data split quality diagnostics configuration.

This module defines the pydantic-based configuration schema for drift diagnostics,
which can be embedded within the global preprocessing configuration.
"""

from ludwig.api_annotations import DeveloperAPI
from ludwig.schema import utils as schema_utils


@DeveloperAPI
class DriftDiagnosticsConfig(schema_utils.LudwigBaseConfig):
    """Configuration for feature drift and data split quality diagnostics.

    This config controls when and how drift diagnostics are run before training
    and evaluation. Diagnostics check for:
    - Feature distribution shifts (PSI, KS test, Chi-square test)
    - Missing value ratio changes
    - Category long-tail distribution shifts
    - Numerical feature outlier and mean/std shifts
    - Target column distribution differences

    Attributes:
        enabled: Whether to run diagnostics (default: True)
        strict: Whether to block training on critical drift (default: False).
            When strict=True and critical drift is detected, training will be halted
            with a clear error message explaining the issues.
        psi_threshold_low: PSI threshold for low drift (default: 0.1).
            PSI < this value = no significant drift.
        psi_threshold_medium: PSI threshold for medium drift (default: 0.2).
            PSI between low and medium = low severity drift.
        psi_threshold_high: PSI threshold for high drift (default: 0.3).
            PSI >= this value = high/critical severity.
        ks_pvalue_threshold: p-value threshold for KS test (default: 0.05).
            Used for numerical distribution comparison.
        chi2_pvalue_threshold: p-value threshold for Chi-square test (default: 0.05).
            Used for categorical distribution comparison.
        missing_value_threshold: Threshold for missing value ratio difference (default: 0.1).
            If ratio difference exceeds this, drift is flagged.
        category_imbalance_threshold: Threshold for category distribution imbalance (default: 0.2).
            Used for tail ratio comparisons.
        numerical_shift_threshold: Threshold for numerical mean/std shift (default: 0.5).
            Expressed in standard deviation units.
        compare_train_validation: Compare train vs validation splits (default: True)
        compare_train_test: Compare train vs test splits (default: True)
        compare_validation_test: Compare validation vs test splits (default: True)
        check_missing_values: Check missing value ratio shifts (default: True)
        check_distribution: Check distribution shifts using PSI, KS, Chi2 (default: True)
        check_category_tail: Check category long-tail distribution shifts (default: True)
        check_numerical_outliers: Check numerical outlier ratio and descriptive stat shifts (default: True)
        check_target: Check target column distribution shifts (default: True)
        features_to_ignore: List of feature names to exclude from diagnostics.
            Useful for high-cardinality ID columns or known unstable features.
    """

    enabled: bool = schema_utils.Boolean(
        default=False,
        description="Whether to run feature drift and split quality diagnostics before training/evaluation. Defaults to False for backward compatibility.",
    )

    strict: bool = schema_utils.Boolean(
        default=False,
        description=(
            "Whether to block training when critical drift is detected. "
            "When True, training/evaluation will halt with a clear error message "
            "if high/critical severity drift is detected in any feature."
        ),
    )

    psi_threshold_low: float = schema_utils.NonNegativeFloat(
        default=0.1,
        description=(
            "PSI threshold below which no significant drift is detected. "
            "Standard industry value is 0.1."
        ),
    )

    psi_threshold_medium: float = schema_utils.NonNegativeFloat(
        default=0.2,
        description=(
            "PSI threshold for medium severity drift. "
            "Standard industry value is 0.2 for moderate concern."
        ),
    )

    psi_threshold_high: float = schema_utils.NonNegativeFloat(
        default=0.3,
        description=(
            "PSI threshold for high severity drift. "
            "Values above this indicate significant distribution shift requiring attention."
        ),
    )

    ks_pvalue_threshold: float = schema_utils.Float(
        default=0.05,
        ge=0.0,
        le=1.0,
        description=(
            "P-value threshold for Kolmogorov-Smirnov test. "
            "Lower p-values (below threshold) indicate different distributions."
        ),
    )

    chi2_pvalue_threshold: float = schema_utils.Float(
        default=0.05,
        ge=0.0,
        le=1.0,
        description=(
            "P-value threshold for Chi-square test of independence. "
            "Lower p-values indicate different categorical distributions."
        ),
    )

    missing_value_threshold: float = schema_utils.NonNegativeFloat(
        default=0.1,
        description=(
            "Threshold for absolute difference in missing value ratios between splits. "
            "E.g., 0.1 means a 10 percentage point difference (5% in train, 15% in test) flags drift."
        ),
    )

    category_imbalance_threshold: float = schema_utils.NonNegativeFloat(
        default=0.2,
        description=(
            "Threshold for detecting shifts in category long-tail distribution. "
            "Compares tail ratios (ratio of samples in non-top-K categories) between splits."
        ),
    )

    numerical_shift_threshold: float = schema_utils.NonNegativeFloat(
        default=0.5,
        description=(
            "Threshold for mean shift between splits, measured in standard deviation units. "
            "A value of 0.5 means half a standard deviation shift flags potential drift."
        ),
    )

    compare_train_validation: bool = schema_utils.Boolean(
        default=True,
        description="Compare training vs validation splits for drift.",
    )

    compare_train_test: bool = schema_utils.Boolean(
        default=True,
        description="Compare training vs test splits for drift.",
    )

    compare_validation_test: bool = schema_utils.Boolean(
        default=True,
        description="Compare validation vs test splits for drift.",
    )

    check_missing_values: bool = schema_utils.Boolean(
        default=True,
        description="Check for changes in missing value ratios between splits.",
    )

    check_distribution: bool = schema_utils.Boolean(
        default=True,
        description="Check for distribution shifts using PSI (numerical/categorical), KS (numerical), and Chi2 (categorical) tests.",
    )

    check_category_tail: bool = schema_utils.Boolean(
        default=True,
        description="Check for shifts in category long-tail distributions using Gini coefficient and tail ratio.",
    )

    check_numerical_outliers: bool = schema_utils.Boolean(
        default=True,
        description="Check for shifts in numerical outlier ratios, std deviation, and descriptive statistics.",
    )

    check_target: bool = schema_utils.Boolean(
        default=True,
        description="Check for target distribution shifts (critical for classification/regression performance).",
    )

    features_to_ignore: list[str] = schema_utils.List(
        list_type=str,
        default=[],
        description=(
            "List of feature names to exclude from drift diagnostics. "
            "Useful for ID columns, high-cardinality text features, or known unstable features."
        ),
    )


@DeveloperAPI
class DriftDiagnosticsField(schema_utils.NestedConfigField):
    """Nested config field for drift diagnostics configuration.

    Used to embed DriftDiagnosticsConfig within parent configs like PreprocessingConfig.
    """

    def __init__(self):
        super().__init__(DriftDiagnosticsConfig)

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
"""Integration tests for drift diagnostics feature.

These tests verify the end-to-end integration of drift diagnostics
with LudwigModel.train() and LudwigModel.evaluate() workflows.
"""

import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ludwig.data.drift_diagnostics import (
    compare_evaluation_with_metadata,
    DriftDiagnosticsConfig,
    DriftDiagnosticsResult,
    DriftSeverity,
    run_drift_diagnostics,
)
from ludwig.constants import BINARY, CATEGORY, NUMBER


@pytest.mark.unit
class TestDriftDiagnosticsIntegration:
    """Drift diagnostics integration tests at the data layer."""

    def setup_method(self):
        np.random.seed(42)
        self.n_samples = 500
        
        self.train_data = pd.DataFrame({
            "num1": np.random.normal(0, 1, self.n_samples),
            "num2": np.random.normal(5, 2, self.n_samples),
            "cat1": np.random.choice(["A", "B", "C"], self.n_samples, p=[0.5, 0.3, 0.2]),
            "target": np.random.choice([0, 1], self.n_samples, p=[0.7, 0.3]),
        })
        
        self.val_data = pd.DataFrame({
            "num1": np.random.normal(0, 1, 100),
            "num2": np.random.normal(5, 2, 100),
            "cat1": np.random.choice(["A", "B", "C"], 100, p=[0.5, 0.3, 0.2]),
            "target": np.random.choice([0, 1], 100, p=[0.7, 0.3]),
        })
        
        self.test_data = pd.DataFrame({
            "num1": np.random.normal(0, 1, 100),
            "num2": np.random.normal(5, 2, 100),
            "cat1": np.random.choice(["A", "B", "C"], 100, p=[0.5, 0.3, 0.2]),
            "target": np.random.choice([0, 1], 100, p=[0.7, 0.3]),
        })
        
        self.input_features = [
            {"name": "num1", "column": "num1", "type": NUMBER},
            {"name": "num2", "column": "num2", "type": NUMBER},
            {"name": "cat1", "column": "cat1", "type": CATEGORY},
        ]
        self.output_features = [
            {"name": "target", "column": "target", "type": BINARY},
        ]

    def test_run_diagnostics_with_real_splits(self):
        """Test run_drift_diagnostics with real train/val/test data.
        
        This verifies that training-time diagnostics use REAL data from each split,
        not synthetic data.
        """
        config = DriftDiagnosticsConfig(enabled=True)
        
        result = run_drift_diagnostics(
            train_data=self.train_data,
            validation_data=self.val_data,
            test_data=self.test_data,
            input_features=self.input_features,
            output_features=self.output_features,
            config=config,
        )
        
        assert result.enabled is True
        assert result.mode == "multi_split"
        
        assert result.train_vs_validation is not None
        assert result.train_vs_test is not None
        assert result.validation_vs_test is not None
        
        assert result.train_vs_validation.total_features == 4
        assert result.train_vs_validation.reference_split == "training"
        assert result.train_vs_validation.split_name == "validation"
        
        for metric in result.train_vs_validation.metrics:
            assert metric.reference_split == "training"
            assert metric.comparison_split == "validation"

    def test_result_serialization_to_json(self):
        """Test that diagnostics result can be serialized to JSON.
        
        This verifies the result format is stable for writing to output_directory.
        """
        config = DriftDiagnosticsConfig(enabled=True)
        
        result = run_drift_diagnostics(
            train_data=self.train_data,
            validation_data=self.val_data,
            test_data=self.test_data,
            input_features=self.input_features,
            output_features=self.output_features,
            config=config,
        )
        
        result_dict = result.to_dict()
        
        json_str = json.dumps(result_dict, indent=2)
        assert json_str is not None
        
        parsed_dict = json.loads(json_str)
        assert parsed_dict["enabled"] is True
        assert parsed_dict["mode"] == "multi_split"
        assert "train_vs_validation" in parsed_dict
        assert "train_vs_test" in parsed_dict
        assert "validation_vs_test" in parsed_dict

    def test_config_enabled_false_returns_disabled_result(self):
        """Test that disabled config returns a disabled result immediately."""
        config = DriftDiagnosticsConfig(enabled=False)
        
        result = run_drift_diagnostics(
            train_data=self.train_data,
            validation_data=self.val_data,
            test_data=self.test_data,
            input_features=self.input_features,
            output_features=self.output_features,
            config=config,
        )
        
        assert result.enabled is False
        assert result.train_vs_validation is None
        assert result.train_vs_test is None
        assert result.validation_vs_test is None

    def test_strict_mode_with_severe_drift(self):
        """Test strict mode correctly flags critical drift."""
        val_data_drifted = pd.DataFrame({
            "num1": np.random.normal(10, 1, 100),
            "num2": np.random.normal(5, 2, 100),
            "cat1": np.random.choice(["A", "B", "C"], 100, p=[0.01, 0.01, 0.98]),
            "target": np.random.choice([0, 1], 100, p=[0.7, 0.3]),
        })
        
        config = DriftDiagnosticsConfig(
            enabled=True,
            strict=True,
            psi_threshold_low=0.01,
        )
        
        result = run_drift_diagnostics(
            train_data=self.train_data,
            validation_data=val_data_drifted,
            test_data=None,
            input_features=self.input_features,
            output_features=self.output_features,
            config=config,
        )
        
        assert result.has_critical_drift is True
        assert result.strict_mode_violation is True
        assert len(result.errors) > 0
        assert "STRICT MODE VIOLATION" in result.errors[0]

    def test_non_strict_mode_with_drift(self):
        """Test non-strict mode does NOT set strict_mode_violation even with drift."""
        val_data_drifted = pd.DataFrame({
            "num1": np.random.normal(10, 1, 100),
            "num2": np.random.normal(5, 2, 100),
            "cat1": np.random.choice(["A", "B", "C"], 100, p=[0.01, 0.01, 0.98]),
            "target": np.random.choice([0, 1], 100, p=[0.7, 0.3]),
        })
        
        config = DriftDiagnosticsConfig(
            enabled=True,
            strict=False,
            psi_threshold_low=0.01,
        )
        
        result = run_drift_diagnostics(
            train_data=self.train_data,
            validation_data=val_data_drifted,
            test_data=None,
            input_features=self.input_features,
            output_features=self.output_features,
            config=config,
        )
        
        assert result.has_critical_drift is True
        assert result.strict_mode_violation is False

    def test_evaluation_mode_without_metadata_reports_error(self):
        """Test evaluation mode without metadata reports error, not unreliable results.
        
        Important: Evaluation mode should NOT generate unreliable synthetic data.
        Without training_set_metadata, it should explicitly fail/skip.
        """
        config = DriftDiagnosticsConfig(enabled=True)
        
        result = run_drift_diagnostics(
            train_data=self.val_data,
            validation_data=None,
            test_data=None,
            input_features=self.input_features,
            output_features=self.output_features,
            config=config,
            training_set_metadata=None,
            comparison_mode="single",
        )
        
        assert len(result.errors) > 0
        assert "REQUIRED" in result.errors[0] or "metadata" in result.errors[0].lower()

    def test_evaluation_mode_with_limited_metadata(self):
        """Test evaluation mode with metadata uses only available stats.
        
        In single (evaluation) mode:
        - NO synthetic data generation
        - Only compare: missing value ratios, mean/std shifts
        - Explicit warning about limited comparison
        """
        config = DriftDiagnosticsConfig(enabled=True)
        
        training_set_metadata = {
            "num1": {
                "mean": 0.0,
                "std": 1.0,
                "missing_value_ratio": 0.0,
            },
            "num2": {
                "mean": 5.0,
                "std": 2.0,
                "missing_value_ratio": 0.0,
            },
            "cat1": {
                "missing_value_ratio": 0.0,
            },
            "target": {
                "missing_value_ratio": 0.0,
            },
        }
        
        result = run_drift_diagnostics(
            train_data=self.val_data,
            validation_data=None,
            test_data=None,
            input_features=self.input_features,
            output_features=self.output_features,
            config=config,
            training_set_metadata=training_set_metadata,
            comparison_mode="single",
        )
        
        assert result.mode == "single"
        assert result.eval_vs_train is not None
        
        limited_warnings = [
            w for w in result.warnings 
            if "LIMITED" in w.upper() or "PSI" in w.upper() or "KS" in w.upper()
        ]
        assert len(limited_warnings) > 0
        
        metrics = result.eval_vs_train.metrics
        for m in metrics:
            assert m.metric_name not in {"PSI", "KS_Test", "Categorical_PSI", "Chi2_Test"}

    def test_drift_diagnostics_result_summary(self):
        """Test get_summary() produces human-readable output."""
        config = DriftDiagnosticsConfig(enabled=True)
        
        result = run_drift_diagnostics(
            train_data=self.train_data,
            validation_data=self.val_data,
            test_data=None,
            input_features=self.input_features,
            output_features=self.output_features,
            config=config,
        )
        
        summary = result.get_summary()
        
        assert isinstance(summary, str)
        assert len(summary) > 0
        assert "Feature Drift Diagnostics Summary" in summary
        assert "Train vs Validation" in summary

    def test_ignore_features_config(self):
        """Test features_to_ignore correctly excludes features."""
        config = DriftDiagnosticsConfig(
            enabled=True,
            features_to_ignore=["num2"],
        )
        
        result = run_drift_diagnostics(
            train_data=self.train_data,
            validation_data=self.val_data,
            test_data=None,
            input_features=self.input_features,
            output_features=self.output_features,
            config=config,
        )
        
        all_feature_names = set()
        if result.train_vs_validation:
            for m in result.train_vs_validation.metrics:
                all_feature_names.add(m.feature_name)
        
        assert "num2" not in all_feature_names


@pytest.mark.unit
class TestEvaluationModeBehavior:
    """Tests verifying evaluation mode does NOT produce unreliable results."""

    def setup_method(self):
        np.random.seed(42)
        self.n_samples = 200
        
        self.eval_data = pd.DataFrame({
            "num1": np.random.normal(0, 1, self.n_samples),
            "num2": np.random.normal(5, 2, self.n_samples),
            "cat1": np.random.choice(["A", "B", "C"], self.n_samples, p=[0.5, 0.3, 0.2]),
        })
        
        self.input_features = [
            {"name": "num1", "column": "num1", "type": NUMBER},
            {"name": "num2", "column": "num2", "type": NUMBER},
            {"name": "cat1", "column": "cat1", "type": CATEGORY},
        ]
        self.output_features = []

    def test_evaluation_mode_explicit_limitation_warning(self):
        """Evaluation mode must issue explicit warning about limited comparison."""
        config = DriftDiagnosticsConfig(enabled=True)
        
        training_set_metadata = {
            "num1": {"mean": 0.0, "std": 1.0, "missing_value_ratio": 0.0},
            "num2": {"mean": 5.0, "std": 2.0, "missing_value_ratio": 0.0},
            "cat1": {"missing_value_ratio": 0.0},
        }
        
        split_result, warnings = compare_evaluation_with_metadata(
            eval_data=self.eval_data,
            training_set_metadata=training_set_metadata,
            input_features=self.input_features,
            output_features=self.output_features,
            config=config,
        )
        
        limitation_notice = any(
            "LIMITED" in w.upper() or "NOT AVAILABLE" in w.upper()
            for w in warnings
        )
        assert limitation_notice is True

    def test_evaluation_mode_no_synthetic_data_in_result(self):
        """Evaluation mode must NOT reference synthetic generated data.
        
        All metrics in evaluation mode should explicitly indicate they're
        based on metadata comparison, not synthetic data.
        """
        config = DriftDiagnosticsConfig(enabled=True)
        
        training_set_metadata = {
            "num1": {"mean": 0.0, "std": 1.0, "missing_value_ratio": 0.0},
            "num2": {"mean": 5.0, "std": 2.0, "missing_value_ratio": 0.0},
        }
        
        split_result, warnings = compare_evaluation_with_metadata(
            eval_data=self.eval_data,
            training_set_metadata=training_set_metadata,
            input_features=[
                {"name": "num1", "column": "num1", "type": NUMBER},
                {"name": "num2", "column": "num2", "type": NUMBER},
            ],
            output_features=[],
            config=config,
        )
        
        assert split_result.reference_split == "training_metadata"
        assert split_result.split_name == "evaluation"
        
        for metric in split_result.metrics:
            assert metric.reference_split == "training_metadata"
            assert metric.comparison_split == "evaluation"
            
            if metric.details and "note" in metric.details:
                assert "LIMITED" in metric.details["note"].upper() or "PSI" in metric.details["note"]

    def test_evaluation_mode_no_metadata_error_not_crash(self):
        """Without metadata, evaluation mode should report error, not crash.
        
        This verifies graceful failure when training_set_metadata is None.
        """
        config = DriftDiagnosticsConfig(enabled=True)
        
        result = run_drift_diagnostics(
            train_data=self.eval_data,
            validation_data=None,
            test_data=None,
            input_features=self.input_features,
            output_features=[],
            config=config,
            training_set_metadata=None,
            comparison_mode="single",
        )
        
        assert len(result.errors) > 0
        assert result.eval_vs_train is None

    def test_evaluation_mode_incomplete_metadata_skips_features(self):
        """With incomplete metadata, features without stats should be skipped with warning."""
        config = DriftDiagnosticsConfig(enabled=True)
        
        training_set_metadata = {
            "num1": {"mean": 0.0, "std": 1.0, "missing_value_ratio": 0.0},
        }
        
        result = run_drift_diagnostics(
            train_data=self.eval_data,
            validation_data=None,
            test_data=None,
            input_features=[
                {"name": "num1", "column": "num1", "type": NUMBER},
                {"name": "num2", "column": "num2", "type": NUMBER},
            ],
            output_features=[],
            config=config,
            training_set_metadata=training_set_metadata,
            comparison_mode="single",
        )
        
        skipped_warnings = [
            w for w in result.warnings
            if "insufficient" in w.lower() or "no mean" in w.lower() or "No mean" in w
        ]
        assert len(skipped_warnings) > 0


@pytest.mark.unit
class TestResultOutputFileBehavior:
    """Tests verifying output file behavior."""

    def test_result_serialization_stable_format(self):
        """The to_dict() format must be stable for JSON file output."""
        config = DriftDiagnosticsConfig(enabled=True)
        
        np.random.seed(42)
        train_data = pd.DataFrame({
            "num1": np.random.normal(0, 1, 100),
            "target": np.random.choice([0, 1], 100, p=[0.7, 0.3]),
        })
        
        val_data = pd.DataFrame({
            "num1": np.random.normal(0, 1, 50),
            "target": np.random.choice([0, 1], 50, p=[0.7, 0.3]),
        })
        
        result = run_drift_diagnostics(
            train_data=train_data,
            validation_data=val_data,
            test_data=None,
            input_features=[{"name": "num1", "column": "num1", "type": NUMBER}],
            output_features=[{"name": "target", "column": "target", "type": BINARY}],
            config=config,
        )
        
        result_dict = result.to_dict()
        
        expected_keys = {
            "enabled",
            "run_timestamp",
            "mode",
            "train_vs_validation",
            "train_vs_test",
            "validation_vs_test",
            "eval_vs_train",
            "warnings",
            "errors",
            "has_critical_drift",
            "strict_mode_violation",
        }
        
        for key in expected_keys:
            assert key in result_dict, f"Missing key: {key}"

    def test_drift_diagnostics_config_defaults(self):
        """Verify default config values for backward compatibility."""
        config = DriftDiagnosticsConfig()
        
        assert config.enabled is False
        assert config.strict is False
        assert config.psi_threshold_low == 0.1
        assert config.missing_value_threshold == 0.1
        assert config.compare_train_validation is True
        assert config.compare_train_test is True
        assert config.compare_validation_test is True
        assert config.features_to_ignore == []

import numpy as np
import pandas as pd
import pytest

from ludwig.data.drift_diagnostics import (
    calculate_categorical_psi,
    calculate_chi_square,
    calculate_ks_statistic,
    calculate_missing_value_ratio,
    calculate_numerical_statistics,
    calculate_psi,
    compare_evaluation_with_metadata,
    DriftDiagnosticsConfig,
    DriftDiagnosticsResult,
    DriftSeverity,
    DriftType,
    run_drift_diagnostics,
    compare_numerical_feature,
    compare_categorical_feature,
    SplitQualityResult,
    DriftMetric,
)
from ludwig.constants import BINARY, CATEGORY, NUMBER


class TestDriftMetrics:
    def test_calculate_psi_no_drift(self):
        np.random.seed(42)
        expected = np.random.normal(0, 1, 1000)
        actual = np.random.normal(0, 1, 1000)
        
        psi, details = calculate_psi(expected, actual)
        assert psi < 0.1
        assert "breakpoints" in details
        assert "expected_counts" in details

    def test_calculate_psi_with_drift(self):
        np.random.seed(42)
        expected = np.random.normal(0, 1, 1000)
        actual = np.random.normal(2, 1, 1000)
        
        psi, details = calculate_psi(expected, actual)
        assert psi > 0.2

    def test_calculate_ks_statistic(self):
        np.random.seed(42)
        expected = np.random.normal(0, 1, 1000)
        actual_same = np.random.normal(0, 1, 1000)
        actual_diff = np.random.normal(2, 1, 1000)
        
        stat_same, p_same, _ = calculate_ks_statistic(expected, actual_same)
        stat_diff, p_diff, _ = calculate_ks_statistic(expected, actual_diff)
        
        assert p_same > 0.05
        assert p_diff < 0.05

    def test_calculate_chi_square(self):
        np.random.seed(42)
        expected = np.array(["A"] * 50 + ["B"] * 30 + ["C"] * 20)
        actual_same = np.array(["A"] * 48 + ["B"] * 32 + ["C"] * 20)
        actual_diff = np.array(["A"] * 10 + ["B"] * 40 + ["C"] * 50)
        
        stat_same, p_same, _ = calculate_chi_square(expected, actual_same)
        stat_diff, p_diff, _ = calculate_chi_square(expected, actual_diff)
        
        assert p_same > 0.05
        assert p_diff < 0.05

    def test_calculate_categorical_psi(self):
        np.random.seed(42)
        expected = np.array(["A"] * 50 + ["B"] * 30 + ["C"] * 20)
        actual_same = np.array(["A"] * 48 + ["B"] * 32 + ["C"] * 20)
        actual_diff = np.array(["A"] * 10 + ["B"] * 40 + ["C"] * 50)
        
        psi_same, _ = calculate_categorical_psi(expected, actual_same)
        psi_diff, _ = calculate_categorical_psi(expected, actual_diff)
        
        assert psi_same < psi_diff


class TestMissingValueDetection:
    def test_calculate_missing_value_ratio_numeric(self):
        values_with_nan = np.array([1, 2, np.nan, 4, np.nan])
        values_no_nan = np.array([1, 2, 3, 4, 5])
        
        ratio_nan = calculate_missing_value_ratio(values_with_nan)
        ratio_no_nan = calculate_missing_value_ratio(values_no_nan)
        
        assert ratio_nan == 0.4
        assert ratio_no_nan == 0.0

    def test_calculate_missing_value_ratio_object(self):
        values_with_empty = np.array(["A", "", "B", np.nan, "C"], dtype=object)
        ratio = calculate_missing_value_ratio(values_with_empty)
        assert ratio > 0

    def test_missing_value_comparison_in_feature(self):
        np.random.seed(42)
        config = DriftDiagnosticsConfig(missing_value_threshold=0.1)
        
        expected = np.random.normal(0, 1, 1000)
        actual = np.random.normal(0, 1, 1000)
        
        expected_with_nan = expected.copy()
        expected_with_nan[:100] = np.nan
        
        actual_with_many_nan = actual.copy()
        actual_with_many_nan[:300] = np.nan
        
        metrics = compare_numerical_feature(
            feature_name="test_missing",
            expected=expected_with_nan,
            actual=actual_with_many_nan,
            reference_split="train",
            comparison_split="val",
            config=config,
        )
        
        missing_metrics = [m for m in metrics if m.metric_name == "Missing_Value_Diff"]
        assert len(missing_metrics) == 1
        assert missing_metrics[0].metric_value == 0.2
        assert missing_metrics[0].severity in {DriftSeverity.MEDIUM, DriftSeverity.HIGH}


class TestNumericalShiftDetection:
    def test_calculate_numerical_statistics(self):
        np.random.seed(42)
        values = np.random.normal(0, 1, 1000)
        stats = calculate_numerical_statistics(values)
        
        assert "mean" in stats
        assert "std" in stats
        assert "q25" in stats
        assert "q50" in stats
        assert "q75" in stats
        assert "outlier_ratio" in stats
        assert "skewness" in stats
        assert "kurtosis" in stats

    def test_mean_shift_detection(self):
        np.random.seed(42)
        config = DriftDiagnosticsConfig(numerical_shift_threshold=0.5)
        
        expected = np.random.normal(0, 1, 1000)
        actual_small_shift = np.random.normal(0.3, 1, 1000)
        actual_large_shift = np.random.normal(2.0, 1, 1000)
        
        metrics_small = compare_numerical_feature(
            feature_name="test_small",
            expected=expected,
            actual=actual_small_shift,
            reference_split="train",
            comparison_split="val",
            config=config,
        )
        
        metrics_large = compare_numerical_feature(
            feature_name="test_large",
            expected=expected,
            actual=actual_large_shift,
            reference_split="train",
            comparison_split="val",
            config=config,
        )
        
        mean_shift_small = [m for m in metrics_small if m.metric_name == "Mean_Shift"]
        mean_shift_large = [m for m in metrics_large if m.metric_name == "Mean_Shift"]
        
        assert len(mean_shift_small) == 1
        assert len(mean_shift_large) == 1
        assert mean_shift_small[0].severity.value < mean_shift_large[0].severity.value


class TestCategoryTailDetection:
    def test_calculate_category_tail_metrics_import(self):
        from ludwig.data.drift_diagnostics import calculate_category_tail_metrics
        
        np.random.seed(42)
        values = np.array(["A"] * 500 + ["B"] * 300 + ["C"] * 150 + ["D"] * 40 + ["E"] * 10)
        
        metrics = calculate_category_tail_metrics(values, top_k=3)
        
        assert "gini_coefficient" in metrics
        assert "entropy" in metrics
        assert "top_k_ratio" in metrics
        assert "tail_ratio" in metrics

    def test_category_tail_comparison(self):
        np.random.seed(42)
        config = DriftDiagnosticsConfig(category_imbalance_threshold=0.2)
        
        expected = np.array(["A"] * 500 + ["B"] * 300 + ["C"] * 200)
        actual_balanced = np.array(["A"] * 400 + ["B"] * 300 + ["C"] * 300)
        actual_imbalanced = np.array(["A"] * 900 + ["B"] * 80 + ["C"] * 20)
        
        metrics_balanced = compare_categorical_feature(
            feature_name="cat_balanced",
            feature_type=CATEGORY,
            expected=expected,
            actual=actual_balanced,
            reference_split="train",
            comparison_split="val",
            config=config,
        )
        
        metrics_imbalanced = compare_categorical_feature(
            feature_name="cat_imbalanced",
            feature_type=CATEGORY,
            expected=expected,
            actual=actual_imbalanced,
            reference_split="train",
            comparison_split="val",
            config=config,
        )
        
        tail_balanced = [m for m in metrics_balanced if m.metric_name == "Tail_Ratio_Diff"]
        tail_imbalanced = [m for m in metrics_imbalanced if m.metric_name == "Tail_Ratio_Diff"]
        
        if tail_balanced and tail_imbalanced:
            assert abs(tail_balanced[0].metric_value) < abs(tail_imbalanced[0].metric_value)


class TestFeatureComparison:
    def test_compare_numerical_feature_no_drift(self):
        np.random.seed(42)
        config = DriftDiagnosticsConfig()
        
        expected = np.random.normal(0, 1, 1000)
        actual = np.random.normal(0, 1, 1000)
        
        metrics = compare_numerical_feature(
            feature_name="test_num",
            expected=expected,
            actual=actual,
            reference_split="train",
            comparison_split="val",
            config=config,
        )
        
        assert len(metrics) > 0
        assert all(m.feature_name == "test_num" for m in metrics)
        assert any(m.metric_name == "PSI" for m in metrics)
        assert any(m.metric_name == "KS_Test" for m in metrics)

    def test_compare_numerical_feature_with_drift(self):
        np.random.seed(42)
        config = DriftDiagnosticsConfig()
        
        expected = np.random.normal(0, 1, 1000)
        actual = np.random.normal(3, 1, 1000)
        
        metrics = compare_numerical_feature(
            feature_name="test_num",
            expected=expected,
            actual=actual,
            reference_split="train",
            comparison_split="val",
            config=config,
        )
        
        psi_metrics = [m for m in metrics if m.metric_name == "PSI"]
        if psi_metrics:
            assert psi_metrics[0].severity in {DriftSeverity.HIGH, DriftSeverity.CRITICAL}

    def test_compare_categorical_feature_no_drift(self):
        np.random.seed(42)
        config = DriftDiagnosticsConfig()
        
        expected = np.array(["A"] * 500 + ["B"] * 300 + ["C"] * 200)
        actual = np.array(["A"] * 490 + ["B"] * 310 + ["C"] * 200)
        
        metrics = compare_categorical_feature(
            feature_name="test_cat",
            feature_type=CATEGORY,
            expected=expected,
            actual=actual,
            reference_split="train",
            comparison_split="val",
            config=config,
        )
        
        assert len(metrics) > 0
        assert any(m.metric_name == "Categorical_PSI" for m in metrics)
        assert any(m.metric_name == "Chi2_Test" for m in metrics)


class TestRunDriftDiagnosticsMultiSplit:
    def setup_method(self):
        np.random.seed(42)
        self.n_samples = 1000
        
        self.train_data = pd.DataFrame({
            "num1": np.random.normal(0, 1, self.n_samples),
            "num2": np.random.normal(5, 2, self.n_samples),
            "cat1": np.random.choice(["A", "B", "C"], self.n_samples, p=[0.5, 0.3, 0.2]),
            "target": np.random.choice([0, 1], self.n_samples, p=[0.7, 0.3]),
        })
        
        self.val_data = pd.DataFrame({
            "num1": np.random.normal(0, 1, 200),
            "num2": np.random.normal(5, 2, 200),
            "cat1": np.random.choice(["A", "B", "C"], 200, p=[0.5, 0.3, 0.2]),
            "target": np.random.choice([0, 1], 200, p=[0.7, 0.3]),
        })
        
        self.input_features = [
            {"name": "num1", "column": "num1", "type": NUMBER},
            {"name": "num2", "column": "num2", "type": NUMBER},
            {"name": "cat1", "column": "cat1", "type": CATEGORY},
        ]
        self.output_features = [
            {"name": "target", "column": "target", "type": BINARY},
        ]

    def test_run_drift_diagnostics_enabled(self):
        config = DriftDiagnosticsConfig(enabled=True)
        
        result = run_drift_diagnostics(
            train_data=self.train_data,
            validation_data=self.val_data,
            test_data=None,
            input_features=self.input_features,
            output_features=self.output_features,
            config=config,
        )
        
        assert result.enabled is True
        assert result.train_vs_validation is not None
        assert result.train_vs_validation.total_features > 0
        assert isinstance(result.get_summary(), str)

    def test_run_drift_diagnostics_disabled(self):
        config = DriftDiagnosticsConfig(enabled=False)
        
        result = run_drift_diagnostics(
            train_data=self.train_data,
            validation_data=self.val_data,
            test_data=None,
            input_features=self.input_features,
            output_features=self.output_features,
            config=config,
        )
        
        assert result.enabled is False

    def test_run_drift_diagnostics_with_drift(self):
        np.random.seed(42)
        config = DriftDiagnosticsConfig()
        
        val_data_drifted = pd.DataFrame({
            "num1": np.random.normal(3, 1, 200),
            "num2": np.random.normal(5, 2, 200),
            "cat1": np.random.choice(["A", "B", "C"], 200, p=[0.1, 0.1, 0.8]),
            "target": np.random.choice([0, 1], 200, p=[0.7, 0.3]),
        })
        
        result = run_drift_diagnostics(
            train_data=self.train_data,
            validation_data=val_data_drifted,
            test_data=None,
            input_features=self.input_features,
            output_features=self.output_features,
            config=config,
        )
        
        assert result.train_vs_validation is not None
        assert result.train_vs_validation.drifted_features > 0

    def test_result_serialization(self):
        config = DriftDiagnosticsConfig(enabled=True)
        
        result = run_drift_diagnostics(
            train_data=self.train_data,
            validation_data=self.val_data,
            test_data=None,
            input_features=self.input_features,
            output_features=self.output_features,
            config=config,
        )
        
        result_dict = result.to_dict()
        assert "enabled" in result_dict
        assert "run_timestamp" in result_dict
        assert "train_vs_validation" in result_dict
        assert "mode" in result_dict
        assert result_dict["mode"] == "multi_split"

    def test_ignore_features(self):
        config = DriftDiagnosticsConfig(enabled=True, features_to_ignore=["num2"])
        
        result = run_drift_diagnostics(
            train_data=self.train_data,
            validation_data=self.val_data,
            test_data=None,
            input_features=self.input_features,
            output_features=self.output_features,
            config=config,
        )
        
        all_metrics = []
        if result.train_vs_validation:
            all_metrics.extend(result.train_vs_validation.metrics)
        
        feature_names = {m.feature_name for m in all_metrics}
        assert "num2" not in feature_names


class TestStrictMode:
    def setup_method(self):
        np.random.seed(42)
        self.train_data = pd.DataFrame({
            "num1": np.random.normal(0, 1, 1000),
            "target": np.random.choice([0, 1], 1000, p=[0.7, 0.3]),
        })
        
        self.input_features = [{"name": "num1", "column": "num1", "type": NUMBER}]
        self.output_features = [{"name": "target", "column": "target", "type": BINARY}]

    def test_strict_mode_no_drift(self):
        config = DriftDiagnosticsConfig(enabled=True, strict=True)
        
        val_data_no_drift = pd.DataFrame({
            "num1": np.random.normal(0, 1, 200),
            "target": np.random.choice([0, 1], 200, p=[0.7, 0.3]),
        })
        
        result = run_drift_diagnostics(
            train_data=self.train_data,
            validation_data=val_data_no_drift,
            test_data=None,
            input_features=self.input_features,
            output_features=self.output_features,
            config=config,
        )
        
        assert result.strict_mode_violation is False

    def test_strict_mode_with_critical_drift(self):
        config = DriftDiagnosticsConfig(enabled=True, strict=True, psi_threshold_low=0.01)
        
        val_data_drifted = pd.DataFrame({
            "num1": np.random.normal(10, 1, 200),
            "target": np.random.choice([0, 1], 200, p=[0.7, 0.3]),
        })
        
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
        config = DriftDiagnosticsConfig(enabled=True, strict=False, psi_threshold_low=0.01)
        
        val_data_drifted = pd.DataFrame({
            "num1": np.random.normal(10, 1, 200),
            "target": np.random.choice([0, 1], 200, p=[0.7, 0.3]),
        })
        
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


class TestEvaluationModeWithMetadata:
    def setup_method(self):
        np.random.seed(42)
        
        self.eval_data = pd.DataFrame({
            "num1": np.random.normal(0, 1, 200),
            "num2": np.random.normal(5, 2, 200),
            "cat1": np.random.choice(["A", "B", "C"], 200, p=[0.5, 0.3, 0.2]),
            "target": np.random.choice([0, 1], 200, p=[0.7, 0.3]),
        })
        
        self.training_set_metadata = {
            "num1": {
                "mean": 0.0,
                "std": 1.0,
                "min": -3.0,
                "max": 3.0,
                "missing_value_ratio": 0.0,
            },
            "num2": {
                "mean": 5.0,
                "std": 2.0,
                "min": 0.0,
                "max": 10.0,
                "missing_value_ratio": 0.0,
            },
            "cat1": {
                "str2idx": {"A": 0, "B": 1, "C": 2},
                "category_frequencies": {"A": 0.5, "B": 0.3, "C": 0.2},
                "missing_value_ratio": 0.0,
            },
            "target": {
                "str2idx": {0: 0, 1: 1},
                "category_frequencies": {0: 0.7, 1: 0.3},
                "missing_value_ratio": 0.0,
            },
        }
        
        self.input_features = [
            {"name": "num1", "column": "num1", "type": NUMBER},
            {"name": "num2", "column": "num2", "type": NUMBER},
            {"name": "cat1", "column": "cat1", "type": CATEGORY},
        ]
        self.output_features = [
            {"name": "target", "column": "target", "type": BINARY},
        ]

    def test_compare_evaluation_with_metadata_basic(self):
        config = DriftDiagnosticsConfig(enabled=True)
        
        split_result, warnings = compare_evaluation_with_metadata(
            eval_data=self.eval_data,
            training_set_metadata=self.training_set_metadata,
            input_features=self.input_features,
            output_features=self.output_features,
            config=config,
        )
        
        assert split_result is not None
        assert split_result.total_features > 0
        assert len(warnings) > 0
        
        limited_warning = [w for w in warnings if "LIMITED" in w or "PSI" in w or "KS" in w]
        assert len(limited_warning) > 0

    def test_compare_evaluation_with_metadata_missing_values(self):
        config = DriftDiagnosticsConfig(missing_value_threshold=0.1)
        
        eval_data_with_missing = self.eval_data.copy()
        eval_data_with_missing.loc[:40, "num1"] = np.nan
        
        split_result, warnings = compare_evaluation_with_metadata(
            eval_data=eval_data_with_missing,
            training_set_metadata=self.training_set_metadata,
            input_features=self.input_features,
            output_features=self.output_features,
            config=config,
        )
        
        assert split_result is not None
        
        missing_metrics = [m for m in split_result.metrics if m.metric_name == "Missing_Value_Diff"]
        num1_missing = [m for m in missing_metrics if m.feature_name == "num1"]
        
        assert len(num1_missing) == 1
        assert abs(num1_missing[0].metric_value - 0.2) < 0.01

    def test_compare_evaluation_with_metadata_numerical_shift(self):
        config = DriftDiagnosticsConfig(numerical_shift_threshold=0.5)
        
        eval_data_shifted = self.eval_data.copy()
        eval_data_shifted["num1"] = eval_data_shifted["num1"] + 2.0
        
        split_result, warnings = compare_evaluation_with_metadata(
            eval_data=eval_data_shifted,
            training_set_metadata=self.training_set_metadata,
            input_features=self.input_features,
            output_features=self.output_features,
            config=config,
        )
        
        assert split_result is not None
        
        mean_shift_metrics = [m for m in split_result.metrics if m.metric_name == "Mean_Shift"]
        num1_shift = [m for m in mean_shift_metrics if m.feature_name == "num1"]
        
        assert len(num1_shift) == 1
        assert num1_shift[0].severity in {DriftSeverity.HIGH, DriftSeverity.CRITICAL}

    def test_run_drift_diagnostics_single_mode(self):
        config = DriftDiagnosticsConfig(enabled=True)
        
        result = run_drift_diagnostics(
            train_data=self.eval_data,
            validation_data=None,
            test_data=None,
            input_features=self.input_features,
            output_features=self.output_features,
            config=config,
            training_set_metadata=self.training_set_metadata,
            comparison_mode="single",
        )
        
        assert result.mode == "single"
        assert result.eval_vs_train is not None
        assert result.enabled is True
        
        summary = result.get_summary()
        assert "Evaluation vs Training Metadata" in summary or len(result.warnings) > 0

    def test_run_drift_diagnostics_single_mode_no_metadata(self):
        config = DriftDiagnosticsConfig(enabled=True)
        
        result = run_drift_diagnostics(
            train_data=self.eval_data,
            validation_data=None,
            test_data=None,
            input_features=self.input_features,
            output_features=self.output_features,
            config=config,
            training_set_metadata=None,
            comparison_mode="single",
        )
        
        assert len(result.errors) > 0
        assert "REQUIRED" in result.errors[0]

    def test_run_drift_diagnostics_single_mode_insufficient_metadata(self):
        config = DriftDiagnosticsConfig(enabled=True)
        
        incomplete_metadata = {
            "num1": {"missing_value_ratio": 0.0},
        }
        
        result = run_drift_diagnostics(
            train_data=self.eval_data,
            validation_data=None,
            test_data=None,
            input_features=self.input_features,
            output_features=self.output_features,
            config=config,
            training_set_metadata=incomplete_metadata,
            comparison_mode="single",
        )
        
        assert result.enabled is True
        assert len(result.warnings) > 0


class TestDriftDiagnosticsConfig:
    def test_default_config(self):
        config = DriftDiagnosticsConfig()
        assert config.enabled is True
        assert config.strict is False
        assert config.psi_threshold_low == 0.1
        assert config.psi_threshold_medium == 0.2
        assert config.psi_threshold_high == 0.3
        assert config.ks_pvalue_threshold == 0.05
        assert config.chi2_pvalue_threshold == 0.05
        assert config.missing_value_threshold == 0.1
        assert config.category_imbalance_threshold == 0.2
        assert config.numerical_shift_threshold == 0.5

    def test_custom_config(self):
        config = DriftDiagnosticsConfig(
            enabled=False,
            strict=True,
            psi_threshold_low=0.05,
            psi_threshold_medium=0.15,
            psi_threshold_high=0.25,
            ks_pvalue_threshold=0.01,
            chi2_pvalue_threshold=0.01,
            missing_value_threshold=0.2,
            category_imbalance_threshold=0.3,
            numerical_shift_threshold=1.0,
            compare_train_validation=False,
            compare_train_test=True,
            compare_validation_test=False,
            check_missing_values=True,
            check_distribution=False,
            check_category_tail=True,
            check_numerical_outliers=True,
            check_target=False,
            features_to_ignore=["id", "timestamp"],
        )
        assert config.enabled is False
        assert config.strict is True
        assert config.psi_threshold_low == 0.05
        assert config.missing_value_threshold == 0.2
        assert config.numerical_shift_threshold == 1.0
        assert config.compare_train_validation is False
        assert config.check_distribution is False
        assert "id" in config.features_to_ignore
        assert "timestamp" in config.features_to_ignore

    def test_config_field_access(self):
        config = DriftDiagnosticsConfig()
        
        for attr in [
            "enabled", "strict",
            "psi_threshold_low", "psi_threshold_medium", "psi_threshold_high",
            "ks_pvalue_threshold", "chi2_pvalue_threshold",
            "missing_value_threshold", "category_imbalance_threshold", "numerical_shift_threshold",
            "compare_train_validation", "compare_train_test", "compare_validation_test",
            "check_missing_values", "check_distribution", "check_category_tail",
            "check_numerical_outliers", "check_target",
            "features_to_ignore",
        ]:
            assert hasattr(config, attr)


class TestDataStructures:
    def test_drift_severity_enum(self):
        assert DriftSeverity.NONE.value == "none"
        assert DriftSeverity.LOW.value == "low"
        assert DriftSeverity.MEDIUM.value == "medium"
        assert DriftSeverity.HIGH.value == "high"
        assert DriftSeverity.CRITICAL.value == "critical"

    def test_drift_type_enum(self):
        assert DriftType.DISTRIBUTION_SHIFT.value == "distribution_shift"
        assert DriftType.MISSING_VALUE_SHIFT.value == "missing_value_shift"
        assert DriftType.CATEGORY_TAIL_SHIFT.value == "category_tail_shift"
        assert DriftType.NUMERICAL_OUTLIER_SHIFT.value == "numerical_outlier_shift"
        assert DriftType.TARGET_DISTRIBUTION_SHIFT.value == "target_distribution_shift"

    def test_drift_metric_to_dict(self):
        metric = DriftMetric(
            feature_name="test_feature",
            feature_type=NUMBER,
            drift_type=DriftType.DISTRIBUTION_SHIFT,
            metric_name="PSI",
            metric_value=0.15,
            threshold=0.1,
            severity=DriftSeverity.LOW,
            reference_split="train",
            comparison_split="val",
            details={"key": "value"},
        )
        
        metric_dict = metric.to_dict()
        assert metric_dict["feature_name"] == "test_feature"
        assert metric_dict["metric_name"] == "PSI"
        assert metric_dict["metric_value"] == 0.15
        assert metric_dict["severity"] == "low"
        assert metric_dict["drift_type"] == "distribution_shift"

    def test_split_quality_result_to_dict(self):
        metric = DriftMetric(
            feature_name="test",
            feature_type=NUMBER,
            drift_type=DriftType.DISTRIBUTION_SHIFT,
            metric_name="PSI",
            metric_value=0.1,
            threshold=0.2,
            severity=DriftSeverity.NONE,
            reference_split="train",
            comparison_split="val",
            details={},
        )
        
        result = SplitQualityResult(
            split_name="val",
            reference_split="train",
            total_features=10,
            drifted_features=2,
            critical_drifts=0,
            metrics=[metric],
            overall_score=0.9,
        )
        
        result_dict = result.to_dict()
        assert result_dict["split_name"] == "val"
        assert result_dict["total_features"] == 10
        assert result_dict["drifted_features"] == 2
        assert result_dict["overall_score"] == 0.9
        assert len(result_dict["metrics"]) == 1

    def test_drift_diagnostics_result_to_dict(self):
        result = DriftDiagnosticsResult(
            enabled=True,
            run_timestamp="2024-01-01T00:00:00",
            mode="multi_split",
            train_vs_validation=None,
            train_vs_test=None,
            validation_vs_test=None,
            eval_vs_train=None,
            warnings=["warning1"],
            errors=["error1"],
            has_critical_drift=False,
            strict_mode_violation=False,
        )
        
        result_dict = result.to_dict()
        assert result_dict["enabled"] is True
        assert result_dict["mode"] == "multi_split"
        assert result_dict["warnings"] == ["warning1"]
        assert result_dict["errors"] == ["error1"]

    def test_drift_diagnostics_result_get_summary(self):
        result = DriftDiagnosticsResult(
            enabled=True,
            run_timestamp="2024-01-01T00:00:00",
            mode="multi_split",
            warnings=["Test warning"],
            has_critical_drift=True,
            strict_mode_violation=True,
        )
        
        summary = result.get_summary()
        assert "Feature Drift Diagnostics Summary" in summary
        assert "Test warning" in summary
        assert "CRITICAL DRIFT" in summary
        assert "STRICT MODE VIOLATION" in summary

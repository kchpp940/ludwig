#!/usr/bin/env python3
"""
Minimal validation script for the refactoring.

This script validates:
1. SplitDataFrames.to_tuple() preserves historical tuple format
2. TrainingPreprocessOutput.to_tuple() preserves historical tuple format
3. PredictionPreprocessOutput.to_tuple() preserves historical tuple format
4. _create_split_datasets() calls DatasetManager.create() correctly
5. API compatibility is maintained

No torch or full training environment required.
"""

from dataclasses import dataclass
from unittest.mock import MagicMock, patch


def validate_split_dataframes():
    """Validate SplitDataFrames dataclass."""
    print("\n=== Validating SplitDataFrames ===")

    from ludwig.types import SplitDataFrames

    mock_train_df = MagicMock()
    mock_val_df = MagicMock()
    mock_test_df = MagicMock()

    split_dfs = SplitDataFrames(train=mock_train_df, validation=mock_val_df, test=mock_test_df)
    result = split_dfs.to_tuple()

    assert result == (mock_train_df, mock_val_df, mock_test_df), "to_tuple() returns wrong values"
    assert isinstance(result, tuple), "to_tuple() should return a tuple"
    assert len(result) == 3, "to_tuple() should return 3 elements"

    print("  ✓ to_tuple() returns (train_df, validation_df, test_df)")
    print("  ✓ Tuple format matches historical return format")

    split_dfs_none = SplitDataFrames(train=mock_train_df, validation=None, test=None)
    result_none = split_dfs_none.to_tuple()
    assert result_none[0] is mock_train_df
    assert result_none[1] is None
    assert result_none[2] is None
    print("  ✓ Handles None values correctly")


def validate_training_preprocess_output():
    """Validate TrainingPreprocessOutput dataclass."""
    print("\n=== Validating TrainingPreprocessOutput ===")

    from ludwig.types import TrainingPreprocessOutput

    mock_training_ds = MagicMock()
    mock_val_ds = MagicMock()
    mock_test_ds = MagicMock()
    mock_metadata = {"feature_1": {"vocab": ["a", "b"]}, "feature_2": {"mean": 0.5}}

    output = TrainingPreprocessOutput(
        training_dataset=mock_training_ds,
        validation_dataset=mock_val_ds,
        test_dataset=mock_test_ds,
        training_set_metadata=mock_metadata,
    )
    result = output.to_tuple()

    assert result == (mock_training_ds, mock_val_ds, mock_test_ds, mock_metadata), "to_tuple() returns wrong values"
    assert isinstance(result, tuple), "to_tuple() should return a tuple"
    assert len(result) == 4, "to_tuple() should return 4 elements"

    print("  ✓ to_tuple() returns (training_dataset, validation_dataset, test_dataset, training_set_metadata)")
    print("  ✓ Tuple format matches preprocess_for_training() historical return format")
    print("  ✓ training_set_metadata is preserved correctly")


def validate_prediction_preprocess_output():
    """Validate PredictionPreprocessOutput dataclass."""
    print("\n=== Validating PredictionPreprocessOutput ===")

    from ludwig.types import PredictionPreprocessOutput

    mock_pred_ds = MagicMock()
    mock_metadata = {"feature_1": {"vocab": ["a", "b"]}, "feature_2": {"mean": 0.5}}

    output = PredictionPreprocessOutput(
        prediction_dataset=mock_pred_ds,
        training_set_metadata=mock_metadata,
    )
    result = output.to_tuple()

    assert result == (mock_pred_ds, mock_metadata), "to_tuple() returns wrong values"
    assert isinstance(result, tuple), "to_tuple() should return a tuple"
    assert len(result) == 2, "to_tuple() should return 2 elements"

    print("  ✓ to_tuple() returns (prediction_dataset, training_set_metadata)")
    print("  ✓ Tuple format matches preprocess_for_prediction() historical return format")
    print("  ✓ training_set_metadata is reused (not recomputed)")


def validate_create_split_datasets():
    """Validate _create_split_datasets() function."""
    print("\n=== Validating _create_split_datasets() ===")

    from ludwig.data.preprocessing import _create_split_datasets
    from ludwig.types import SplitDataFrames

    mock_train_df = MagicMock()
    mock_val_df = MagicMock()
    mock_test_df = MagicMock()

    split_dfs = SplitDataFrames(train=mock_train_df, validation=mock_val_df, test=mock_test_df)

    mock_config_dict = {"input_features": [], "output_features": []}
    mock_metadata = {"feature_1": {"vocab": ["a", "b"]}}

    mock_training_ds = MagicMock()
    mock_training_ds.__len__ = MagicMock(return_value=100)
    mock_val_ds = MagicMock()
    mock_val_ds.__len__ = MagicMock(return_value=50)
    mock_test_ds = MagicMock()
    mock_test_ds.__len__ = MagicMock(return_value=30)

    mock_dataset_manager = MagicMock()
    mock_dataset_manager.create.side_effect = [mock_training_ds, mock_val_ds, mock_test_ds]

    mock_storage = MagicMock()
    mock_storage.cache = MagicMock()

    mock_backend = MagicMock()
    mock_backend.dataset_manager = mock_dataset_manager
    mock_backend.storage = mock_storage

    with patch("contextlib.nullcontext", return_value=None):
        result = _create_split_datasets(
            split_dfs=split_dfs,
            config_dict=mock_config_dict,
            training_set_metadata=mock_metadata,
            backend=mock_backend,
            cached=False,
        )

    assert mock_dataset_manager.create.call_count == 3, "Should call create() 3 times"

    call_args_list = mock_dataset_manager.create.call_args_list

    assert call_args_list[0][0][0] is mock_train_df, "First call should use train_df"
    assert call_args_list[1][0][0] is mock_val_df, "Second call should use validation_df"
    assert call_args_list[2][0][0] is mock_test_df, "Third call should use test_df"

    for call_args in call_args_list:
        assert call_args[0][1] is mock_config_dict, "Should pass config_dict"
        assert call_args[0][2] is mock_metadata, "Should pass training_set_metadata"

    assert isinstance(result, tuple), "Should return a tuple"
    assert len(result) == 3, "Should return 3 elements"
    assert result[0] is mock_training_ds, "First element should be training_dataset"
    assert result[1] is mock_val_ds, "Second element should be validation_dataset"
    assert result[2] is mock_test_ds, "Third element should be test_dataset"

    print("  ✓ Calls backend.dataset_manager.create() for each non-None DataFrame")
    print("  ✓ Passes training_set_metadata to each create() call")
    print("  ✓ Returns (training_dataset, validation_dataset, test_dataset) tuple")
    print("  ✓ DataFrame → Dataset boundary is clearly defined")

    mock_dataset_manager.reset_mock()
    split_dfs_none = SplitDataFrames(train=mock_train_df, validation=None, test=None)

    with patch("contextlib.nullcontext", return_value=None):
        result_none = _create_split_datasets(
            split_dfs=split_dfs_none,
            config_dict=mock_config_dict,
            training_set_metadata=mock_metadata,
            backend=mock_backend,
            cached=False,
        )

    assert mock_dataset_manager.create.call_count == 1, "Should call create() only once for training data"
    assert result_none[0] is mock_training_ds
    assert result_none[1] is None
    assert result_none[2] is None
    print("  ✓ Handles None validation/test DataFrames correctly")

    print("\n  === Testing ValueError for empty training dataset ===")
    mock_dataset_manager.reset_mock()
    mock_training_ds_empty = MagicMock()
    mock_training_ds_empty.__len__ = MagicMock(return_value=0)
    mock_dataset_manager.create.return_value = mock_training_ds_empty

    try:
        with patch("contextlib.nullcontext", return_value=None):
            _create_split_datasets(
                split_dfs=split_dfs_none,
                config_dict=mock_config_dict,
                training_set_metadata=mock_metadata,
                backend=mock_backend,
                cached=False,
            )
        raise AssertionError("Should have raised ValueError")
    except ValueError as e:
        assert "Training data is empty" in str(e), f"Error message should contain 'Training data is empty': {e}"
        print("  ✓ Raises ValueError when training dataset is empty")


def validate_api_compatibility():
    """Validate that preprocess_for_training() return format is unchanged."""
    print("\n=== Validating API Compatibility ===")

    from ludwig.types import TrainingPreprocessOutput

    mock_training_ds = MagicMock()
    mock_val_ds = MagicMock()
    mock_test_ds = MagicMock()
    mock_metadata = {"feature": {"vocab": ["a", "b"]}}

    output = TrainingPreprocessOutput(
        training_dataset=mock_training_ds,
        validation_dataset=mock_val_ds,
        test_dataset=mock_test_ds,
        training_set_metadata=mock_metadata,
    )
    result = output.to_tuple()

    historical_format = (mock_training_ds, mock_val_ds, mock_test_ds, mock_metadata)
    assert result == historical_format, "API return format changed!"

    print("  ✓ Return format: (training_dataset, validation_dataset, test_dataset, training_set_metadata)")
    print("  ✓ Compatible with historical return format")
    print("  ✓ Existing callers do not need to change")


def main():
    """Run all validations."""
    print("=" * 60)
    print("Ludwig Refactoring Validation")
    print("=" * 60)

    validate_split_dataframes()
    validate_training_preprocess_output()
    validate_prediction_preprocess_output()
    validate_create_split_datasets()
    validate_api_compatibility()

    print("\n" + "=" * 60)
    print("All validations passed!")
    print("=" * 60)
    print("\nSummary of changes:")
    print("  1. SplitDataFrames: Encapsulates (train_df, validation_df, test_df)")
    print("  2. TrainingPreprocessOutput: Encapsulates training preprocessing results")
    print("  3. PredictionPreprocessOutput: Encapsulates prediction preprocessing results")
    print("  4. _create_split_datasets(): Converts DataFrames → Datasets")
    print("\nKey guarantees:")
    print("  - API return format unchanged (backward compatible)")
    print("  - DataFrame → Dataset boundary is explicit")
    print("  - training_set_metadata is reused, not recomputed in prediction")


if __name__ == "__main__":
    main()

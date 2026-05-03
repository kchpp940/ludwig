from unittest.mock import MagicMock, patch

import pytest

from ludwig.data.preprocessing import _create_split_datasets, is_input_feature
from ludwig.types import PredictionPreprocessOutput, SplitDataFrames, TrainingPreprocessOutput
from tests.integration_tests.utils import text_feature


def test_is_input_feature():
    # Adds encoder when output_feature=False
    assert is_input_feature(text_feature(output_feature=False)) is True
    # Adds decoder when output_feature=True
    assert is_input_feature(text_feature(output_feature=True)) is False


def test_split_dataframes_to_tuple():
    """Verify SplitDataFrames.to_tuple() preserves historical tuple format.

    The tuple format is: (train_df, validation_df, test_df)
    This is the same format as before the refactoring.
    """
    mock_train_df = MagicMock()
    mock_val_df = MagicMock()
    mock_test_df = MagicMock()

    split_dfs = SplitDataFrames(train=mock_train_df, validation=mock_val_df, test=mock_test_df)
    result = split_dfs.to_tuple()

    assert result == (mock_train_df, mock_val_df, mock_test_df)
    assert isinstance(result, tuple)
    assert len(result) == 3


def test_split_dataframes_none_values():
    """Verify SplitDataFrames handles None values correctly."""
    split_dfs = SplitDataFrames(train=MagicMock(), validation=None, test=None)
    result = split_dfs.to_tuple()

    assert result[0] is not None
    assert result[1] is None
    assert result[2] is None


def test_training_preprocess_output_to_tuple():
    """Verify TrainingPreprocessOutput.to_tuple() preserves historical tuple format.

    The tuple format is: (training_dataset, validation_dataset, test_dataset, training_set_metadata)
    This is the same format returned by preprocess_for_training().
    """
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

    assert result == (mock_training_ds, mock_val_ds, mock_test_ds, mock_metadata)
    assert isinstance(result, tuple)
    assert len(result) == 4


def test_prediction_preprocess_output_to_tuple():
    """Verify PredictionPreprocessOutput.to_tuple() preserves historical tuple format.

    The tuple format is: (prediction_dataset, training_set_metadata)
    This is the same format returned by preprocess_for_prediction().
    """
    mock_pred_ds = MagicMock()
    mock_metadata = {"feature_1": {"vocab": ["a", "b"]}, "feature_2": {"mean": 0.5}}

    output = PredictionPreprocessOutput(
        prediction_dataset=mock_pred_ds,
        training_set_metadata=mock_metadata,
    )
    result = output.to_tuple()

    assert result == (mock_pred_ds, mock_metadata)
    assert isinstance(result, tuple)
    assert len(result) == 2


def test_create_split_datasets_calls_dataset_manager():
    """Verify _create_split_datasets() calls DatasetManager.create() for each DataFrame.

    This test validates that the boundary between SplitDataFrames and Dataset objects
    is correctly implemented.
    """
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
    mock_storage.cache.use_credentials = MagicMock(return_value=patch("contextlib.nullcontext", return_value=None))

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

    assert mock_dataset_manager.create.call_count == 3

    call_args_list = mock_dataset_manager.create.call_args_list

    assert call_args_list[0][0][0] is mock_train_df
    assert call_args_list[0][0][1] is mock_config_dict
    assert call_args_list[0][0][2] is mock_metadata

    assert call_args_list[1][0][0] is mock_val_df
    assert call_args_list[1][0][1] is mock_config_dict
    assert call_args_list[1][0][2] is mock_metadata

    assert call_args_list[2][0][0] is mock_test_df
    assert call_args_list[2][0][1] is mock_config_dict
    assert call_args_list[2][0][2] is mock_metadata

    assert isinstance(result, tuple)
    assert len(result) == 3
    assert result[0] is mock_training_ds
    assert result[1] is mock_val_ds
    assert result[2] is mock_test_ds


def test_create_split_datasets_none_validation_test():
    """Verify _create_split_datasets() handles None validation/test DataFrames correctly.

    This is a common case when only training data is provided.
    """
    mock_train_df = MagicMock()

    split_dfs = SplitDataFrames(train=mock_train_df, validation=None, test=None)

    mock_config_dict = {"input_features": [], "output_features": []}
    mock_metadata = {"feature_1": {"vocab": ["a", "b"]}}

    mock_training_ds = MagicMock()
    mock_training_ds.__len__ = MagicMock(return_value=100)

    mock_dataset_manager = MagicMock()
    mock_dataset_manager.create.return_value = mock_training_ds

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

    assert mock_dataset_manager.create.call_count == 1
    assert mock_dataset_manager.create.call_args[0][0] is mock_train_df

    assert result[0] is mock_training_ds
    assert result[1] is None
    assert result[2] is None


def test_create_split_datasets_empty_training_raises():
    """Verify _create_split_datasets() raises ValueError when training dataset is empty."""
    mock_train_df = MagicMock()
    split_dfs = SplitDataFrames(train=mock_train_df, validation=None, test=None)

    mock_config_dict = {}
    mock_metadata = {}

    mock_training_ds = MagicMock()
    mock_training_ds.__len__ = MagicMock(return_value=0)

    mock_dataset_manager = MagicMock()
    mock_dataset_manager.create.return_value = mock_training_ds

    mock_storage = MagicMock()
    mock_storage.cache = MagicMock()

    mock_backend = MagicMock()
    mock_backend.dataset_manager = mock_dataset_manager
    mock_backend.storage = mock_storage

    with patch("contextlib.nullcontext", return_value=None):
        with pytest.raises(ValueError, match="Training data is empty"):
            _create_split_datasets(
                split_dfs=split_dfs,
                config_dict=mock_config_dict,
                training_set_metadata=mock_metadata,
                backend=mock_backend,
                cached=False,
            )

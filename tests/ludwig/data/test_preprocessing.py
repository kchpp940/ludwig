import copy
from unittest.mock import patch

import pandas as pd
import pytest

from ludwig.constants import CHECKSUM, INPUT_FEATURES, OUTPUT_FEATURES, PREPROCESSING
from ludwig.data.dataset.base import Dataset
from ludwig.data.preprocessing import preprocess_for_prediction, preprocess_for_training
from tests.integration_tests.utils import category_feature, generate_data_as_dataframe, LocalTestBackend, number_feature


@pytest.fixture
def simple_config_and_df():
    """Minimal config and DataFrame for boundary checks."""
    input_features = [number_feature()]
    output_features = [category_feature(output_feature=True)]
    config = {INPUT_FEATURES: input_features, OUTPUT_FEATURES: output_features}
    df = generate_data_as_dataframe(input_features, output_features, num_examples=10)
    return config, df, input_features + output_features


@pytest.fixture
def training_metadata(simple_config_and_df):
    """Pre-generated training metadata for prediction tests."""
    config, df, _ = simple_config_and_df
    backend = LocalTestBackend()
    _, _, _, metadata = preprocess_for_training(
        config, dataset=df, skip_save_processed_input=True, backend=backend
    )
    return metadata, config, df, backend


class TestPreprocessingBoundaryInvariants:
    """
    Critical boundary tests for train/evaluate data pipeline.

    These tests verify high-risk invariants that existing tests may miss:
    1. preprocess_for_training returns 4-tuple with Dataset objects (not DataFrames)
    2. preprocess_for_prediction REUSES incoming training_set_metadata (no recomputation)
    3. DataFrame→Dataset conversion goes through backend.dataset_manager.create()
    """

    def test_preprocess_for_training_returns_4tuple_with_datasets(self, simple_config_and_df):
        """preprocess_for_training must return 4-tuple: (train, val, test, metadata).

        CRITICAL BOUNDARY:
        - First 3 elements must be Dataset objects (not DataFrames)
        - 4th element is training_set_metadata dict

        Real code path:
        preprocess_for_training() → TrainingPreprocessOutput(...).to_tuple()
        See: ludwig/data/preprocessing.py:2060-2065

        If this is violated:
        - Downstream code expecting Dataset methods (initialize_batcher, to_df) fails
        - API contract with ludwig/api.py, ludwig/train.py is broken
        """
        config, df, _ = simple_config_and_df
        backend = LocalTestBackend()

        result = preprocess_for_training(
            config, dataset=df, skip_save_processed_input=True, backend=backend
        )

        assert isinstance(result, tuple), f"Expected tuple, got {type(result)}"
        assert len(result) == 4, f"Expected 4 elements, got {len(result)}"

        train_set, val_set, test_set, metadata = result

        assert isinstance(train_set, Dataset), f"Expected Dataset, got {type(train_set)}"
        assert val_set is None or isinstance(val_set, Dataset), f"Expected Dataset or None, got {type(val_set)}"
        assert test_set is None or isinstance(test_set, Dataset), f"Expected Dataset or None, got {type(test_set)}"
        assert isinstance(metadata, dict), f"Expected dict for metadata, got {type(metadata)}"

        assert not isinstance(train_set, pd.DataFrame), "train_set should not be DataFrame"
        if val_set is not None:
            assert not isinstance(val_set, pd.DataFrame), "val_set should not be DataFrame"
        if test_set is not None:
            assert not isinstance(test_set, pd.DataFrame), "test_set should not be DataFrame"

    def test_prediction_reuses_training_set_metadata(self, training_metadata):
        """preprocess_for_prediction must REUSE incoming metadata (no recomputation).

        CRITICAL BOUNDARY:
        - Prediction/evaluation must NOT compute new training statistics
        - Vocabulary, mean, std, fill_values from training must be preserved

        Real code path:
        preprocess_for_prediction() → build_dataset(mode="prediction")
        → build_preprocessing_parameters(metadata=...) → if feature in metadata: skip recomputation
        See: ludwig/data/preprocessing.py:1512-1515, 1560-1561

        If this is violated:
        - New words in prediction data could break the model
        - Normalization using prediction statistics is inconsistent
        - Data leakage occurs (test data influences preprocessing)
        """
        saved_metadata, config, df, backend = training_metadata

        marked_metadata = copy.deepcopy(saved_metadata)
        for feature_name in marked_metadata:
            if feature_name != CHECKSUM and PREPROCESSING in marked_metadata[feature_name]:
                marked_metadata[feature_name][PREPROCESSING]["__test_marker__"] = "from_training"

        for feature_name in saved_metadata:
            if feature_name != CHECKSUM and "vocab" in saved_metadata[feature_name]:
                marked_metadata[feature_name]["vocab"] = ["__MARKER__"] + saved_metadata[feature_name]["vocab"]

        _, returned_metadata = preprocess_for_prediction(
            config, dataset=df, training_set_metadata=marked_metadata, backend=backend
        )

        for feature_name in marked_metadata:
            if feature_name == CHECKSUM:
                continue

            if PREPROCESSING in marked_metadata[feature_name]:
                assert (
                    returned_metadata[feature_name][PREPROCESSING].get("__test_marker__") == "from_training"
                ), f"Feature '{feature_name}' preprocessing params were regenerated instead of reused"

            if "vocab" in saved_metadata[feature_name]:
                expected_vocab = ["__MARKER__"] + saved_metadata[feature_name]["vocab"]
                assert returned_metadata[feature_name].get("vocab") == expected_vocab, (
                    f"Feature '{feature_name}' vocab was recomputed instead of reused. "
                    f"Expected: {expected_vocab}, Got: {returned_metadata[feature_name].get('vocab')}"
                )

            for key in ["mean", "std"]:
                if key in saved_metadata[feature_name]:
                    assert saved_metadata[feature_name][key] == returned_metadata[feature_name].get(key), (
                        f"Feature '{feature_name}' {key} was modified during prediction. "
                        f"Saved: {saved_metadata[feature_name][key]}, Returned: {returned_metadata[feature_name].get(key)}"
                    )

    def test_training_conversion_uses_dataset_manager_create(self, simple_config_and_df):
        """Training DataFrame→Dataset conversion must go through backend.dataset_manager.create().

        CRITICAL BOUNDARY:
        - backend.dataset_manager.create() is the adapter layer for backend-specific Dataset implementations
        - LocalBackend → PandasDatasetManager → PandasDataset
        - RayBackend → RayDatasetManager → RayDataset

        Real code path:
        preprocess_for_training() → _create_split_datasets() → backend.dataset_manager.create()
        See: ludwig/data/preprocessing.py:2052-2058, 2107-2109

        If this is violated:
        - Direct PandasDataset/RayDataset instantiation bypasses feature processors
        - Metadata is not properly attached
        - Backend switching fails
        """
        config, df, _ = simple_config_and_df
        backend = LocalTestBackend()

        original_create = backend.dataset_manager.create
        create_calls = []

        def tracking_create(*args, **kwargs):
            create_calls.append((args, kwargs))
            return original_create(*args, **kwargs)

        with patch.object(backend.dataset_manager, "create", side_effect=tracking_create):
            train_set, val_set, test_set, metadata = preprocess_for_training(
                config, dataset=df, skip_save_processed_input=True, backend=backend
            )

        assert len(create_calls) >= 1, "backend.dataset_manager.create() was not called"
        assert isinstance(train_set, Dataset), f"Expected Dataset, got {type(train_set)}"

        first_call_args = create_calls[0][0]
        assert len(first_call_args) >= 1, "dataset_manager.create() should receive DataFrame as first arg"

    def test_prediction_conversion_uses_dataset_manager_create(self, training_metadata):
        """Prediction DataFrame→Dataset conversion must go through backend.dataset_manager.create().

        Same critical boundary as training, but for prediction/evaluation path.
        """
        saved_metadata, config, df, backend = training_metadata

        original_create = backend.dataset_manager.create
        create_calls = []

        def tracking_create(*args, **kwargs):
            create_calls.append((args, kwargs))
            return original_create(*args, **kwargs)

        with patch.object(backend.dataset_manager, "create", side_effect=tracking_create):
            dataset, returned_metadata = preprocess_for_prediction(
                config, dataset=df, training_set_metadata=saved_metadata, backend=backend
            )

        assert len(create_calls) >= 1, "backend.dataset_manager.create() was not called during prediction"
        assert isinstance(dataset, Dataset), f"Expected Dataset, got {type(dataset)}"

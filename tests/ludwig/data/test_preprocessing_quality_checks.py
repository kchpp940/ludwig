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
"""
Preprocessing Boundary Quality Checks
======================================

Lightweight quality guard for train/evaluate data pipeline boundaries.
Focuses on critical invariants that are easily broken by accidental changes.

Run with:
    pytest tests/ludwig/data/test_preprocessing_quality_checks.py -v -m preprocessing_boundary

Key protections verified:
1. preprocess_for_training returns 4-tuple (train_dataset, val_dataset, test_dataset, metadata)
2. preprocess_for_prediction returns 2-tuple (dataset, metadata)
3. Prediction preprocessing reuses incoming metadata, does NOT regenerate training distributions
4. DataFrame to Dataset conversion goes through backend.dataset_manager.create()
"""

import copy

import pytest

from ludwig.backend import LocalBackend
from ludwig.constants import CHECKSUM, INPUT_FEATURES, NAME, OUTPUT_FEATURES, PREPROCESSING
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


@pytest.mark.preprocessing_boundary
class TestPreprocessingReturnValueInvariants:
    """
    Critical invariant: preprocessing return value format must not change.

    preprocess_for_training  -> 4-tuple: (train_dataset, val_dataset, test_dataset, metadata)
    preprocess_for_prediction -> 2-tuple: (dataset, metadata)

    These return values are depended on by:
    - ludwig/api.py (LudwigModel.train, evaluate, predict)
    - ludwig/train.py
    - ludwig/experiment.py
    """

    def test_preprocess_for_training_returns_4tuple(self, simple_config_and_df):
        """preprocess_for_training must return (train, val, test, metadata) 4-tuple."""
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

    def test_preprocess_for_prediction_returns_2tuple(self, training_metadata):
        """preprocess_for_prediction must return (dataset, metadata) 2-tuple."""
        saved_metadata, config, df, backend = training_metadata

        result = preprocess_for_prediction(
            config, dataset=df, training_set_metadata=saved_metadata, backend=backend
        )

        assert isinstance(result, tuple), f"Expected tuple, got {type(result)}"
        assert len(result) == 2, f"Expected 2 elements, got {len(result)}"

        dataset, metadata = result

        assert isinstance(dataset, Dataset), f"Expected Dataset, got {type(dataset)}"
        assert isinstance(metadata, dict), f"Expected dict for metadata, got {type(metadata)}"


@pytest.mark.preprocessing_boundary
class TestMetadataReuseInPrediction:
    """
    Critical invariant: prediction/evaluation MUST reuse saved metadata.

    Prediction/Evaluation must NOT:
    - Compute new training statistics (mean, std, vocab from prediction data)
    - Modify incoming metadata values

    This ensures:
    1. Training distributions are preserved at prediction time
    2. No data leakage from prediction data into preprocessing
    3. Consistent feature encoding between train and predict
    """

    def test_prediction_reuses_incoming_metadata_values(self, training_metadata):
        """Saved metadata values (mean, std, vocab) must not be modified during prediction."""
        saved_metadata, config, df, backend = training_metadata

        saved_metadata_copy = copy.deepcopy(saved_metadata)

        _, returned_metadata = preprocess_for_prediction(
            config, dataset=df, training_set_metadata=saved_metadata_copy, backend=backend
        )

        for feature_name in saved_metadata:
            if feature_name == CHECKSUM:
                continue

            saved_feature = saved_metadata[feature_name]
            returned_feature = returned_metadata.get(feature_name, {})

            for key in ["mean", "std", "vocab", "vocab_size"]:
                if key in saved_feature:
                    assert saved_feature[key] == returned_feature.get(key), (
                        f"Feature '{feature_name}' key '{key}' was modified during prediction. "
                        f"Saved: {saved_feature[key]}, Returned: {returned_feature.get(key)}"
                    )

    def test_prediction_uses_saved_preprocessing_params(self, training_metadata):
        """Incoming preprocessing parameters must be reused, not regenerated."""
        saved_metadata, config, df, backend = training_metadata

        marked_metadata = copy.deepcopy(saved_metadata)
        for feature_name in marked_metadata:
            if feature_name != CHECKSUM and PREPROCESSING in marked_metadata[feature_name]:
                marked_metadata[feature_name][PREPROCESSING]["__test_marker__"] = "from_training"

        _, returned_metadata = preprocess_for_prediction(
            config, dataset=df, training_set_metadata=marked_metadata, backend=backend
        )

        for feature_name in marked_metadata:
            if feature_name != CHECKSUM and PREPROCESSING in marked_metadata[feature_name]:
                assert (
                    returned_metadata[feature_name][PREPROCESSING].get("__test_marker__") == "from_training"
                ), f"Feature '{feature_name}' preprocessing params were regenerated instead of reused"


@pytest.mark.preprocessing_boundary
class TestDataFrameToDatasetConversion:
    """
    Critical invariant: DataFrame to Dataset conversion must go through backend.dataset_manager.create().

    This is where:
    - Feature encodings are applied consistently
    - Metadata is properly attached to the Dataset
    - Backend-specific optimizations (Ray, Dask) are applied

    Direct conversion bypassing dataset_manager.create() would break:
    - Consistent feature processing between train and predict
    - Metadata propagation
    - Backend-specific Dataset implementations
    """

    def test_training_uses_dataset_manager_create(self, simple_config_and_df):
        """Verify training preprocessing calls backend.dataset_manager.create()."""
        from unittest.mock import patch, MagicMock

        config, df, _ = simple_config_and_df
        backend = LocalTestBackend()

        original_create = backend.dataset_manager.create
        create_called = []

        def tracking_create(*args, **kwargs):
            create_called.append((args, kwargs))
            return original_create(*args, **kwargs)

        with patch.object(backend.dataset_manager, "create", side_effect=tracking_create):
            train_set, val_set, test_set, metadata = preprocess_for_training(
                config, dataset=df, skip_save_processed_input=True, backend=backend
            )

        assert len(create_called) >= 1, "backend.dataset_manager.create() was not called during training preprocessing"
        assert isinstance(train_set, Dataset), f"Expected Dataset, got {type(train_set)}"

    def test_prediction_uses_dataset_manager_create(self, training_metadata):
        """Verify prediction preprocessing calls backend.dataset_manager.create()."""
        from unittest.mock import patch

        saved_metadata, config, df, backend = training_metadata

        original_create = backend.dataset_manager.create
        create_called = []

        def tracking_create(*args, **kwargs):
            create_called.append((args, kwargs))
            return original_create(*args, **kwargs)

        with patch.object(backend.dataset_manager, "create", side_effect=tracking_create):
            dataset, _ = preprocess_for_prediction(
                config, dataset=df, training_set_metadata=saved_metadata, backend=backend
            )

        assert len(create_called) >= 1, "backend.dataset_manager.create() was not called during prediction preprocessing"
        assert isinstance(dataset, Dataset), f"Expected Dataset, got {type(dataset)}"

    def test_dataset_has_correct_length(self, simple_config_and_df):
        """Verify converted Dataset has expected length properties."""
        config, df, _ = simple_config_and_df
        backend = LocalTestBackend()
        original_len = len(df)

        train_set, val_set, test_set, metadata = preprocess_for_training(
            config, dataset=df, skip_save_processed_input=True, backend=backend
        )

        assert len(train_set) > 0, "Training Dataset should have positive length"

        total_len = len(train_set)
        if val_set is not None:
            total_len += len(val_set)
        if test_set is not None:
            total_len += len(test_set)

        assert total_len <= original_len, f"Total Dataset length {total_len} should not exceed original DataFrame length {original_len}"

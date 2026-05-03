"""Public API: Common typing for Ludwig dictionary parameters."""

from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ludwig.data.dataset.base import Dataset
    from ludwig.utils.types import DataFrame

FeatureConfigDict = dict[str, Any]
"""Dictionary of parameters used to configure an input or output feature.

https://ludwig.ai/latest/configuration/features/supported_data_types/
"""

ModelConfigDict = dict[str, Any]
"""Dictionary representation of the ModelConfig object.

https://ludwig.ai/latest/configuration/
"""

TrainingSetMetadataDict = dict[str, Any]
"""Training set metadata, which consists of internal configuration parameters.

Generated during training preprocessing from the training data split only.
Contains feature-specific metadata like vocabularies, statistics, preprocessing
parameters. This metadata MUST be reused during prediction/evaluation to ensure
consistent preprocessing (same vocabulary, same normalization, etc.).
"""

PreprocessingConfigDict = dict[str, Any]
"""Dictionary of parameters used to configure preprocessing.

May be type-defaults global preprocessing or feature-specific preprocessing.
https://ludwig.ai/latest/configuration/preprocessing/
"""

HyperoptConfigDict = dict[str, Any]
"""Dictionary of parameters used to configure hyperopt.

https://ludwig.ai/latest/configuration/hyperparameter_optimization/
"""

TrainerConfigDict = dict[str, Any]
"""Dictionary of parameters used to configure training.

https://ludwig.ai/latest/configuration/trainer/
"""

FeatureTypeDefaultsDict = dict[str, FeatureConfigDict]
"""Dictionary of type to parameters that configure the defaults for that feature type.

https://ludwig.ai/latest/configuration/defaults/
"""

FeatureMetadataDict = dict[str, Any]
"""Metadata for a specific feature like idx2str."""

FeaturePostProcessingOutputDict = dict[str, Any]
"""Output from feature post-processing."""


@dataclass
class SplitDataFrames:
    """Processed DataFrames after data split.

    This dataclass encapsulates the three processed DataFrames (train/validation/test)
    that are produced during training preprocessing BEFORE conversion to Dataset objects.

    Data Flow: raw input → loaded data → processed DataFrame → split → SplitDataFrames → Datasets

    Attributes:
        train: Processed DataFrame for training (None if not provided)
        validation: Processed DataFrame for validation (None if not provided)
        test: Processed DataFrame for testing (None if not provided)
    """

    train: "DataFrame | None" = None
    validation: "DataFrame | None" = None
    test: "DataFrame | None" = None

    def to_tuple(self) -> tuple["DataFrame | None", "DataFrame | None", "DataFrame | None"]:
        """Convert to tuple for API compatibility.

        Returns:
            Tuple of (train_df, validation_df, test_df) matching historical return format.
        """
        return (self.train, self.validation, self.test)


@dataclass
class TrainingPreprocessOutput:
    """Output from training preprocessing: Datasets + metadata.

    This dataclass encapsulates the complete output of training preprocessing,
    including the three Dataset objects (for train/validation/test) and the
    generated training_set_metadata.

    Key Metadata Semantics:
    - training_set_metadata is COMPUTED from the training data split only
    - It is NOT computed from validation or test data
    - During prediction/evaluation, this metadata MUST be reused (not recomputed)

    Data Flow:
    raw input → preprocess → SplitDataFrames → to_datasets() → TrainingPreprocessOutput

    Attributes:
        training_dataset: Dataset object for training (None if not provided)
        validation_dataset: Dataset object for validation (None if not provided)
        test_dataset: Dataset object for testing (None if not provided)
        training_set_metadata: Metadata dict generated from training data, to be reused
            during prediction/evaluation
    """

    training_dataset: "Dataset | None" = None
    validation_dataset: "Dataset | None" = None
    test_dataset: "Dataset | None" = None
    training_set_metadata: TrainingSetMetadataDict | None = None

    def to_tuple(
        self,
    ) -> tuple["Dataset | None", "Dataset | None", "Dataset | None", TrainingSetMetadataDict | None]:
        """Convert to tuple for API compatibility.

        Returns:
            Tuple matching historical return format:
            (training_dataset, validation_dataset, test_dataset, training_set_metadata)
        """
        return (self.training_dataset, self.validation_dataset, self.test_dataset, self.training_set_metadata)


@dataclass
class PredictionPreprocessOutput:
    """Output from prediction/evaluation preprocessing: Dataset + metadata.

    This dataclass encapsulates the output of prediction/evaluation preprocessing.

    Key Difference from TrainingPreprocessOutput:
    - In prediction mode, we only have ONE dataset (the input to predict on)
    - The training_set_metadata is REUSED from training, NOT recomputed
    - No vocabulary building, no new statistics computation

    Attributes:
        prediction_dataset: Dataset object ready for model prediction/evaluation
        training_set_metadata: The SAME metadata used during training (unchanged)
    """

    prediction_dataset: "Dataset"
    training_set_metadata: TrainingSetMetadataDict

    def to_tuple(self) -> tuple["Dataset", TrainingSetMetadataDict]:
        """Convert to tuple for API compatibility.

        Returns:
            Tuple matching historical return format:
            (prediction_dataset, training_set_metadata)
        """
        return (self.prediction_dataset, self.training_set_metadata)

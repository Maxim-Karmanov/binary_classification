# Binary Classification Pipeline

This context covers preparing, training, selecting, and running binary classification models for the repository dataset. It exists to keep the dataset roles and output terms unambiguous.

## Language

**Training Dataset**:
The labeled dataset used to train models and estimate their quality during cross-validation.
_Avoid_: train split, dev set, holdout

**Inference Dataset**:
The unlabeled dataset used only for final predictions after a model has been selected and fitted.
_Avoid_: test fold, validation set, benchmark set

**Target**:
The binary label to be predicted for each row in the Training Dataset.
_Avoid_: answer, outcome flag

**Prediction Artifact**:
The output file produced for the Inference Dataset after the selected model is fitted on the full Training Dataset.
_Avoid_: submission, score dump, test output

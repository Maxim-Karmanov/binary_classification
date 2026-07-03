# Binary Classification Pipeline

This context covers preparing, training, selecting, and running binary classification models for the repository dataset. It exists to keep the dataset roles and output terms unambiguous.

## Language

**Training Dataset**:
The labeled dataset used to train models and estimate their quality during cross-validation.
_Avoid_: train split, dev set, holdout

**Inference Dataset**:
The unlabeled dataset used only for final predictions after a model has been selected and fitted.
_Avoid_: test fold, validation set, benchmark set

**Prediction Request**:
A batch of one or more unlabeled observations submitted for online prediction using the same raw fields as the Inference Dataset.
_Avoid_: API row, feature payload, online sample

**Target**:
The binary label to be predicted for each row in the Training Dataset.
_Avoid_: answer, outcome flag

**Prediction Artifact**:
The output file produced for the Inference Dataset after the selected model is fitted on the full Training Dataset.
_Avoid_: submission, score dump, test output

**Prediction Response**:
The online prediction result returned for each observation in a Prediction Request, containing the observation id, predicted class, and positive-class score.
_Avoid_: API output, response row, online result

**Data Drift**:
A detected change in feature distributions between the Training Dataset and the Inference Dataset that can make prediction quality less reliable.
_Avoid_: dataset mismatch, feature shift, test drift

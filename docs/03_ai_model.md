# EcoVision AI — Model and dataset status

## Configured classifier

The local application now defaults to `ml/saved_models/waste_classifier_10class_retrained_candidate.keras`, with
matching metadata, evaluation report, and calibration generated alongside the weights. The model accepts 224×224 RGB
images scaled to `[0, 1]` and returns these ten classes in output-index order:

`battery`, `cardboard`, `glass`, `metal`, `organic`, `paper`, `plastic`, `rubber`, `textile`, `trash`.

The three-view held-out evaluation reports 86.1% accuracy on 1,611 images. Battery recall was 98.93% and rubber
recall was 100% on that split; neither metric guarantees correct predictions for every photograph. Validation-only
calibration selected a 0.75 confidence threshold and 0.10 top-two margin, with 97.01% accuracy among the 72.63% of
validation images that passed both gates. This is measured validation performance, not a guarantee for future images.
The recorded hard `Battery.jpg` example still ranks metal first at 42.8% confidence and a 24.2-point margin; it fails
the confidence gate and should be returned as `uncertain`, not labelled metal. Admin threshold overrides supersede
model calibration; clear overrides if they were lowered for testing.

The six-class model `waste_classifier.h5` cannot predict battery or rubber at all. The local `.env` had selected that
model despite the ten-class artifacts being present; the `.env`, example configuration, and application default now
select the ten-class model. No database model version is active in the inspected local database, so the configured
path is used. If a model is activated in the admin database, that active model still takes precedence.

An experimental battery-replay candidate improved the hard battery sample to battery at about 50.9%, but its report
records lower overall accuracy (80.6%) and a failed validation gate. It is not the configured model. Do not lower
confidence thresholds merely to force a label; abstention is preferable to a confident wrong material.

## Inference and response speed

OpenCV decodes uploads, converts BGR to RGB, and prepares three 224×224 views (full frame, mirror, and centre crop).
The backend runs them together and averages their scores. A cached `tf.function` inference graph reuses the loaded
model and runs with `training=False`. On this Windows CPU, a warmed three-view model call measured a 208 ms median,
versus 474 ms for `model.predict()`; end-to-end classification of held-out Battery/Rubber images measured 277–307 ms
after warm-up. These are local measurements, not a device-wide guarantee. The first request also pays model-load and
graph-compilation costs. The API stores scores from 0–1 and serializes confidence and top predictions as percentages
from 0–100.

The selected model's calibration JSON sets the confidence/margin gates to 0.75 and 0.10; 0.60 and 0.25 are fallback
values used only when a model has no calibration file. Admin overrides take precedence over calibration. There is no
matching OOD detector artifact for this model, so unfamiliar-object detection is not active.

## Training data and reproducibility

`ml/datasets/prepare_ten_class_dataset.py` audits source folders, removes corrupted images and exact duplicates,
excludes conflicting duplicate labels, and writes a stratified train/validation/test manifest. The latest local
manifest contains 10,461 usable images across ten classes. It includes RealWaste, TrashNet, and Battery/Rubber images
provided in the workspace.

The generic training and evaluation workflow is:

```powershell
Set-Location 'E:\ecovision.ai-main'
.\backend\venv\Scripts\python.exe -m ml.datasets.prepare_ten_class_dataset
.\backend\venv\Scripts\python.exe -m ml.training.train --dataset ml\datasets\ten_class_preparation\manifest.csv --output ml\saved_models\waste_classifier_10class_candidate.keras
.\backend\venv\Scripts\python.exe -m ml.evaluation.calibrate --model ml\saved_models\waste_classifier_10class_candidate.keras --dataset ml\datasets\ten_class_preparation\manifest.csv
```

Training writes a separate candidate and will not overwrite existing artifacts without `--overwrite`. Review the
validation calibration, held-out test metrics, class-level errors, and data provenance before activating a new model.

## Redistribution and licensing

The selected model weights and inference code are in the local project; raw dataset folders and generated manifests
are excluded from Git. Before distributing the model weights publicly, confirm the applicable rights for all training
data. RealWaste is CC BY 4.0 and requires attribution; TrashNet image rights were not independently verified;
Battery/Rubber image origins, licences, and labels were not supplied. Do not redistribute those source images or claim
their rights are cleared without confirming permissions. A local clone can run inference without training images;
retraining requires permitted source images to be obtained locally. See
[the dataset-source review](../ml/datasets/dataset_sources.md) for details.

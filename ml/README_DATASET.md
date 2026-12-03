# EcoVision AI — Dataset Status and Instructions

## Dataset currently present

`ml/datasets/trashnet/` contains 2,527 images in six folders: `cardboard`, `glass`, `metal`, `paper`, `plastic`, and
`trash`. It is one source for the original six-class model, but cannot train the current ten-class classifier alone.

The TrashNet repository has an MIT `LICENSE` file, but the license text is written for the software and the project
README does not separately state the image license. Treat the image-use rights as **not independently verified**;
do not redistribute the images or represent the image license as confirmed without checking with the dataset owners.

## Verified additional source: RealWaste

The UCI Machine Learning Repository identifies RealWaste as 4,752 images across nine classes and explicitly licenses
the dataset under **CC BY 4.0**:

- Source: https://archive.ics.uci.edu/dataset/908/realwaste
- Dataset citation: Single, S., Iranmanesh, S., & Raad, R. (2023), DOI
  [10.24432/C5SS4G](https://doi.org/10.24432/C5SS4G)
- Download size shown by UCI: 656.6 MB
- Suggested mapping: `Cardboard` → `cardboard`; `Food Organics` and `Vegetation` → `organic`; `Glass` → `glass`;
  `Metal` → `metal`; `Miscellaneous Trash` → `trash`; `Paper` → `paper`; `Plastic` → `plastic`;
  `Textile Trash` → `textile`.
- It does not provide `battery` or `rubber`.

The UCI archive was downloaded with user approval and extracted under
`ml/datasets/downloads/realwaste_extracted/RealWaste/`. All 4,752 images decoded successfully at 524×524 pixels;
no byte-identical duplicates were found. The raw source folders are preserved, not yet mapped into EcoVision classes
or split for training. The dataset files are ignored by Git; the source and attribution details are recorded in
[dataset_sources.md](./datasets/dataset_sources.md).

## Sources not approved for use yet

- Some public dataset cards declare Apache-2.0 but do not document the original image provenance. A license tag alone
  is not enough to establish the image rights for this project; these sources remain excluded pending verification.
- The report-referenced Garbage-Classification-12 source has no declared license.
- TACO's repository license covers its code; the image rights were not established from the reviewed repository
  documentation.
- The report's tyre-image and ImageNet-eraser sources are not present locally with sufficient provenance to reuse.

## Training safety

The streaming training and calibration pipeline now excludes exact duplicate files before splitting. A fresh audit found
3 duplicate image hashes in TrashNet, including cross-class conflicts between glass/metal and glass/plastic. These
six file occurrences are excluded rather than assigned to a split or silently relabeled. The original folders are not
modified. This currently leaves 2,521 unique TrashNet file occurrences available to the loader.

The training command defaults to a separate candidate model so it does not replace the configured model. Supply an
explicit output path for experiments; the CLI refuses to overwrite an existing model or generated artifact unless
`--overwrite` is given.

The supplied Battery and Rubber folders complete the ten class labels in the preparation set. The current local
application uses a ten-class candidate with 86.1% held-out accuracy under the backend's three-view inference,
98.93% Battery recall, and 100% Rubber recall on 1,611 test images. Validation-only calibration is 97.01% accurate on
the 72.63% of validation images it accepts. These metrics do not guarantee individual-image correctness. A difficult
battery photo remains a known confusion and must be rejected as uncertain rather than forced to metal. The source
provenance and visual labels for Battery/Rubber are not independently verified. Do not redistribute those photos or
claim their rights are cleared without permission, and do not substitute synthetic shapes or unrelated rubber objects
for genuine waste photos.

## Reproducible ten-class audit

Run:

```powershell
Set-Location 'E:\ecovision.ai-main'
.\backend\venv\Scripts\python.exe -m ml.datasets.prepare_ten_class_dataset
```

The `additional_sources/Battery/` and `additional_sources/Rubber/` folders are included automatically. This command
writes `ml/datasets/ten_class_preparation/manifest.csv` and `preparation_report.json`; source images are left intact.
Corrupted files are excluded, same-label exact duplicates retain one occurrence, and conflicting-label duplicates
are excluded from all splits. The current class order in training metadata is the existing backend convention:
`battery`, `cardboard`, `glass`, `metal`, `organic`, `paper`, `plastic`, `rubber`, `textile`, `trash`.

The training and calibration commands accept the generated manifest as their dataset input:

```powershell
.\backend\venv\Scripts\python.exe -m ml.training.train --dataset ml\datasets\ten_class_preparation\manifest.csv --output ml\saved_models\waste_classifier_10class_candidate.h5
.\backend\venv\Scripts\python.exe -m ml.evaluation.calibrate --model ml\saved_models\waste_classifier_10class_candidate.h5 --dataset ml\datasets\ten_class_preparation\manifest.csv
```

The latest report contains the actual post-validation counts for each class, source, and train/validation/test split.
Raw datasets and generated manifests are ignored by Git because the image redistribution rights are incomplete; only
the application model and its reports are intended to be shipped with a clone.

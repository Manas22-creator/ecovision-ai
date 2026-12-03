# EcoVision AI Model Improvement Audit

## Status

The active model remains `ml/saved_models/waste_classifier.h5`. The TrashNet candidate remains separate at
`ml/saved_models/waste_classifier_trashnet_candidate.h5`. Neither the original upload nor the 44% image is available
locally, so the specific image-level cause cannot be established.

## Dataset verification

### TrashNet

- 2,527 source files across cardboard, glass, metal, paper, plastic, and trash.
- Distribution: cardboard 403, glass 501, metal 410, paper 594, plastic 482, trash 137.
- 2,527 files decode successfully.
- 3 exact duplicate hashes were found.
- The duplicate occurrences have conflicting labels: glass/metal once and glass/plastic twice.
- The original dataset was not modified. The streaming loader now excludes exact duplicate/conflicting files before
  splitting, leaving 2,521 unique file occurrences in the prepared in-memory view.
- Rights for the images remain not independently verified; the repository MIT license does not clearly cover photos.

### RealWaste

- Archive: `ml/datasets/downloads/realwaste.zip`, 688,545,323 bytes.
- Extracted location: `ml/datasets/downloads/realwaste_extracted/RealWaste/`.
- 4,752 files, all decoded successfully, all 524 x 524.
- No byte-identical duplicates found in RealWaste.
- Distribution: cardboard 461, food organics 411, glass 420, metal 790, miscellaneous trash 495, paper 500,
  plastic 921, textile trash 318, vegetation 436.
- License: CC BY 4.0. Attribution: Sam Single, Saeid Iranmanesh, and Raad Raad (2023),
  DOI 10.24432/C5SS4G.
- Direct EcoVision mappings are cardboard, glass, metal, paper, plastic, and trash.
- Food Organics and Vegetation map to the application concept organic; Textile Trash maps to textile.
- RealWaste does not provide battery or rubber examples, so no ten-class training dataset was fabricated.

## 44% diagnosis

The 44% value is consistent with an averaged softmax probability, not an incorrect percentage conversion. The backend
averages original, mirrored, and center-crop inference views before applying the confidence and top-two margin rules.
The active model returned an uncertain state without an out-of-distribution model artifact. Without the original image,
model limitation, poor-quality image, class ambiguity, calibration, and out-of-distribution behavior cannot be ranked
from evidence.

## Baseline and candidate evaluation

Both models were evaluated with the same seed-42 held-out 380-image test split and backend 3-view inference. Candidate
training itself was not rerun in this audit.

| Metric | Active model | TrashNet candidate |
|---|---:|---:|
| Test accuracy | 86.05% | 86.84% |
| Macro precision | 84.32% | 85.69% |
| Macro recall | 81.85% | 84.20% |
| Macro F1 | 82.82% | 84.68% |
| Weighted F1 | 85.89% | 86.68% |

| Class | Active precision/recall/F1 | Candidate precision/recall/F1 |
|---|---|---|
| Cardboard | 0.9298 / 0.8689 / 0.8983 | 0.9344 / 0.9344 / 0.9344 |
| Glass | 0.8072 / 0.8933 / 0.8481 | 0.9000 / 0.8400 / 0.8690 |
| Metal | 0.9322 / 0.8871 / 0.9091 | 0.8219 / 0.9677 / 0.8889 |
| Paper | 0.8737 / 0.9326 / 0.9022 | 0.8696 / 0.8989 / 0.8840 |
| Plastic | 0.8286 / 0.8056 / 0.8169 | 0.8507 / 0.7917 / 0.8201 |
| Trash | 0.6875 / 0.5238 / 0.5946 | 0.7647 / 0.6190 / 0.6842 |

The active model and candidate did not reach the 97% validation confident-accuracy target under the available threshold
grid, so fresh calibration returned no reliable confidence/margin threshold. Runtime fallback thresholds therefore
remain 0.60 confidence and 0.25 margin. Candidate Trash recall improved from 52.38% to 61.90%, but Trash remains the
weakest class.

## Recommendation

Do not activate the candidate yet. It improves aggregate and Trash metrics on this held-out split, but the candidate
was trained before exact duplicate/conflict removal and real-world validation is not available. Rebuild the candidate
using the deduplicated loader and freeze a new test split before activation. A candidate should replace the active
model only after independent test metrics, confidence behavior, and real-world testing support activation.

## Integrity and code changes

- Added exact duplicate/conflicting-image removal to `ml/preprocessing/stream_loader.py`.
- Updated `ml/evaluation/evaluate.py` to use the same streaming split pipeline instead of a separate legacy splitter.
- Added decode failure handling to calibration image loading.
- Added a unit test for exact duplicate exclusion.
- Recalibrated and re-evaluated both existing models on the held-out TrashNet test split.

## Remaining limitations

- No original 44% upload is available.
- RealWaste is licensed but not yet mapped, split, or trained.
- Battery and rubber images were added to the preparation corpus after this earlier audit; they have not been trained
  or evaluated, and their source rights and labels remain unverified.
- No six-class OOD artifact is active.
- TrashNet image rights are not independently verified.
- Real-world image testing has not been completed.

## Battery follow-up

At the time of the earlier audit, no battery-image training set or seven-class model weights were available locally.
Existing v2/v3 metadata was not activation evidence. The later user-provided images are included in the preparation
manifest below, but have not yet been trained or evaluated.

## Ten-class preparation status

The reproducible preparation tool at `ml/datasets/prepare_ten_class_dataset.py` now includes
`ml/datasets/additional_sources/Battery/` and `ml/datasets/additional_sources/Rubber/`. It validates complete JPEG/PNG
decoding, removes corrupted images and exact duplicates from the manifest (without deleting source files), excludes
conflicting-label duplicate groups, and creates seed-42 train/validation/test splits. The training and calibration
pipelines can consume the resulting manifest.

The latest audit found 10,467 source occurrences and 10,461 valid unique manifest entries:

| Class | Valid occurrences |
|---|---:|
| Battery | 2,835 |
| Cardboard | 864 |
| Glass | 918 |
| Metal | 1,199 |
| Organic | 847 |
| Paper | 1,094 |
| Plastic | 1,401 |
| Rubber | 353 |
| Textile | 318 |
| Trash | 632 |

No corrupted images or same-label exact duplicates were found. Three cross-class duplicate groups (six file
occurrences) from TrashNet were excluded. Source counts are RealWaste 4,752, TrashNet 2,527, and user-provided
additional sources 3,188. The manifest includes ten non-empty classes. The additional folders' original image source,
licence, attribution, and image-label quality were not provided or verified; those limitations remain unresolved.
No candidate was trained, and the active model remains six-class.

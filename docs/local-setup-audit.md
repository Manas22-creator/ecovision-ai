# EcoVision AI — Local setup audit

## Current classifier configuration

The local database has no active `ModelVersion`, so inference uses `MODEL_PATH`. The local `backend/.env` previously
selected `waste_classifier.h5`, a six-class model with no battery or rubber outputs. That explains why battery/rubber
photos could only be labelled as one of its six known classes, such as metal.

The `.env`, `.env.example`, and safe config default now select
`ml/saved_models/waste_classifier_10class_retrained_candidate.keras`. Its matching metadata includes battery and
rubber. The three-view held-out report records 86.1% accuracy, 98.93% battery recall, and 100% rubber recall across
1,611 test images. Validation-only calibration uses 0.75 confidence and 0.10 margin thresholds; the selected hard
battery photo scores metal at 42.8% confidence and a 24.2-point margin, so it fails the confidence gate and should be
returned as `uncertain`. Admin threshold overrides can change that behavior.

The experimental battery-replay model scored the known hard battery image as battery at about 50.9%, but its report
shows 80.6% old-test accuracy and 73.2% recall on a separate new-battery holdout. It is not selected as the default.
Do not treat either candidate as error-free; verify class-level calibration and collect permitted, correctly labelled
hard examples before claiming the issue is fully solved.

## Camera and response time

The Vite process is configured to bind `0.0.0.0`; the laptop LAN URL, Flask API, and Vite-to-Flask proxy returned HTTP
200 during this check. The supplied phone URL uses plain HTTP, which browsers do not treat as a secure context for camera access.
`CameraDetection` now reports this cause explicitly. Vite can serve HTTPS when `DEV_HTTPS_CERT` and `DEV_HTTPS_KEY`
are set; the phone must trust the local certificate authority. Setup steps are in the [README](../README.md).

Camera frames are now cropped to the guide, resized to at most 640×640, and JPEG-encoded at quality 0.85 before
upload. The backend batches the three classification views and reuses a compiled inference graph. Warmed held-out
Battery/Rubber requests measured 277–307 ms end-to-end on this Windows CPU; first inference includes model loading
and graph compilation. A physical phone and its camera were not available for end-to-end testing, so test the HTTPS
flow on the target device after trusting the certificate.

## Data and distribution

The ten-class preparation report records 10,461 usable images. It combines RealWaste, TrashNet, and Battery/Rubber
images present in the workspace. RealWaste is CC BY 4.0; TrashNet image rights were not independently verified; the
Battery/Rubber image origins and licences were not supplied. Raw datasets and manifests remain excluded from Git.
The model artifact is available locally. Confirm rights for the training data before publicly distributing the model
weights or source photos. See [dataset_sources.md](../ml/datasets/dataset_sources.md).

The project folder initially had no `.git` repository. The ignore rules now protect environment files, model
experiments, raw datasets, uploads, virtual environments, and local camera certificates, while allowing only the
selected ten-class model and its matching metadata/evaluation/calibration files to be included.

## Validation

- Frontend production build (TypeScript plus Vite) passed after the camera-frame refinements.
- Focused backend prediction tests passed: 9 tests.
- LAN frontend, Flask `/api/centres/`, and the frontend API proxy returned HTTP 200.
- A physical phone/camera test is still required; camera access on the phone requires trusted HTTPS.
- No production deployment or external database was modified.

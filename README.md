# EcoVision AI – Smart Waste Detection & Recycling Guidance

A full-stack AI web application for waste classification, recycling guidance, and recycling centre discovery.

**Academic Project** – Master's in Information Technology

---

## Technology Stack

| Layer | Technology |
|-------|-----------|
| Frontend | React 18, TypeScript, Tailwind CSS, Vite |
| Backend | Python 3.11, Flask, SQLAlchemy, JWT |
| AI/ML | TensorFlow, Keras, MobileNetV2, OpenCV |
| Database | MySQL (dev) / SQLite (testing) |
| Maps | Leaflet.js, OpenStreetMap |
| Reports | ReportLab (PDF), Python csv |

---

## Project Structure

```
ecovision-ai/
├── frontend/          # React + TypeScript application
├── backend/           # Flask REST API
│   ├── app/
│   │   ├── routes/    # API endpoints
│   │   ├── models/    # SQLAlchemy models
│   │   ├── services/  # Business logic (CNN prediction)
│   │   └── utils/     # Helpers and validators
│   └── database/      # Seed data
├── ml/                # CNN model training pipeline
│   ├── preprocessing/ # Data loading and augmentation
│   ├── training/      # Model architecture and training
│   └── evaluation/    # Model evaluation
├── tests/             # Automated tests
└── uploads/           # User-uploaded images (gitignored)
```

---

## Setup Instructions

The commands below are for Windows PowerShell. Use two VS Code terminals when starting both servers.

### Prerequisites
- Python 3.11 (the local environment was verified with Python 3.11.9)
- Node.js 18+ and npm (the local environment was verified with Node.js 24.22.0 / npm 11.19.1)
- MySQL/MariaDB running locally, with the `ecovision_db` database and credentials in `backend\.env`
- 8 GB RAM is available on the inspected development machine. TensorFlow 2.21 uses CPU on native Windows; its GPU warning is expected.
- The inspected E: drive had 16.43 GB free. There is no fixed disk minimum; datasets, extracted copies, and checkpoints need extra space. The reviewed RealWaste archive alone is 656.6 MB.
- Internet for initial dependency installation and ImageNet weights if training is later run

### 1. Configure and install the backend

```powershell
Set-Location 'E:\ecovision.ai-main\backend'
py -3.11 --version
if (-not (Test-Path '.\venv\Scripts\python.exe')) { py -3.11 -m venv venv }
if (-not (Test-Path '.env')) { Copy-Item '.env.example' '.env' }
notepad .env
```

Keep your existing `.env` if it is already configured. Confirm `DATABASE_URL` points to your local database and set:

```text
MODEL_PATH=ml/saved_models/waste_classifier_10class_retrained_candidate.keras
```

Install dependencies and initialize/seed the local database:

```powershell
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m flask --app run.py db upgrade
.\venv\Scripts\python.exe database\seed_data.py
```

If the database has not yet been created, create it once in MySQL (or through MySQL Workbench) before running migrations:

```powershell
mysql -u root -p -e "CREATE DATABASE IF NOT EXISTS ecovision_db CHARACTER SET utf8mb4;"
```

The seed script creates categories, recycling guides, quiz questions, and (if absent) the local admin account. On a
fresh install it prints a one-time random admin password; change it after first login. To set your own first-run
password, set `ADMIN_INITIAL_PASSWORD` in the local `backend\.env` before seeding. Existing users and database
records are not overwritten.

The bundled model is `ml\saved_models\waste_classifier_10class_retrained_candidate.keras` with its matching metadata.
It supports battery, cardboard, glass, metal, organic, paper, plastic, rubber, textile, and trash. No model-training
step is needed just to run the application.

To confirm the configured model loads (after installing dependencies and configuring the database):

```powershell
.\venv\Scripts\python.exe -c "import run; from app.services import prediction_service as p; c=run.app.app_context(); c.push(); m=p.get_model(); print(m.input_shape if m else None, m.output_shape if m else None, p.CATEGORIES); c.pop()"
```

### Optional: retrain and evaluate a six-class candidate

This is an optional experiment using the local TrashNet folders. It does not produce the research report's ten classes
and does not replace the configured model. Run it from the project root after the backend dependencies are installed;
training can take a long time on CPU.

```powershell
Set-Location 'E:\ecovision.ai-main'
$model = "ml\saved_models\waste_classifier_candidate_$(Get-Date -Format 'yyyyMMdd_HHmmss').h5"
.\backend\venv\Scripts\python.exe -m ml.training.train --dataset ml\datasets\trashnet --output $model --epochs 15 --fine-tune-epochs 8 --batch-size 16
.\backend\venv\Scripts\python.exe -m ml.evaluation.calibrate --model $model --dataset ml\datasets\trashnet
```

The evaluation writes per-class metrics, precision/recall/F1, a confusion matrix, and validation-selected confidence
thresholds beside the candidate model. Do not activate a candidate as the production/local default without reviewing
its evaluation and data provenance.

### 2. Install the frontend

```powershell
Set-Location 'E:\ecovision.ai-main\frontend'
npm ci
```

No frontend API URL override is required for local development: Vite proxies `/api` to `http://localhost:5000`.

### 3. Start both servers

Open two terminals in VS Code.

**Terminal 1 — backend**

```powershell
Set-Location 'E:\ecovision.ai-main\backend'
.\venv\Scripts\python.exe -m flask --app run.py run --host 127.0.0.1 --port 5000
```

**Terminal 2 — frontend**

```powershell
Set-Location 'E:\ecovision.ai-main\frontend'
npm run dev
```

Open `http://localhost:5173`. The Flask API is at `http://localhost:5000`; stop either server with `Ctrl+C` in its terminal.

### Use the camera from a phone on your Wi-Fi

Vite listens on `0.0.0.0`, so the laptop's LAN address can load the app. However, mobile browsers block camera access
on plain HTTP IP addresses such as `http://192.168.0.106:5173`; `getUserMedia` requires a secure context. Configure a
trusted local HTTPS certificate before using the camera from a phone:

1. Install [mkcert](https://github.com/FiloSottile/mkcert) on the laptop.
2. In the frontend folder, create and trust a local certificate for the laptop's current LAN IP:

   ```powershell
   Set-Location 'E:\ecovision.ai-main\frontend'
   mkcert -install
   mkcert -cert-file dev-cert.pem -key-file dev-key.pem 192.168.0.106 localhost 127.0.0.1
   ```

3. Add these entries to `frontend\.env.local` (replace the IP if it changes):

   ```text
   DEV_HTTPS_CERT=E:\ecovision.ai-main\frontend\dev-cert.pem
   DEV_HTTPS_KEY=E:\ecovision.ai-main\frontend\dev-key.pem
   ```

4. Restart Vite and open `https://192.168.0.106:5173` on the phone. The certificate authority created by mkcert
   must also be installed and trusted by the phone's browser; its root certificate is in the folder printed by
   `mkcert -CAROOT`. Keep the private key and root CA private.

The Vite `/api` proxy still forwards requests to the laptop's Flask server. A phone and laptop must be on the same
network, and the laptop firewall must allow inbound traffic to port 5173. If HTTPS is not configured, use the camera
on `http://localhost:5173` from the laptop instead.

### Troubleshooting

- **`flask` is not recognized:** run Flask through the virtual-environment interpreter as shown above; do not rely on global PATH.
- **Model not found / “Model not loaded”:** check that `ml\saved_models\waste_classifier_10class_retrained_candidate.keras` and its matching `_metadata.json` exist, and that `.env` has the matching `MODEL_PATH`.
- **Model says “Not sure” or confidence is low:** the ten-class classifier abstains when its score or top-two gap misses the configured threshold. The model service uses scores from 0–1; persisted prediction API responses serialize both the main and top-prediction confidences as 0–100 percentages.
- **TensorFlow GPU warning:** expected on native Windows with this TensorFlow build; inference/training use CPU.
- **Database migration fails:** confirm the local MySQL/MariaDB service is running, the database exists, and `DATABASE_URL` in `backend\.env` is correct.
- **Port already in use:** stop the process using the port or choose another backend port and update `frontend\vite.config.ts` to match.
- **Frontend cannot reach API:** start Flask first and confirm the Vite proxy target remains `http://localhost:5000`.
- **Training says dataset not found:** the local dataset path is `ml\datasets\trashnet`; see [ml/README_DATASET.md](./ml/README_DATASET.md). Training defaults to a separate candidate file and refuses to overwrite existing outputs unless `--overwrite` is supplied.

### Publish the complete project to GitHub

The project source and selected ten-class model are in this repository; raw datasets, local configuration, uploads,
virtual environments, and development certificates are excluded by `.gitignore`. The dataset source review records
unresolved image provenance for some training data. Before making a repository public, confirm that you have the
right to redistribute the trained model weights as well as the source. Do not upload the raw dataset folders.

1. On GitHub, create a new **empty** repository. Do not initialize it with a README, license, or `.gitignore`.
2. In PowerShell, initialize and inspect the local project. Review the staged file list before committing:

   ```powershell
   Set-Location 'E:\ecovision.ai-main'
   git init -b main
   git status --short --ignored
   git add .
   git status --short
   git diff --cached --stat
   git diff --cached --name-only
   ```

   Confirm that `backend\.env`, `backend\instance`, `uploads`, `venv`, `node_modules`, camera certificate files, and
   `ml\datasets` are not staged. Check the source-license notes in
   [ml/datasets/dataset_sources.md](./ml/datasets/dataset_sources.md) before publishing the model.
3. If the staged files are correct, commit and connect the empty GitHub repository (replace both placeholders):

   ```powershell
   git commit -m "Initial EcoVision project"
   git remote add origin https://github.com/<YOUR-USERNAME>/<REPOSITORY-NAME>.git
   git push -u origin main
   ```

   Authenticate through Git Credential Manager or GitHub's browser prompt. Never put a personal access token in a
   command, source file, or `.env`.
4. On another computer, use **Code → Download ZIP** or `git clone`, then follow the setup instructions above. The
   checked-in model means inference does not require training or downloading the private/local dataset. Re-training
   requires separately obtaining the datasets and verifying their licences and provenance.

---

## API Documentation

### Authentication
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | /api/auth/register | Register new user |
| POST | /api/auth/login | Login and get JWT |
| GET | /api/auth/profile | Get current user profile |
| PUT | /api/auth/profile | Update profile |
| POST | /api/auth/change-password | Change password |

### Waste Prediction
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | /api/predict/image | Classify uploaded waste image |
| POST | /api/predict/frame | Classify camera frame |
| GET | /api/predict/ | List user's predictions |
| DELETE | /api/predict/{id} | Delete prediction |

### Recycling Centres
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | /api/centres/ | List centres (filterable by city/material) |
| GET | /api/centres/nearby | Find centres by lat/lon |
| GET | /api/centres/{id} | Get centre details |
| POST | /api/centres/favourites | Save centre to favourites |

### Admin (requires admin role)
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | /api/admin/dashboard | Admin statistics |
| GET/PUT/DELETE | /api/admin/users/{id} | Manage users |
| POST/PUT/DELETE | /api/admin/centres/{id} | Manage recycling centres |

---

## Optional Services

Email and SMS delivery were removed from the UI at the client's request (in-app + browser push only).

| Feature | Setting (backend `.env`) | Without it |
|---|---|---|
| Google Places results on the map (ratings, more shops) | `GOOGLE_PLACES_API_KEY` (Places API (New) enabled) | OpenStreetMap + verified EcoVision centres only |
| Browser/phone push | `VAPID_*` (auto-generated if empty) — needs HTTPS in production | — |
| Production secrets | `SECRET_KEY`, `JWT_SECRET_KEY` (**required**: the app refuses to start in production with the defaults) | — |
| Daily reminder notifications | cron: `0 18 * * * cd backend && flask send-daily-reminders` | Reminders appear only when the user opens the app |

Users can also **Suggest a place** (e.g. a local kabadiwala) from the map; it stays hidden until an admin
verifies it under *Admin → Recycling Centres → Pending*.

## Admin Console

`/admin` (admin role only), same green design as the user app. Primary menu: Dashboard · User Management ·
AI Predictions · AI Model Management (versions, evaluation report with precision/recall/F1 + confusion matrix,
live switching) · Waste Categories · Recycling Centres · User Corrections (approve/reject with note, curated dataset) ·
Analytics & Reports (date ranges, CSV export) · System Health (live checks, deep inference check) · Settings
(AI thresholds, upload limit). More: Notifications (admin alert inbox) · Audit Logs · Broadcast · Quiz Questions ·
Community Moderation.

## Running Tests

```powershell
Set-Location 'E:\ecovision.ai-main\backend'
.\venv\Scripts\python.exe -m pytest ..\tests\backend -q
```

End-to-end tests require both servers to be running and Playwright installed. Do not run the old v3 evaluation command: its model weights and `merged_v3` dataset are absent.

## AI Model Notes

- **Configured model:** `ml/saved_models/waste_classifier_10class_retrained_candidate.keras`, MobileNetV2, 224×224 RGB, with ten classes in metadata order: battery, cardboard, glass, metal, organic, paper, plastic, rubber, textile, trash.
- **Training data:** 10,738 unique usable images across all ten classes: 3,112 battery, 864 cardboard, 918 glass, 1,199 metal, 847 organic, 1,094 paper, 1,401 plastic, 353 rubber, 318 textile, and 632 trash. The manifest split contains 7,516 training, 1,611 validation, and 1,611 held-out test images.
- **Evaluation:** the matching three-view report records 86.1% accuracy, 98.93% battery recall, and 100% rubber recall on a 1,611-image held-out test split. Validation-only calibration accepts 72.63% of images at 97.01% accuracy; these metrics do not guarantee every photo will be recognized correctly. A documented hard battery example still scores metal at 42.8%, so it is returned as uncertain instead of receiving a metal recommendation.
- **Uncertainty handling:** the model's calibrated gates are 0.75 confidence and 0.10 top-two margin; lower-confidence cases can return `uncertain`. No matching OOD artifact is present for the configured model, so do not claim OOD filtering is active.
- See [docs/03_ai_model.md](./docs/03_ai_model.md) for verified local model and dataset status.
- See the [local setup audit](./docs/local-setup-audit.md) and [dataset source review](./ml/datasets/dataset_sources.md) for remaining blockers.
- **TensorFlow version:** the models are saved with Keras 3.15 — use `tensorflow-cpu==2.21.0` (pinned in requirements).
- The application never fabricates predictions; if the model cannot load, users are told explicitly.


## Important Disclaimers

1. **Recycling guidance** is general information based on common recycling practices. Always verify with your local council as requirements vary significantly by location.

2. **Environmental impact figures** are estimates using documented assumptions (see `/api/environmental/summary` response for methodology notes). They are not certified measurements.

3. **Recycling centre data** shows the source and verification date for each listing. Unverified centres are clearly labelled. Always confirm current operating hours and accepted materials before visiting.

4. **AI predictions** show confidence scores. Users are advised to upload clear, well-lit images for best results.

---

## License

This project is developed for academic purposes under the Master's in Information Technology programme.

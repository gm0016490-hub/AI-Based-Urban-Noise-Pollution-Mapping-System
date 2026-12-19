# AI-Based Noise Pollution Mapping and Analysis System

A full-stack academic research prototype that combines a supplied 1,000-record urban noise dataset, ML models, a Flask REST backend, SQLite persistence, browser microphone/GPS capture, an interactive Leaflet map, analytics, and administrator tools.

## Architecture

- **Frontend:** HTML5, CSS3, JavaScript, Leaflet.js, Chart.js
- **Backend:** Python 3.10+, Flask REST API
- **ML:** scikit-learn Random Forest classifiers and Gradient Boosting regression; MFCC feature extraction
- **Database:** SQLite (`database/noise_pollution.db`)
- **Sensors:** Browser microphone (`getUserMedia`) and Geolocation API

## Project structure

```text
Urban_Noise_System/
├── backend/
│   ├── app.py                 # Flask routes, auth, APIs, sensor inference
│   ├── templates/             # Home, auth, dashboard, monitor, map, analytics, admin
│   └── static/                # CSS and supplied sample dashboard assets
├── data/urban_noise_data_1000.csv
├── models/                    # Trained scikit-learn model artifacts
├── results/                   # CV metrics, charts, dashboard export
├── database/                  # SQLite database is created on first run
├── dashboard/                 # Standalone research dataset dashboard
├── noise_system.py            # Train/evaluate/export ML models and analytics
├── predict.py                 # CLI inference example
├── requirements.txt
└── README.md
```

## Install and run (Windows)

Install Python 3.10 or later. Open a terminal in this folder:

```powershell
py -3 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The ZIP includes trained model files. To retrain and regenerate metrics/figures:

```powershell
python noise_system.py
```

Start the web app:

```powershell
python backend/app.py
```

Open **http://127.0.0.1:5000**. Microphone and GPS permissions are supported on localhost; public deployment requires HTTPS.

## Development administrator

- Email: `admin@noise.local`
- Password: `Admin@12345`

This is a development-only account. Set environment variables before first database creation:

```powershell
$env:NOISE_ADMIN_PASSWORD = "Use-A-Strong-Unique-Password"
$env:NOISE_SECRET_KEY = "Use-A-Long-Random-Secret"
python backend/app.py
```

If the SQLite database has already been created, changing `NOISE_ADMIN_PASSWORD` will not update its existing password. For a fresh demo database, stop the server and delete `database/noise_pollution.db`, then restart. Do not delete it if you need to preserve collected records.

## Features and routes

| Page/API | Purpose |
|---|---|
| `/` | Project landing page |
| `/register`, `/login`, `/logout` | User authentication |
| `/dashboard` | Personal summary and latest observations |
| `/monitor` | Capture 5-second microphone audio + GPS; MFCC inference |
| `/map` | Leaflet map with sample dataset and user's own readings |
| `/analytics` | Category chart, seven-day observation trend and recent records |
| `/admin` | Admin user and measurement management |
| `GET /api/summary` | Dashboard statistics |
| `GET /api/map-data` | Map markers (sample dataset + permitted user records) |
| `POST /api/audio-predict` | Extract MFCCs, predict risk/dB/source, store prediction |
| `POST /api/predict` | Inference from supplied five MFCC values |
| `GET/POST /api/measurements` | Read or save a manual sensor observation |
| `DELETE /api/measurement/<id>` | Delete own measurement (admin can delete any) |
| `GET /api/health` | Basic health check |

## Test workflow

1. Register a normal user and log in.
2. Open **Monitor** and allow microphone and location permissions.
3. Select the zone type and record for five seconds.
4. Review the model output and measurement ID.
5. Open **Map** to see the saved observation (blue marker for uncalibrated/model-estimated readings).
6. Open **Analytics** to inspect your saved observations.
7. Log in as the development admin to manage users and delete readings.
8. Open the supplied sample dataset dashboard separately to explore the research dataset.

## Scientific interpretation and limitations

1. A standard browser microphone provides digital audio samples, not calibrated sound pressure level. The system extracts five MFCC features from the recording and uses the supplied trained models to estimate dB and noise risk. The estimate is **not calibrated dB(A)**.
2. The app stores ML estimates with `calibrated=0`; the API rejects user-submitted calibrated flags because this prototype has no calibration-verification workflow. The dashboard excludes estimates from calibrated dB averages. It does not fabricate a real-time dB measurement.
3. The sample CSV is a research/demo dataset and is visually labelled as sample data. It is not a live sensor stream.
4. The trained models were built from the supplied dataset. Their performance on different phone microphones, cities, acoustic environments, or unseen zones is not guaranteed. Recalibration and external validation are required.
5. The risk classifier and dB regressor predict from MFCC and time/zone context. The source classifier uses predicted dB plus MFCCs. Outputs should be interpreted as model estimates, not ground truth.
6. CPCB ambient limits vary by zone and day/night. This prototype's comparison is indicative because its smartphone-derived dB estimate is not calibrated. Do not use it for legal enforcement or compliance certification.
7. Browser audio is processed in memory and is not written to disk. The app stores the derived estimate, category, timestamp, and GPS coordinates. Obtain informed consent before collecting location/audio-derived information.

## Security and production deployment checklist

This is a local academic prototype, not a hardened production service. Before deployment: use HTTPS and a production WSGI server; set strong secrets; add CSRF protection to form actions; add API rate limiting and request-size limits; implement email verification/password reset; review retention and consent; add audit logs, backups, database migrations, and secure admin provisioning; pin dependencies and scan model artifacts. Do not expose the development admin password.

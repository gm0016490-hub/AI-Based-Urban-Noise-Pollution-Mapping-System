# Full-stack implementation guide

This package includes the original dataset and trained ML models plus a Flask/SQLite web application. See `README.md` for complete installation, feature, test, and scientific limitation details.

## Main modules delivered
- Authentication: registration, login, logout, hashed passwords, session-protected routes.
- Database: users, measurements, predictions; created automatically on first run.
- Sensors: browser microphone capture and GPS via browser APIs.
- Audio ML: server-side MFCC extraction, Random Forest risk classification, Gradient Boosting dB estimation, noise-source classification.
- Mapping: Leaflet markers for sample dataset and the signed-in user's own readings.
- Analytics: summary metrics, category distribution, daily trend and recent observations.
- Administration: user listing, role changes, measurement deletion.

## Important measurement distinction
Browser microphone samples are not calibrated sound pressure levels. This implementation stores the audio-derived ML dB estimate with `calibrated=0`, and labels it as an estimate. Sample CSV readings are labelled as sample dataset. A calibrated sound-level meter and documented calibration procedure are needed for defensible dB(A) measurements.

"""
Score one smartphone noise reading.

Examples
  Calibrated phone (dB known):
    python predict.py --db 88.8 --zone Industrial --hour 23 --mfcc -87.43 104.54 -34.7 32.41 -16.74
  Uncalibrated phone (no dB, audio features only):
    python predict.py --zone Residential --hour 2 --mfcc -190 60 -10 15 -5
"""
import argparse
from pathlib import Path
import joblib, pandas as pd
from noise_system import risk_from_db, CPCB, MFCC

M = Path(__file__).parent / "models"
ap = argparse.ArgumentParser()
ap.add_argument("--zone", required=True, choices=list(CPCB))
ap.add_argument("--hour", type=int, required=True)
ap.add_argument("--mfcc", type=float, nargs=5, required=True, metavar=("M1", "M2", "M3", "M4", "M5"))
ap.add_argument("--db", type=float, help="calibrated decibel reading, if available")
a = ap.parse_args()

night = int(a.hour >= 22 or a.hour < 6)
row = {f"mfcc_{i+1}": v for i, v in enumerate(a.mfcc)}
row.update(zone_type=a.zone, hour=a.hour, is_night=night)
X = pd.DataFrame([row])
limit = CPCB[a.zone][night]

if a.db is not None:
    risk, how = risk_from_db([a.db])[0], "calibrated dB threshold rule"
    db_used = a.db
else:
    risk = joblib.load(M / "risk_classifier_no_db.pkl").predict(X)[0]
    db_used = float(joblib.load(M / "db_regressor.pkl").predict(X)[0])
    how = "ML estimate from audio features (no dB supplied)"

src = joblib.load(M / "source_classifier.pkl").predict(pd.DataFrame([{"decibel_db": db_used, **{k: row[k] for k in MFCC}}]))[0]
print(f"Risk level    : {risk}   ({how})")
print(f"Level         : {db_used:.1f} dB{' (estimated)' if a.db is None else ''}")
print(f"CPCB limit    : {limit} dB ({'night' if night else 'day'}, {a.zone}) -> {'EXCEEDS by %.1f dB' % (db_used-limit) if db_used > limit else 'within limit'}")
print(f"Noise source  : {src}")

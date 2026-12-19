"""
AI-Based Noise Pollution Mapping and Analysis System
Smartphone sensor data (dB + MFCC audio features + GPS) -> urban noise monitoring.

Run:  python noise_system.py
Outputs: models/*.pkl, results/metrics.json, results/figures/*.png, results/dashboard_data.json

Design note (important): in this dataset the risk label is defined by decibel
thresholds (<55 Safe, 55-70 Moderate, 70-85 High, >=85 Critical). Using decibel_db
as a feature to predict risk is target leakage, so the system is split in 3 modules:
  1. Calibrated path   : dB -> risk via the threshold rule (exact, no ML needed)
  2. Uncalibrated path : ML estimates risk from audio features (MFCC) + context,
                         for phones whose microphone gain is unknown
  3. Source recognition: ML identifies WHAT is making the noise (source classifier)
plus spatial hotspot clustering and CPCB-limit compliance analysis.
"""
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd, joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.model_selection import (StratifiedKFold, KFold, GroupKFold, cross_val_predict,
                                     train_test_split)
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix, mean_absolute_error,
                             r2_score, classification_report, ConfusionMatrixDisplay)
from sklearn.cluster import DBSCAN
warnings.filterwarnings("ignore")

ROOT = Path(__file__).parent
DATA, MODELS, RES, FIG = ROOT/"data", ROOT/"models", ROOT/"results", ROOT/"results/figures"
SEED = 42
RISK_ORDER = ["Safe", "Moderate", "High", "Critical"]
MFCC = [f"mfcc_{i}" for i in range(1, 6)]
# CPCB (India) ambient noise limits in dB(A): (day 06-22h, night 22-06h)
CPCB = {"Industrial": (75, 70), "Commercial": (65, 55), "Residential": (55, 45), "Silence_Zone": (50, 40)}


def risk_from_db(db):
    """Calibrated rule used to label the data."""
    return pd.cut(pd.Series(db), [-np.inf, 55, 70, 85, np.inf], right=False, labels=RISK_ORDER).astype(str).values


def load():
    df = pd.read_csv(DATA/"urban_noise_data_1000.csv", parse_dates=["timestamp"])
    df["hour"] = df.timestamp.dt.hour
    df["is_night"] = ((df.hour >= 22) | (df.hour < 6)).astype(int)
    df["weekday"] = df.timestamp.dt.dayofweek
    df["limit_db"] = [CPCB[z][n] for z, n in zip(df.zone_type, df.is_night)]
    df["exceed_db"] = df.decibel_db - df.limit_db
    return df


def prep(num, cat):
    return ColumnTransformer([("num", StandardScaler(), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])


def rf(): return RandomForestClassifier(n_estimators=400, random_state=SEED, class_weight="balanced", n_jobs=-1)


def savefig(name):
    plt.tight_layout(); plt.savefig(FIG/name, dpi=140); plt.close()


def main():
    for d in (MODELS, FIG): d.mkdir(parents=True, exist_ok=True)
    df = load(); M = {}
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)

    # ---- 0. Leakage audit --------------------------------------------------
    rule_acc = accuracy_score(df.risk_level, risk_from_db(df.decibel_db))
    M["leakage_audit"] = {"threshold_rule_on_dB_accuracy": rule_acc,
                          "note": "risk_level is a deterministic function of decibel_db; ML with dB as input only relearns the rule."}

    # ---- 1. Noise-source recognition (MFCC + dB) ----------------------------
    src_feats = ["decibel_db"] + MFCC
    src_model = Pipeline([("p", prep(src_feats, [])), ("c", rf())])
    pred = cross_val_predict(src_model, df[src_feats], df.noise_source, cv=skf)
    labels = sorted(df.noise_source.unique())
    M["source_classifier"] = {"features": src_feats, "cv_accuracy": accuracy_score(df.noise_source, pred),
                              "cv_macro_f1": f1_score(df.noise_source, pred, average="macro"),
                              "report": classification_report(df.noise_source, pred, output_dict=True)}
    ConfusionMatrixDisplay(confusion_matrix(df.noise_source, pred, labels=labels), display_labels=labels).plot(
        xticks_rotation=30, cmap="Blues", colorbar=False)
    plt.title("Noise source recognition (5-fold CV)"); savefig("source_confusion.png")
    src_model.fit(df[src_feats], df.noise_source)
    joblib.dump(src_model, MODELS/"source_classifier.pkl")

    # ---- 2. Risk WITHOUT calibrated dB (uncalibrated phone path) -------------
    risk_num = MFCC + ["hour", "is_night"]; risk_cat = ["zone_type"]
    risk_feats = risk_num + risk_cat
    risk_model = Pipeline([("p", prep(risk_num, risk_cat)), ("c", rf())])
    pred_r = cross_val_predict(risk_model, df[risk_feats], df.risk_level, cv=skf)
    # Honest generalisation test: hold out entire locations
    pred_g = cross_val_predict(risk_model, df[risk_feats], df.risk_level, cv=GroupKFold(4), groups=df.location_name)
    # Regress dB from audio features, then apply threshold rule
    reg = Pipeline([("p", prep(risk_num, risk_cat)), ("r", GradientBoostingRegressor(random_state=SEED))])
    db_hat = cross_val_predict(reg, df[risk_feats], df.decibel_db, cv=KFold(5, shuffle=True, random_state=SEED))
    pred_reg = risk_from_db(db_hat)
    def ordinal_err(p): return float(np.mean(np.abs(pd.Series(p).map(RISK_ORDER.index).values - df.risk_level.map(RISK_ORDER.index).values) <= 1))
    M["risk_without_dB"] = {
        "features": risk_feats,
        "direct_classifier": {"cv_accuracy": accuracy_score(df.risk_level, pred_r),
                              "macro_f1": f1_score(df.risk_level, pred_r, average="macro"),
                              "within_one_level": ordinal_err(pred_r),
                              "leave_locations_out_accuracy": accuracy_score(df.risk_level, pred_g)},
        "dB_regression_then_rule": {"dB_MAE": mean_absolute_error(df.decibel_db, db_hat), "dB_R2": r2_score(df.decibel_db, db_hat),
                                    "risk_accuracy": accuracy_score(df.risk_level, pred_reg),
                                    "macro_f1": f1_score(df.risk_level, pred_reg, average="macro"),
                                    "within_one_level": ordinal_err(pred_reg)},
        "report": classification_report(df.risk_level, pred_r, output_dict=True)}
    ConfusionMatrixDisplay(confusion_matrix(df.risk_level, pred_r, labels=RISK_ORDER), display_labels=RISK_ORDER).plot(cmap="Oranges", colorbar=False)
    plt.title("Risk prediction WITHOUT dB (5-fold CV)"); savefig("risk_confusion.png")
    risk_model.fit(df[risk_feats], df.risk_level); reg.fit(df[risk_feats], df.decibel_db)
    joblib.dump(risk_model, MODELS/"risk_classifier_no_db.pkl"); joblib.dump(reg, MODELS/"db_regressor.pkl")
    # permutation-free importance from RF
    names = risk_model.named_steps["p"].get_feature_names_out()
    imp = pd.Series(risk_model.named_steps["c"].feature_importances_, index=[n.split("__")[1] for n in names]).sort_values()
    imp.tail(12).plot.barh(color="#2a6f97"); plt.title("Feature importance - risk model without dB"); savefig("risk_importance.png")

    # ---- 3. Hotspot clustering ---------------------------------------------
    hot = df[df.risk_level.isin(["High", "Critical"])]
    coords = np.radians(hot[["latitude", "longitude"]].values)
    lab = DBSCAN(eps=0.3/6371, min_samples=8, metric="haversine", algorithm="ball_tree").fit_predict(coords)
    hot = hot.assign(cluster=lab); hs = []
    for c, g in hot[hot.cluster >= 0].groupby("cluster"):
        hs.append({"id": int(c), "lat": g.latitude.mean(), "lon": g.longitude.mean(), "n": int(len(g)),
                   "mean_db": round(g.decibel_db.mean(), 1), "critical_share": round((g.risk_level == "Critical").mean(), 3),
                   "top_source": g.noise_source.mode()[0], "place": g.location_name.mode()[0]})
    hs.sort(key=lambda h: -h["mean_db"])
    M["hotspots"] = {"method": "DBSCAN, eps=300 m, min_samples=8 on High/Critical readings", "count": len(hs), "top": hs[:5]}

    # ---- 4. Compliance + temporal analysis ----------------------------------
    loc = df.groupby(["location_name", "zone_type"]).agg(
        lat=("latitude", "mean"), lon=("longitude", "mean"), n=("decibel_db", "size"), mean_db=("decibel_db", "mean"),
        p90_db=("decibel_db", lambda s: s.quantile(.9)), exceed_rate=("exceed_db", lambda s: (s > 0).mean()),
        critical_rate=("risk_level", lambda s: (s == "Critical").mean())).reset_index().round(3)
    loc["top_source"] = [df[df.location_name == l].noise_source.mode()[0] for l in loc.location_name]
    hourly = df.groupby("hour").decibel_db.mean().round(1)
    M["compliance"] = {"overall_exceed_rate": float((df.exceed_db > 0).mean()),
                       "night_exceed_rate": float((df[df.is_night == 1].exceed_db > 0).mean()),
                       "day_exceed_rate": float((df[df.is_night == 0].exceed_db > 0).mean()),
                       "by_zone": df.groupby("zone_type").apply(lambda g: float((g.exceed_db > 0).mean())).round(3).to_dict(),
                       "worst_locations": loc.sort_values("exceed_rate", ascending=False).head(3)[["location_name", "exceed_rate"]].to_dict("records")}
    fig, ax = plt.subplots(figsize=(8, 4)); ax.plot(hourly.index, hourly.values, marker="o", color="#bb3e03")
    ax.axvspan(22, 23.5, alpha=.1); ax.axvspan(-.5, 6, alpha=.1); ax.set_xlabel("Hour of day"); ax.set_ylabel("Mean dB"); ax.set_title("Average noise by hour (night shaded)")
    savefig("hourly_noise.png")
    loc.sort_values("mean_db").plot.barh(x="location_name", y="mean_db", legend=False, figsize=(8, 5), color="#005f73")
    plt.xlabel("Mean dB"); plt.ylabel(""); plt.title("Mean noise level by location"); savefig("location_noise.png")

    # ---- 5. Dashboard export ------------------------------------------------
    out = {"readings": df.assign(timestamp=df.timestamp.dt.strftime("%Y-%m-%d %H:%M"))[
               ["record_id", "location_name", "zone_type", "latitude", "longitude", "timestamp", "hour", "decibel_db", "noise_source", "risk_level", "limit_db"]].round(5).to_dict("records"),
           "locations": loc.to_dict("records"), "hotspots": hs, "cpcb": CPCB,
           "metrics": {"source_acc": M["source_classifier"]["cv_accuracy"], "risk_nodb_acc": M["risk_without_dB"]["direct_classifier"]["cv_accuracy"],
                       "risk_nodb_within1": M["risk_without_dB"]["direct_classifier"]["within_one_level"],
                       "reg_risk_acc": M["risk_without_dB"]["dB_regression_then_rule"]["risk_accuracy"],
                       "reg_mae": M["risk_without_dB"]["dB_regression_then_rule"]["dB_MAE"], "rule_acc": rule_acc}}
    (RES/"dashboard_data.json").write_text(json.dumps(out))
    (RES/"metrics.json").write_text(json.dumps(M, indent=2, default=float))
    print(json.dumps({k: M[k] for k in ["leakage_audit"]}, indent=1))
    print("Source classifier CV acc: %.3f  macro-F1 %.3f" % (M["source_classifier"]["cv_accuracy"], M["source_classifier"]["cv_macro_f1"]))
    print("Risk w/o dB:", json.dumps(M["risk_without_dB"]["direct_classifier"], indent=1))
    print("dB regression -> rule:", json.dumps(M["risk_without_dB"]["dB_regression_then_rule"], indent=1))
    print("Hotspots:", len(hs)); print("Compliance:", json.dumps(M["compliance"], indent=1))


if __name__ == "__main__":
    main()

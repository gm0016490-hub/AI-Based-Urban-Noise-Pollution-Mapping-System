import os, sqlite3, math, json, io, csv, secrets, hashlib
from datetime import datetime, timezone, timedelta
from functools import wraps
from pathlib import Path
from flask import Flask, request, jsonify, session, redirect, url_for, render_template, send_from_directory, flash
import numpy as np
import pandas as pd
import joblib
from scipy.fftpack import dct
from werkzeug.security import generate_password_hash, check_password_hash

BASE = Path(__file__).resolve().parents[1]
DB_PATH = BASE / "database" / "noise_pollution.db"
DASHBOARD_DATA = BASE / "results" / "dashboard_data.json"
MODELS = BASE / "models"
DATASET = BASE / "data" / "urban_noise_data_1000.csv"
CPCB = {"Industrial": (75, 70), "Commercial": (65, 55), "Residential": (55, 45), "Silence_Zone": (50, 40)}

def extract_mfcc_from_samples(samples, sample_rate, count=5):
    """Small dependency-light MFCC extractor. Input is mono float audio, not calibrated dB."""
    x = np.asarray(samples, dtype=np.float32).flatten()
    if sample_rate < 8000 or sample_rate > 96000:
        raise ValueError("Unsupported sample rate.")
    if x.size < int(sample_rate * 0.25):
        raise ValueError("Record at least 0.25 seconds of audio.")
    if not np.all(np.isfinite(x)):
        raise ValueError("Audio sample contains invalid values.")
    x = x - np.mean(x)
    # Resample by interpolation to 16 kHz for consistent features.
    target_rate = 16000
    if sample_rate != target_rate:
        old_t = np.arange(x.size) / float(sample_rate)
        new_n = max(1, int(x.size * target_rate / sample_rate))
        new_t = np.arange(new_n) / float(target_rate)
        x = np.interp(new_t, old_t, x).astype(np.float32)
    pre = np.append(x[0], x[1:] - 0.97 * x[:-1])
    frame_len, hop = 400, 160
    if len(pre) < frame_len: pre = np.pad(pre, (0, frame_len-len(pre)))
    frames = np.stack([pre[i:i+frame_len] for i in range(0, len(pre)-frame_len+1, hop)])
    frames *= np.hamming(frame_len).astype(np.float32)
    nfft = 512
    power = (np.abs(np.fft.rfft(frames, n=nfft)) ** 2) / nfft
    def hz_to_mel(h): return 2595.0 * np.log10(1.0 + h / 700.0)
    def mel_to_hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mel_pts = np.linspace(hz_to_mel(0), hz_to_mel(8000), 28)
    bins = np.floor((nfft+1) * mel_to_hz(mel_pts) / target_rate).astype(int)
    fb = np.zeros((26, nfft//2+1), dtype=np.float32)
    for m in range(1, 27):
        left, center, right = bins[m-1], bins[m], bins[m+1]
        for k in range(left, center): 
            if center > left: fb[m-1,k] = (k-left)/(center-left)
        for k in range(center, right):
            if right > center: fb[m-1,k] = (right-k)/(right-center)
    energies = np.maximum(power @ fb.T, 1e-10)
    coeff = dct(np.log(energies), type=2, axis=1, norm="ortho")[:, 1:count+1]
    return np.mean(coeff, axis=0).astype(float).tolist()

def load_models():
    required = ["risk_classifier_no_db.pkl", "db_regressor.pkl", "source_classifier.pkl"]
    if not all((MODELS / f).exists() for f in required):
        return None
    return {
        "risk": joblib.load(MODELS / required[0]),
        "db": joblib.load(MODELS / required[1]),
        "source": joblib.load(MODELS / required[2])
    }
app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["SECRET_KEY"] = os.environ.get("NOISE_SECRET_KEY") or secrets.token_hex(32)
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = os.environ.get("NOISE_COOKIE_SECURE", "").lower() in ("1", "true", "yes")

def csrf_token():
    token = session.get("csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["csrf_token"] = token
    return token

@app.context_processor
def inject_csrf():
    return {"csrf_token": csrf_token()}

@app.before_request
def enforce_csrf():
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        supplied = request.headers.get("X-CSRF-Token") or request.form.get("csrf_token")
        if not supplied or not secrets.compare_digest(supplied, csrf_token()):
            if request.is_json:
                return jsonify({"error": "Invalid or missing CSRF token."}), 403
            return ("Invalid or missing CSRF token.", 403)

def db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con

def audit(action, target_type=None, target_id=None, details=None):
    with db() as con:
        con.execute("""INSERT INTO audit_log(actor_user_id,action,target_type,target_id,details,created_at)
            VALUES(?,?,?,?,?,?)""",
            (session.get("user_id"), action, target_type, target_id, details,
             datetime.now(timezone.utc).isoformat()))

def init_db():
    DB_PATH.parent.mkdir(exist_ok=True)
    with db() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS users(
          id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
          email TEXT NOT NULL UNIQUE, password_hash TEXT NOT NULL,
          role TEXT NOT NULL DEFAULT 'user', created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS measurements(
          id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER,
          timestamp TEXT NOT NULL, latitude REAL NOT NULL, longitude REAL NOT NULL,
          decibel_db REAL, level_type TEXT NOT NULL,
          noise_category TEXT NOT NULL, source TEXT NOT NULL DEFAULT 'smartphone',
          calibrated INTEGER NOT NULL DEFAULT 0, audio_level REAL,
          FOREIGN KEY(user_id) REFERENCES users(id)
        );
        CREATE TABLE IF NOT EXISTS predictions(
          id INTEGER PRIMARY KEY AUTOINCREMENT, measurement_id INTEGER,
          predicted_category TEXT NOT NULL, predicted_db REAL,
          model_name TEXT NOT NULL, created_at TEXT NOT NULL,
          FOREIGN KEY(measurement_id) REFERENCES measurements(id)
        );
        CREATE TABLE IF NOT EXISTS password_reset_tokens(
          id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL,
          token_hash TEXT NOT NULL, expires_at TEXT NOT NULL, used_at TEXT,
          FOREIGN KEY(user_id) REFERENCES users(id)
        );
        CREATE TABLE IF NOT EXISTS audit_log(
          id INTEGER PRIMARY KEY AUTOINCREMENT, actor_user_id INTEGER,
          action TEXT NOT NULL, target_type TEXT, target_id INTEGER,
          details TEXT, created_at TEXT NOT NULL
        );
        """)
        columns = {row["name"] for row in con.execute("PRAGMA table_info(measurements)").fetchall()}
        if "request_id" not in columns:
            con.execute("ALTER TABLE measurements ADD COLUMN request_id TEXT")
        con.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_measurements_request_user ON measurements(user_id, request_id)")
        # Create an administrator only from explicitly supplied bootstrap credentials.
        if not con.execute("SELECT id FROM users WHERE role='admin'").fetchone():
            bootstrap_email = os.environ.get("NOISE_ADMIN_EMAIL", "").strip().lower()
            bootstrap_password = os.environ.get("NOISE_ADMIN_PASSWORD", "")
            if bootstrap_email and "@" in bootstrap_email and len(bootstrap_password) >= 12:
                con.execute("INSERT INTO users(name,email,password_hash,role,created_at) VALUES(?,?,?,?,?)",
                            ("Administrator", bootstrap_email,
                             generate_password_hash(bootstrap_password),
                             "admin", datetime.now(timezone.utc).isoformat()))

def category(db_value):
    if db_value is None: return "Uncalibrated"
    if db_value < 55: return "Low Noise"
    if db_value < 70: return "Moderate Noise"
    if db_value < 85: return "High Noise"
    return "Very High Noise"

def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not session.get("user_id"): return redirect(url_for("login"))
        return fn(*args, **kwargs)
    return wrapper

def admin_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not session.get("user_id") or session.get("role") != "admin":
            return ("Admin access required", 403)
        return fn(*args, **kwargs)
    return wrapper

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/register", methods=["GET","POST"])
def register():
    if request.method == "POST":
        name, email, password = (request.form.get(k,"").strip() for k in ("name","email","password"))
        if not name or "@" not in email or len(password) < 8:
            flash("Enter a name, valid email and password of at least 8 characters.")
        else:
            try:
                with db() as con:
                    con.execute("INSERT INTO users(name,email,password_hash,created_at) VALUES(?,?,?,?)",
                                (name,email.lower(),generate_password_hash(password),datetime.now(timezone.utc).isoformat()))
                flash("Registration successful. Please log in.")
                return redirect(url_for("login"))
            except sqlite3.IntegrityError:
                flash("That email is already registered.")
    return render_template("auth.html", mode="register")

@app.route("/login", methods=["GET","POST"])
def login():
    if request.method == "POST":
        email, password = request.form.get("email","").lower().strip(), request.form.get("password","")
        with db() as con: user = con.execute("SELECT * FROM users WHERE email=?",(email,)).fetchone()
        if user and check_password_hash(user["password_hash"],password):
            session.clear()
            csrf_token()
            session["user_id"]=user["id"]; session["name"]=user["name"]; session["role"]=user["role"]
            return redirect(url_for("dashboard"))
        flash("Incorrect email or password.")
    return render_template("auth.html", mode="login")

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("home"))

@app.route("/forgot-password", methods=["GET","POST"])
def forgot_password():
    if request.method == "POST":
        email = request.form.get("email","").strip().lower()
        with db() as con:
            user = con.execute("SELECT id,email FROM users WHERE email=?", (email,)).fetchone()
        if user:
            raw_token = secrets.token_urlsafe(32)
            token_hash = hashlib.sha256(raw_token.encode()).hexdigest()
            expires = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
            with db() as con:
                con.execute("UPDATE password_reset_tokens SET used_at=? WHERE user_id=? AND used_at IS NULL",
                            (datetime.now(timezone.utc).isoformat(), user["id"]))
                con.execute("INSERT INTO password_reset_tokens(user_id,token_hash,expires_at) VALUES(?,?,?)",
                            (user["id"],token_hash,expires))
            flash("If that account exists, password reset instructions have been prepared.")
            if os.environ.get("NOISE_RESET_LINKS", "").lower() in ("1","true","yes"):
                flash(url_for("reset_password", token=raw_token, _external=True))
        else:
            flash("If that account exists, password reset instructions have been prepared.")
    return render_template("auth.html", mode="forgot")

@app.route("/reset-password/<token>", methods=["GET","POST"])
def reset_password(token):
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    with db() as con:
        record = con.execute("""SELECT r.id,r.user_id,r.expires_at,r.used_at
            FROM password_reset_tokens r WHERE r.token_hash=?""",(token_hash,)).fetchone()
    valid = bool(record and record["used_at"] is None and
                 datetime.fromisoformat(record["expires_at"]) > datetime.now(timezone.utc))
    if not valid:
        flash("This password reset link is invalid or has expired.")
        return redirect(url_for("login"))
    if request.method == "POST":
        password = request.form.get("password","")
        if len(password) < 8:
            flash("Password must be at least 8 characters.")
        else:
            with db() as con:
                con.execute("UPDATE users SET password_hash=? WHERE id=?",
                            (generate_password_hash(password), record["user_id"]))
                con.execute("UPDATE password_reset_tokens SET used_at=? WHERE id=?",
                            (datetime.now(timezone.utc).isoformat(), record["id"]))
            flash("Password updated. Please log in.")
            return redirect(url_for("login"))
    return render_template("auth.html", mode="reset")

@app.route("/dashboard")
@login_required
def dashboard():
    return render_template("dashboard.html", name=session.get("name"), role=session.get("role"))

@app.route("/monitor")
@login_required
def monitor():
    return render_template("monitor.html")

@app.route("/api/measurements", methods=["GET","POST"])
@login_required
def measurements():
    if request.method == "POST":
        d = request.get_json(silent=True) or {}
        try:
            lat, lon = float(d["latitude"]), float(d["longitude"])
            if not (-90 <= lat <= 90 and -180 <= lon <= 180): raise ValueError()
            calibrated = bool(d.get("calibrated", False))
            if calibrated:
                raise ValueError("This prototype cannot verify calibration. Save only uncalibrated sensor observations.")
            dbv = None
            audio_level = d.get("audio_level")
            audio_level = float(audio_level) if audio_level is not None else None
            cat = category(dbv)
            source = "smartphone_calibrated" if calibrated else "smartphone_uncalibrated"
            with db() as con:
                cur = con.execute("""INSERT INTO measurements
                (user_id,timestamp,latitude,longitude,decibel_db,level_type,noise_category,source,calibrated,audio_level)
                VALUES(?,?,?,?,?,?,?,?,?,?)""",
                (session["user_id"],datetime.now(timezone.utc).isoformat(),lat,lon,dbv,
                 "dB(A)" if calibrated else "relative microphone level",cat,source,int(calibrated),audio_level))
                mid = cur.lastrowid
            audit("create_manual_measurement","measurement",mid,"Uncalibrated sensor observation")
            return jsonify({"ok":True,"id":mid,"category":cat,
                            "message":"Calibrated dB(A) saved." if calibrated else
                            "Uncalibrated microphone level saved; it is not a dB reading."}),201
        except (KeyError,TypeError,ValueError):
            return jsonify({"error":"Invalid coordinates or measurement. Check values and try again."}),400
    with db() as con:
        if session.get("role") == "admin":
            rows = con.execute("SELECT * FROM measurements ORDER BY id DESC LIMIT 500").fetchall()
        else:
            rows = con.execute("SELECT * FROM measurements WHERE user_id=? ORDER BY id DESC LIMIT 500", (session["user_id"],)).fetchall()
    return jsonify([dict(r) for r in rows])

@app.route("/api/summary")
@login_required
def summary():
    with db() as con:
        scope = "" if session.get("role") == "admin" else " WHERE user_id=?"
        args = () if session.get("role") == "admin" else (session["user_id"],)
        row = con.execute("SELECT COUNT(*) n, AVG(CASE WHEN calibrated=1 THEN decibel_db END) avg_db, MAX(CASE WHEN calibrated=1 THEN decibel_db END) max_db, COUNT(DISTINCT printf('%.3f,%.3f',latitude,longitude)) locations FROM measurements" + scope, args).fetchone()
        cats = con.execute("SELECT noise_category,COUNT(*) n FROM measurements" + scope + " GROUP BY noise_category", args).fetchall()
        recent = con.execute("SELECT id,timestamp,decibel_db,noise_category,latitude,longitude,calibrated,source FROM measurements" + scope + " ORDER BY id DESC LIMIT 100", args).fetchall()
    return jsonify({"count":row["n"],"avg_db":row["avg_db"],"max_db":row["max_db"],
                    "locations":row["locations"],"categories":[dict(x) for x in cats],"recent":[dict(x) for x in recent]})

@app.route("/api/sample-dashboard")
@login_required
def sample_dashboard():
    if DASHBOARD_DATA.exists():
        return send_from_directory(DASHBOARD_DATA.parent, DASHBOARD_DATA.name)
    return jsonify({"readings":[],"locations":[],"hotspots":[],"cpcb":{},"metrics":{}})


@app.route("/map")
@login_required
def map_page():
    return render_template("map.html")

@app.route("/analytics")
@login_required
def analytics():
    return render_template("analytics.html")

@app.route("/api/map-data")
@login_required
def map_data():
    records = []
    if DATASET.exists():
        try:
            df = pd.read_csv(DATASET)
            for _, r in df.iterrows():
                records.append({
                    "latitude": float(r.latitude), "longitude": float(r.longitude),
                    "db": float(r.decibel_db), "category": str(r.risk_level),
                    "source": str(r.noise_source), "place": str(r.location_name),
                    "timestamp": str(r.timestamp), "data_type": "Sample dataset",
                    "calibrated": True
                })
        except Exception:
            records = []
    with db() as con:
        if session.get("role") == "admin":
            rows = con.execute("SELECT latitude,longitude,decibel_db,noise_category,source,timestamp,calibrated FROM measurements ORDER BY id DESC LIMIT 1000").fetchall()
        else:
            rows = con.execute("SELECT latitude,longitude,decibel_db,noise_category,source,timestamp,calibrated FROM measurements WHERE user_id=? ORDER BY id DESC LIMIT 1000", (session["user_id"],)).fetchall()
    for r in rows:
        records.append({
            "latitude": r["latitude"], "longitude": r["longitude"],
            "db": r["decibel_db"], "category": r["noise_category"],
            "source": r["source"], "place": "User measurement",
            "timestamp": r["timestamp"], "data_type": "User measurement",
            "calibrated": bool(r["calibrated"])
        })
    return jsonify({"records": records, "sample_count": sum(x["data_type"]=="Sample dataset" for x in records),
                    "user_count": sum(x["data_type"]=="User measurement" for x in records)})

@app.route("/api/predict", methods=["POST"])
@login_required
def predict_api():
    payload = request.get_json(silent=True) or {}
    try:
        zone = payload.get("zone_type", "Residential")
        if zone not in CPCB: raise ValueError("Select a valid zone type.")
        hour = int(payload.get("hour", datetime.now().hour))
        if not 0 <= hour <= 23: raise ValueError("Hour must be between 0 and 23.")
        mfcc = payload.get("mfcc")
        if not isinstance(mfcc, list) or len(mfcc) != 5: raise ValueError("Five MFCC values are required.")
        mfcc = [float(v) for v in mfcc]
        if not np.all(np.isfinite(mfcc)): raise ValueError("Audio features must be finite.")
        models = load_models()
        if models is None: return jsonify({"error":"ML models are missing. Run python noise_system.py first."}),503
        night = int(hour >= 22 or hour < 6)
        row = {f"mfcc_{i+1}": v for i,v in enumerate(mfcc)}
        row.update(zone_type=zone, hour=hour, is_night=night)
        X = pd.DataFrame([row])
        predicted_db = float(models["db"].predict(X)[0])
        risk = str(models["risk"].predict(X)[0])
        source_row = pd.DataFrame([{"decibel_db":predicted_db, **row}])
        source = str(models["source"].predict(source_row)[0])
        limit = CPCB[zone][night]
        return jsonify({"predicted_db":round(predicted_db,1),"risk":risk,"source":source,
                        "zone":zone,"period":"night" if night else "day","cpcb_limit":limit,
                        "exceeds_limit":predicted_db>limit,
                        "warning":"Estimated model output from uncalibrated audio features; not a calibrated dB(A) measurement."})
    except (ValueError, TypeError, KeyError) as e:
        return jsonify({"error":str(e)}),400

@app.route("/api/measurement/<int:measurement_id>", methods=["DELETE"])
@login_required
def delete_measurement(measurement_id):
    with db() as con:
        cur = None
        if session.get("role") == "admin":
            measurement = con.execute("SELECT id FROM measurements WHERE id=?", (measurement_id,)).fetchone()
            if measurement:
                con.execute("DELETE FROM predictions WHERE measurement_id=?", (measurement_id,))
                cur = con.execute("DELETE FROM measurements WHERE id=?", (measurement_id,))
        else:
            measurement = con.execute("SELECT id FROM measurements WHERE id=? AND user_id=?", (measurement_id,session["user_id"])).fetchone()
            if measurement:
                con.execute("DELETE FROM predictions WHERE measurement_id=?", (measurement_id,))
                cur = con.execute("DELETE FROM measurements WHERE id=? AND user_id=?", (measurement_id,session["user_id"]))
            else:
                cur = None
    if cur is None or cur.rowcount == 0: return jsonify({"error":"Measurement not found or access denied."}),404
    audit("delete_measurement","measurement",measurement_id)
    return jsonify({"ok":True})

@app.route("/api/admin/user/<int:user_id>/role", methods=["POST"])
@login_required
@admin_required
def update_user_role(user_id):
    data=request.get_json(silent=True) or {}
    role=data.get("role")
    if role not in ("user","admin"): return jsonify({"error":"Role must be user or admin."}),400
    if user_id == session["user_id"] and role != "admin": return jsonify({"error":"You cannot remove your own admin role."}),400
    with db() as con:
        cur=con.execute("UPDATE users SET role=? WHERE id=?",(role,user_id))
    if not cur.rowcount: return jsonify({"error":"User not found."}),404
    audit("change_user_role","user",user_id,role)
    return jsonify({"ok":True})

@app.route("/api/admin/measurement/<int:measurement_id>", methods=["DELETE"])
@login_required
@admin_required
def admin_delete_measurement(measurement_id):
    with db() as con:
        cur=con.execute("SELECT id FROM measurements WHERE id=?",(measurement_id,))
        if not cur.fetchone(): return jsonify({"error":"Measurement not found."}),404
        con.execute("DELETE FROM predictions WHERE measurement_id=?",(measurement_id,))
        cur=con.execute("DELETE FROM measurements WHERE id=?",(measurement_id,))
    if not cur.rowcount: return jsonify({"error":"Measurement not found."}),404
    audit("delete_measurement","measurement",measurement_id)
    return jsonify({"ok":True})

@app.route("/admin")
@login_required
@admin_required
def admin():
    with db() as con:
        users=con.execute("SELECT id,name,email,role,created_at FROM users ORDER BY id").fetchall()
        readings=con.execute("SELECT * FROM measurements ORDER BY id DESC LIMIT 200").fetchall()
    return render_template("admin.html", users=users, readings=readings)

@app.route('/api/audio-predict', methods=['POST'])
@login_required
def audio_predict():
    payload=request.get_json(silent=True) or {}
    try:
        samples=payload.get('samples'); rate=int(payload.get('sample_rate',0)); zone=payload.get('zone_type','Residential')
        lat,lon=float(payload['latitude']),float(payload['longitude'])
        request_id=payload.get('request_id')
        if not isinstance(request_id,str) or not request_id.strip():
            request_id=None
        else:
            request_id=request_id.strip()[:64]
        if not (-90<=lat<=90 and -180<=lon<=180): raise ValueError('Invalid GPS coordinates.')
        if zone not in CPCB: raise ValueError('Invalid zone type.')
        if not isinstance(samples,list) or len(samples)>500000 or len(samples)<4000: raise ValueError('Audio sample length is invalid.')
        if request_id:
            with db() as con:
                existing=con.execute("""SELECT m.id,m.decibel_db,m.noise_category,p.predicted_category,p.predicted_db,p.model_name
                    FROM measurements m LEFT JOIN predictions p ON p.measurement_id=m.id
                    WHERE m.user_id=? AND m.request_id=? ORDER BY m.id DESC LIMIT 1""",(session['user_id'],request_id)).fetchone()
            if existing:
                limit=CPCB[zone][int(datetime.now().hour>=22 or datetime.now().hour<6)]
                period='night' if datetime.now().hour>=22 or datetime.now().hour<6 else 'day'
                predicted_db=float(existing['decibel_db']) if existing['decibel_db'] is not None else 0.0
                return jsonify({'measurement_id':existing['id'],'predicted_db':round(predicted_db,1),
                    'risk':existing['noise_category'],'source':'smartphone_mfcc_ml','cpcb_limit':limit,
                    'period':period,'exceeds_limit':predicted_db>limit,'duplicate':True,
                    'warning':'Model-estimated level from smartphone audio features; not calibrated dB(A). Reference-limit comparison is indicative only.'})
        features=extract_mfcc_from_samples(samples,rate)
        hour=datetime.now().hour; night=int(hour>=22 or hour<6)
        models=load_models()
        if models is None: return jsonify({'error':'ML models unavailable. Run python noise_system.py first.'}),503
        row={f'mfcc_{i+1}':v for i,v in enumerate(features)}; row.update(zone_type=zone,hour=hour,is_night=night)
        X=pd.DataFrame([row]); predicted_db=float(models['db'].predict(X)[0]); risk=str(models['risk'].predict(X)[0])
        src_input=pd.DataFrame([{'decibel_db':predicted_db,**{k:row[k] for k in [f'mfcc_{i}' for i in range(1,6)]}}])
        source=str(models['source'].predict(src_input)[0]); limit=CPCB[zone][night]
        with db() as con:
            cur=con.execute('''INSERT INTO measurements(user_id,timestamp,latitude,longitude,decibel_db,level_type,noise_category,source,calibrated,audio_level,request_id) VALUES(?,?,?,?,?,?,?,?,?,?,?)''',
                (session['user_id'],datetime.now(timezone.utc).isoformat(),lat,lon,round(predicted_db,1),'ML-estimated dB (not calibrated)',risk,'smartphone_mfcc_ml',0,None,request_id))
            mid=cur.lastrowid
            con.execute('INSERT INTO predictions(measurement_id,predicted_category,predicted_db,model_name,created_at) VALUES(?,?,?,?,?)',
                (mid,risk,round(predicted_db,2),'Random Forest + Gradient Boosting',datetime.now(timezone.utc).isoformat()))
        audit("create_audio_measurement","measurement",mid,"ML-estimated")
        return jsonify({'measurement_id':mid,'predicted_db':round(predicted_db,1),'risk':risk,'source':source,'cpcb_limit':limit,
            'period':'night' if night else 'day','exceeds_limit':predicted_db>limit,
            'warning':'Model-estimated level from smartphone audio features; not calibrated dB(A). Reference-limit comparison is indicative only.'})
    except (ValueError,TypeError,KeyError,OverflowError) as e: return jsonify({'error':str(e)}),400



@app.route("/api/predictions")
@login_required
def prediction_history():
    with db() as con:
        if session.get("role") == "admin":
            rows=con.execute("SELECT p.*,m.latitude,m.longitude FROM predictions p JOIN measurements m ON p.measurement_id=m.id ORDER BY p.id DESC LIMIT 500").fetchall()
        else:
            rows=con.execute("SELECT p.*,m.latitude,m.longitude FROM predictions p JOIN measurements m ON p.measurement_id=m.id WHERE m.user_id=? ORDER BY p.id DESC LIMIT 500",(session["user_id"],)).fetchall()
    return jsonify([dict(r) for r in rows])

@app.route("/api/export.csv")
@login_required
def export_csv():
    with db() as con:
        if session.get("role") == "admin":
            rows=con.execute("SELECT id,timestamp,latitude,longitude,decibel_db,level_type,noise_category,source,calibrated FROM measurements ORDER BY id DESC").fetchall()
        else:
            rows=con.execute("SELECT id,timestamp,latitude,longitude,decibel_db,level_type,noise_category,source,calibrated FROM measurements WHERE user_id=? ORDER BY id DESC",(session["user_id"],)).fetchall()
    output=io.StringIO(); writer=csv.writer(output)
    writer.writerow(["id","timestamp","latitude","longitude","decibel_db","level_type","noise_category","source","calibrated"])
    for row in rows: writer.writerow([row[k] for k in row.keys()])
    from flask import Response
    return Response(output.getvalue(),mimetype="text/csv",headers={"Content-Disposition":"attachment; filename=noise_measurements.csv"})

@app.route("/api/health")
def health():
    return jsonify({"status":"ok","database":DB_PATH.name})

init_db()
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port, debug=False)
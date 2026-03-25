"""
app.py  –  Recommendation System REST API
"""
import os, sys, json, secrets, hashlib, threading
from datetime import datetime
from flask import Flask, request, jsonify, send_from_directory, Response

BASE  = os.path.dirname(os.path.abspath(__file__))
ROOT  = os.path.dirname(BASE)
FRONT = os.path.join(ROOT, "frontend")
sys.path.insert(0, BASE)

from dataset import load_or_generate
from engine  import RecommendationEngine

app    = Flask(__name__, static_folder=FRONT, static_url_path="")
engine = RecommendationEngine()

# ── Training state ────────────────────────────────────────────────────────────
_state = {"status": "idle", "log": [], "metrics": {}}

def _do_train():
    _state.update({"status": "loading", "log": ["Generating dataset…"], "metrics": {}})
    try:
        data = load_or_generate(n_users=500)
        engine.load_data(data)
        _state["status"] = "training"
        _state["log"].append("Dataset ready. Starting model training…")

        metrics = engine.train_all(progress_cb=lambda m: _state["log"].append(m))
        engine.save()
        _state.update({"status": "ready", "metrics": metrics})
        _state["log"].append("✅ All models ready!")
    except Exception as e:
        import traceback; traceback.print_exc()
        _state.update({"status": "error", "log": _state["log"] + [f"❌ {e}"]})

if not engine.trained and not _state["status"] == "ready":
    threading.Thread(target=_do_train, daemon=True).start()
else:
    _state.update({"status": "ready", "metrics": engine.metrics})

# ── CORS ──────────────────────────────────────────────────────────────────────
@app.after_request
def cors(r):
    r.headers["Access-Control-Allow-Origin"]  = "*"
    r.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    r.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return r

@app.route("/api/<path:p>", methods=["OPTIONS"])
def preflight(p): return jsonify({}), 200

# ── Auth ──────────────────────────────────────────────────────────────────────
_tokens: dict = {}
_ADMIN_PW = hashlib.sha256(b"admin123").hexdigest()

def _tok(): return (request.headers.get("Authorization","")).replace("Bearer ","").strip()
def _user(): return _tokens.get(_tok())
def _require_auth():
    u = _user()
    if u: return u, None
    return None, (jsonify({"error": "Unauthorised"}), 401)

@app.post("/api/auth/login")
def login():
    d = request.get_json(force=True) or {}
    u, p = d.get("username",""), d.get("password","")
    if u == "admin" and hashlib.sha256(p.encode()).hexdigest() == _ADMIN_PW:
        tok = secrets.token_hex(32)
        _tokens[tok] = {"username": u}
        return jsonify({"token": tok, "username": u}), 200
    return jsonify({"error": "Invalid credentials"}), 401

# ── Status ────────────────────────────────────────────────────────────────────
@app.get("/api/status")
def status():
    return jsonify({
        "status":  _state["status"],
        "log":     _state["log"][-8:],
        "metrics": _state["metrics"],
        "trained": engine.trained,
    })

# ── Recommendations ───────────────────────────────────────────────────────────
@app.get("/api/recommend/<int:user_id>")
def recommend(user_id):
    if not engine.trained and not _state["status"] == "ready":
        return jsonify({"error": "Model training…", "status": _state["status"]}), 503
    n     = min(int(request.args.get("n", 10)), 20)
    model = request.args.get("model", "hybrid")
    recs  = engine.recommend(user_id, n=n, model=model)
    return jsonify({"user_id": user_id, "model": model, "recommendations": recs})

# ── Similar items ─────────────────────────────────────────────────────────────
@app.get("/api/similar/<int:item_id>")
def similar(item_id):
    if not engine.trained and not _state["status"] == "ready":
        return jsonify({"error": "Model not ready"}), 503
    n    = min(int(request.args.get("n", 8)), 16)
    sims = engine.similar(item_id, n=n)
    return jsonify({"item_id": item_id, "similar": sims})

# ── Trending ──────────────────────────────────────────────────────────────────
@app.get("/api/trending")
def trending():
    if not engine.trained and not _state["status"] == "ready":
        return jsonify({"error": "Model not ready"}), 503
    n = min(int(request.args.get("n", 12)), 20)
    return jsonify({"trending": engine.trending(n)})

# ── Users ─────────────────────────────────────────────────────────────────────
@app.get("/api/users")
def users():
    return jsonify({"users": engine.all_users()[:200]})

@app.get("/api/users/<int:user_id>")
def user_detail(user_id):
    return jsonify(engine.user_profile(user_id))

# ── Items ─────────────────────────────────────────────────────────────────────
@app.get("/api/items")
def items():
    q = request.args.get("q", "").strip()
    if q:
        return jsonify({"items": engine.search(q, 20)})
    return jsonify({"items": engine.all_items()})

@app.get("/api/items/<int:item_id>")
def item_detail(item_id):
    d = engine.item_detail(item_id)
    if d is None:
        return jsonify({"error": "Not found"}), 404
    if engine.trained:
        d["similar"] = engine.similar(item_id, 5)
    return jsonify(d)

# ── Retrain ───────────────────────────────────────────────────────────────────
@app.post("/api/train")
def retrain():
    u, e = _require_auth()
    if e: return e
    if _state["status"] == "training":
        return jsonify({"error": "Already training"}), 409
    threading.Thread(target=_do_train, daemon=True).start()
    return jsonify({"ok": True, "message": "Training started"})

# ── CSV export ────────────────────────────────────────────────────────────────
@app.get("/api/export/ratings")
def export_ratings():
    u, e = _require_auth()
    if e: return e
    if engine.ratings_df is None:
        return jsonify({"error": "No data"}), 503
    csv = engine.ratings_df.to_csv(index=False)
    return Response(csv, mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=ratings.csv"})

# ── Frontend ──────────────────────────────────────────────────────────────────
@app.get("/")
def index(): return send_from_directory(FRONT, "index.html")

@app.get("/<path:fn>")
def static_files(fn):
    fp = os.path.join(FRONT, fn)
    return send_from_directory(FRONT, fn) if os.path.isfile(fp) \
           else send_from_directory(FRONT, "index.html")

# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "═" * 60)
    print("  🎬  RecSys — End-to-End Recommendation Engine")
    print("═" * 60)
    print("  URL     →  http://localhost:5000")
    print("  Login   →  admin / admin123")
    print("  Models  →  ALS · SVD · NCF · Content · Hybrid")
    print("  Dataset →  500 users · 80 movies · ~18K ratings")
    print("═" * 60 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)

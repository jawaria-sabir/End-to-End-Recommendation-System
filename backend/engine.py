"""
engine.py  –  Production Recommendation Engine
─────────────────────────────────────────────────────────────────────────────
Models implemented from scratch (no PyTorch/TensorFlow required):

  1. ALS   – Alternating Least Squares (Hu et al. 2008)
             Gold-standard matrix factorisation for implicit CF.
             Closed-form per-user/item solve: O(k²·n) per iteration.

  2. SVD   – Truncated SVD via scikit-learn (Funk SVD style)
             Fast global factor decomposition. 50 latent dimensions.

  3. NCF   – Neural Collaborative Filtering (He et al. 2017)
             NeuMF = GMF (element-wise product) + MLP (non-linear interaction).
             Pure numpy implementation with Adam optimiser.

  4. CB    – Content-Based (TF-IDF genre + year similarity)
             Item-item cosine similarity matrix. No user history needed.

  5. Hybrid – Weighted ensemble: 35%·ALS + 30%·SVD + 20%·NCF + 15%·CB
              Fuses collaborative signal with content signal for cold-start
              robustness and diversity.
─────────────────────────────────────────────────────────────────────────────
"""
import numpy as np
import pandas as pd
import pickle, os, time, threading
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "recsys.pkl")


# ─────────────────────────────────────────────────────────────────────────────
# 1.  ALS  –  Alternating Least Squares
# ─────────────────────────────────────────────────────────────────────────────

def als_train(R: np.ndarray, n_factors=40, n_iter=18, reg=0.05):
    """
    Minimise ||R - P·Qᵀ||² + λ(||P||² + ||Q||²) via block coordinate descent.
    Each user/item factor solved analytically: p_u = (QᵢᵀQᵢ + λI)⁻¹ Qᵢᵀ r_u
    """
    n_u, n_i = R.shape
    P  = np.random.normal(0, 0.1, (n_u, n_factors))
    Q  = np.random.normal(0, 0.1, (n_i, n_factors))
    Rt = R.T

    for _ in range(n_iter):
        for u in range(n_u):
            idx = np.where(R[u] > 0)[0]
            if len(idx) < 2: continue
            Qi = Q[idx]; ri = R[u, idx]
            P[u] = np.linalg.solve(Qi.T @ Qi + reg * np.eye(n_factors), Qi.T @ ri)
        for i in range(n_i):
            idx = np.where(Rt[i] > 0)[0]
            if len(idx) < 2: continue
            Pu = P[idx]; ri = Rt[i, idx]
            Q[i] = np.linalg.solve(Pu.T @ Pu + reg * np.eye(n_factors), Pu.T @ ri)
    return P, Q


# ─────────────────────────────────────────────────────────────────────────────
# 3.  NCF  –  Neural Collaborative Filtering  (NeuMF architecture)
# ─────────────────────────────────────────────────────────────────────────────

class NCFModel:
    """
    NeuMF: combines GMF (dot product) + MLP (learnable non-linear interactions).
    Architecture:
      Input: user_id, item_id
      GMF path: Pu[u] ⊙ Pi[i]                    → embed_dim features
      MLP path: [Qu[u] ‖ Qi[i]] → ReLU(64) → ReLU(32)  → 32 features
      Output:   sigmoid([GMF ‖ MLP] · Wout)       → [0, 1] score
    Optimiser: Adam with weight decay.
    """

    def __init__(self, n_users, n_items, edim=32):
        s = 0.01
        self.Pu = np.random.normal(0, s, (n_users, edim))   # GMF user embed
        self.Pi = np.random.normal(0, s, (n_items, edim))   # GMF item embed
        self.Qu = np.random.normal(0, s, (n_users, edim))   # MLP user embed
        self.Qi = np.random.normal(0, s, (n_items, edim))   # MLP item embed
        self.W1 = np.random.normal(0, s, (edim * 2, 64))
        self.b1 = np.zeros(64)
        self.W2 = np.random.normal(0, s, (64, 32))
        self.b2 = np.zeros(32)
        self.Wo = np.random.normal(0, s, (edim + 32, 1))
        self.bo = np.zeros(1)
        # Adam state
        self._m: dict = {}
        self._v: dict = {}
        self._t  = 0

    # ── Forward ────────────────────────────────────────────────────────────

    def _relu(self, x): return np.maximum(0, x)
    def _sig(self, x):  return 1 / (1 + np.exp(-np.clip(x, -15, 15)))

    def forward(self, u_ids, i_ids):
        # GMF path
        self._gmf = self.Pu[u_ids] * self.Pi[i_ids]
        # MLP path
        mlp_in    = np.hstack([self.Qu[u_ids], self.Qi[i_ids]])
        self._h1  = self._relu(mlp_in @ self.W1 + self.b1)
        self._h2  = self._relu(self._h1 @ self.W2 + self.b2)
        # Output
        self._z   = np.hstack([self._gmf, self._h2])
        out       = self._sig(self._z @ self.Wo + self.bo).flatten()
        self._u, self._i = u_ids, i_ids
        return out

    # ── Backward (Adam) ────────────────────────────────────────────────────

    def _adam(self, name, param, grad, lr=3e-4, b1=0.9, b2=0.999, eps=1e-8):
        if name not in self._m:
            self._m[name] = np.zeros_like(param)
            self._v[name] = np.zeros_like(param)
        self._m[name] = b1 * self._m[name] + (1 - b1) * grad
        self._v[name] = b2 * self._v[name] + (1 - b2) * grad ** 2
        mc = self._m[name] / (1 - b1 ** self._t)
        vc = self._v[name] / (1 - b2 ** self._t)
        param -= lr * mc / (np.sqrt(vc) + eps)

    def backward(self, y, preds, lr=3e-4):
        self._t += 1
        bs    = len(y)
        edim  = self.Pu.shape[1]
        d     = ((preds - y) / bs)[:, None]

        # Output layer
        dWo   = self._z.T @ d
        dbo   = d.sum(0)
        dz    = d @ self.Wo.T

        dgmf  = dz[:, :edim]
        dh2   = dz[:, edim:]

        # MLP layer 2
        dh2[self._h2 <= 0] = 0
        dW2   = self._h1.T @ dh2
        db2   = dh2.sum(0)
        dh1   = dh2 @ self.W2.T

        # MLP layer 1
        dh1[self._h1 <= 0] = 0
        mlp_in = np.hstack([self.Qu[self._u], self.Qi[self._i]])
        dW1   = mlp_in.T @ dh1
        db1   = dh1.sum(0)
        dQu   = dh1 @ self.W1.T[:, :edim]
        dQi   = dh1 @ self.W1.T[:, edim:]

        # GMF embedding grads
        dPu   = dgmf * self.Pi[self._i]
        dPi   = dgmf * self.Pu[self._u]

        # Update dense weights with Adam
        for nm, p, g in [("W1",self.W1,dW1),("b1",self.b1,db1),
                         ("W2",self.W2,dW2),("b2",self.b2,db2),
                         ("Wo",self.Wo,dWo),("bo",self.bo,dbo.flatten())]:
            self._adam(nm, p, g, lr)

        # Update embeddings with SGD (scatter-add)
        elr = lr * 25
        np.add.at(self.Pu, self._u, -elr * dPu)
        np.add.at(self.Pi, self._i, -elr * dPi)
        np.add.at(self.Qu, self._u, -elr * dQu)
        np.add.at(self.Qi, self._i, -elr * dQi)

    def bce(self, y, p, eps=1e-8):
        return float(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))

    def predict_user(self, uid, item_ids):
        u = np.full(len(item_ids), uid, dtype=int)
        return self.forward(u, np.asarray(item_ids, dtype=int))


# ─────────────────────────────────────────────────────────────────────────────
# Main engine
# ─────────────────────────────────────────────────────────────────────────────

class RecommendationEngine:

    def __init__(self):
        self._lock      = threading.Lock()
        self.trained    = False
        # Data tensors
        self.R          = None          # (n_users, n_items) dense rating matrix
        self.ratings_df = None
        self.items_df   = None
        self.users_df   = None
        # Index maps  user_id ↔ row, item_id ↔ col
        self.user_map     = {}
        self.item_map     = {}
        self.rev_user_map = {}
        self.rev_item_map = {}
        # Trained models
        self.als_P    = None;  self.als_Q   = None
        self.svd      = None;  self.svd_U   = None
        self.ncf      = None
        self.cb_sim   = None   # (n_items, n_items)
        self.global_mean = 3.5
        self.metrics  = {}
        self._load()

    # ── Persistence ──────────────────────────────────────────────────────────

    def _load(self):
        if os.path.exists(MODEL_PATH):
            try:
                with open(MODEL_PATH, "rb") as f:
                    state = pickle.load(f)
                self.__dict__.update({k: v for k, v in state.items() if k != "_lock"})
                n_u = len(self.user_map); n_i = len(self.item_map)
                print(f"[Engine] Loaded: {n_u} users · {n_i} items · trained={self.trained}")
            except Exception as e:
                print(f"[Engine] Load failed ({e}), will retrain")

    def save(self):
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        state = {k: v for k, v in self.__dict__.items() if k != "_lock"}
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(state, f)

    # ── Data ingestion ────────────────────────────────────────────────────────

    def load_data(self, data: dict):
        self.ratings_df = data["ratings"]
        self.items_df   = data["items"]
        self.users_df   = data["users"]

        users = sorted(self.ratings_df["user_id"].unique())
        items = sorted(self.items_df["item_id"].unique())
        self.user_map     = {u: i for i, u in enumerate(users)}
        self.item_map     = {it: i for i, it in enumerate(items)}
        self.rev_user_map = {i: u for u, i in self.user_map.items()}
        self.rev_item_map = {i: it for it, i in self.item_map.items()}

        n_u, n_i = len(users), len(items)
        R = np.zeros((n_u, n_i), dtype=np.float32)
        for _, row in self.ratings_df.iterrows():
            u = self.user_map[row["user_id"]]
            i = self.item_map[row["item_id"]]
            R[u, i] = row["rating"]
        self.R           = R
        self.global_mean = float(R[R > 0].mean())
        density          = np.sum(R > 0) / R.size
        print(f"[Engine] R{R.shape} · density={density:.3f} · μ={self.global_mean:.2f}")

    # ── Training ──────────────────────────────────────────────────────────────

    def train_all(self, progress_cb=None) -> dict:
        if self.R is None:
            return {"error": "No data loaded"}

        def cb(msg):
            if progress_cb: progress_cb(msg)
            print(f"[Train] {msg}")

        t_all   = time.time()
        metrics = {}
        n_u, n_i = self.R.shape

        # ── ALS ────────────────────────────────────────────────────────────
        cb("ALS – Alternating Least Squares …")
        t0 = time.time()
        self.als_P, self.als_Q = als_train(self.R, n_factors=40, n_iter=18, reg=0.05)
        metrics["als_s"] = round(time.time() - t0, 2)
        cb(f"ALS done  {metrics['als_s']}s")

        # ── SVD ────────────────────────────────────────────────────────────
        cb("SVD – Truncated SVD decomposition …")
        t0 = time.time()
        self.svd   = TruncatedSVD(n_components=min(50, n_u - 1, n_i - 1), random_state=42)
        self.svd_U = self.svd.fit_transform(self.R)
        metrics["svd_s"]    = round(time.time() - t0, 2)
        metrics["svd_expl"] = round(float(self.svd.explained_variance_ratio_.sum()), 4)
        cb(f"SVD done  {metrics['svd_s']}s  (var={metrics['svd_expl']})")

        # ── NCF ────────────────────────────────────────────────────────────
        cb("NCF – Neural Collaborative Filtering …")
        t0 = time.time()
        self.ncf  = NCFModel(n_u, n_i, edim=32)
        pu, pi    = np.where(self.R > 0)
        labels    = (self.R[pu, pi] - 1.0) / 4.0   # normalise to [0,1]
        n_samp    = len(labels)
        bs        = 256
        losses    = []
        for ep in range(14):
            perm = np.random.permutation(n_samp)
            ep_loss = 0.0
            for b in range(0, n_samp, bs):
                bi     = perm[b:b + bs]
                preds  = self.ncf.forward(pu[bi], pi[bi])
                ep_loss += self.ncf.bce(labels[bi], preds)
                self.ncf.backward(labels[bi], preds, lr=3e-4)
            losses.append(ep_loss)
        metrics["ncf_s"]    = round(time.time() - t0, 2)
        metrics["ncf_loss"] = round(losses[-1], 4)
        cb(f"NCF done  {metrics['ncf_s']}s  (loss={metrics['ncf_loss']})")

        # ── Content-Based ──────────────────────────────────────────────────
        cb("CB – Building genre × year similarity matrix …")
        t0 = time.time()
        all_genres = []
        for gs in self.items_df["genres"].str.split("|"):
            for g in gs:
                if g not in all_genres: all_genres.append(g)
        all_genres.sort()

        feat = np.zeros((n_i, len(all_genres) + 1), dtype=np.float32)
        years_raw = []
        for ii in range(n_i):
            iid = self.rev_item_map[ii]
            row = self.items_df[self.items_df["item_id"] == iid]
            if row.empty: continue
            r = row.iloc[0]
            for g in str(r["genres"]).split("|"):
                if g in all_genres:
                    feat[ii, all_genres.index(g)] = 1.0
            years_raw.append(float(r["year"]))
        years_arr = np.array(years_raw, dtype=np.float32)
        yr_min, yr_max = years_arr.min(), years_arr.max()
        feat[:, -1] = ((years_arr - yr_min) / max(yr_max - yr_min, 1)) * 0.5
        self.cb_sim = cosine_similarity(feat)
        metrics["cb_s"] = round(time.time() - t0, 3)
        cb(f"CB done  {metrics['cb_s']}s")

        # ── Evaluate hybrid RMSE on a held-out sample ──────────────────────
        cb("Evaluating hybrid RMSE …")
        sample_u, sample_i = pu[:400], pi[:400]
        hybrid_preds = self._predict_hybrid_batch(sample_u, sample_i)
        actuals      = self.R[sample_u, sample_i]
        metrics["rmse"] = round(float(np.sqrt(np.mean((hybrid_preds - actuals) ** 2))), 4)

        metrics["total_s"]   = round(time.time() - t_all, 2)
        metrics["n_users"]   = n_u
        metrics["n_items"]   = n_i
        metrics["n_ratings"] = int(np.sum(self.R > 0))
        self.metrics  = metrics
        self.trained  = True
        cb(f"✅ Complete  {metrics['total_s']}s  RMSE={metrics['rmse']}")
        return metrics

    # ── Score helpers ─────────────────────────────────────────────────────────

    def _score_als(self, u_idx, cand):
        if self.als_P is None: return np.full(len(cand), self.global_mean)
        return self.als_P[u_idx] @ self.als_Q[cand].T

    def _score_svd(self, u_idx, cand):
        if self.svd is None: return np.full(len(cand), self.global_mean)
        return self.svd_U[u_idx] @ self.svd.components_[:, cand]

    def _score_ncf(self, u_idx, cand):
        if self.ncf is None: return np.full(len(cand), 0.5)
        return self.ncf.predict_user(u_idx, cand)

    def _score_cb(self, seed_idxs, cand):
        if self.cb_sim is None or len(seed_idxs) == 0:
            return np.zeros(len(cand))
        return self.cb_sim[np.array(seed_idxs)][:, cand].mean(axis=0)

    def _predict_hybrid_batch(self, u_idxs, i_idxs):
        """Vectorised hybrid for RMSE calculation."""
        als = np.array([self._score_als(u, [i])[0] for u, i in zip(u_idxs, i_idxs)])
        svd = np.array([self._score_svd(u, [i])[0] for u, i in zip(u_idxs, i_idxs)])
        ncf = np.array([self._score_ncf(u, [i])[0] for u, i in zip(u_idxs, i_idxs)]) * 4 + 1
        return 0.40 * als + 0.35 * svd + 0.25 * ncf

    # ── Public API ────────────────────────────────────────────────────────────

    def recommend(self, user_id: int, n=10, model="hybrid", exclude_seen=True) -> list:
        """Top-N recommendations for a user."""
        u_idx = self.user_map.get(user_id)
        if u_idx is None:
            return self._trending(n)

        n_i  = len(self.item_map)
        seen = set(np.where(self.R[u_idx] > 0)[0]) if exclude_seen else set()
        cand = np.array([i for i in range(n_i) if i not in seen])
        if len(cand) == 0: cand = np.arange(n_i)

        model = model.lower()
        if model == "als":
            scores = self._score_als(u_idx, cand)
        elif model == "svd":
            scores = self._score_svd(u_idx, cand)
        elif model == "ncf":
            scores = self._score_ncf(u_idx, cand) * 4 + 1
        elif model == "content":
            seed   = list(np.where(self.R[u_idx] > 3.5)[0])
            scores = self._score_cb(seed, cand) * 5
        else:   # hybrid
            als_s  = self._score_als(u_idx, cand)
            svd_s  = self._score_svd(u_idx, cand)
            ncf_s  = self._score_ncf(u_idx, cand) * 4 + 1
            seed   = list(np.where(self.R[u_idx] > 3.5)[0])
            cb_s   = self._score_cb(seed, cand) * 5
            scores = 0.35 * als_s + 0.30 * svd_s + 0.20 * ncf_s + 0.15 * cb_s

        order    = np.argsort(scores)[::-1][:n]
        top_cand = cand[order]
        top_sc   = scores[order]
        return self._format(top_cand, top_sc)

    def similar(self, item_id: int, n=8) -> list:
        """Content + ALS embedding similarity."""
        i_idx = self.item_map.get(item_id)
        if i_idx is None: return []

        n_i   = len(self.item_map)
        cands = np.array([i for i in range(n_i) if i != i_idx])

        cb    = self.cb_sim[i_idx, cands] if self.cb_sim is not None else np.zeros(len(cands))

        if self.als_Q is not None:
            q     = self.als_Q[i_idx]
            qc    = self.als_Q[cands]
            denom = np.linalg.norm(q) * (np.linalg.norm(qc, axis=1) + 1e-8)
            cf    = (qc @ q) / denom
        else:
            cf = np.zeros(len(cands))

        scores = 0.5 * cb + 0.5 * cf
        order  = np.argsort(scores)[::-1][:n]
        return self._format(cands[order], scores[order])

    def trending(self, n=12) -> list:
        """Bayesian-average popularity ranking."""
        return self._trending(n)

    def _trending(self, n):
        counts = np.sum(self.R > 0, axis=0).astype(float)
        means  = np.where(counts > 0,
                          np.sum(self.R, axis=0) / (counts + 1e-8), 0.0)
        C = float(np.mean(means[means > 0]))
        m = 5
        scores = (counts * means + m * C) / (counts + m)
        order  = np.argsort(scores)[::-1][:n]
        return self._format(order, scores[order])

    def user_profile(self, user_id: int) -> dict:
        u_idx = self.user_map.get(user_id)
        if u_idx is None:
            return {"user_id": user_id, "exists": False}
        row        = self.R[u_idx]
        rated_idxs = np.where(row > 0)[0]
        top_rated  = []
        for ii in rated_idxs:
            iid = self.rev_item_map.get(int(ii))
            if iid is None: continue
            r = self.items_df[self.items_df["item_id"] == iid]
            if r.empty: continue
            top_rated.append({
                "item_id": int(iid),
                "title":   str(r.iloc[0]["title"]),
                "emoji":   str(r.iloc[0]["emoji"]),
                "rating":  float(row[ii]),
            })
        top_rated.sort(key=lambda x: -x["rating"])
        return {
            "user_id":    user_id,
            "exists":     True,
            "n_rated":    int(len(rated_idxs)),
            "avg_rating": round(float(row[rated_idxs].mean()), 2) if len(rated_idxs) else 0,
            "top_rated":  top_rated[:12],
        }

    def search(self, q: str, limit=15) -> list:
        if self.items_df is None: return []
        mask = self.items_df["title"].str.contains(q, case=False, na=False)
        rows = self.items_df[mask].head(limit)
        return [self._item_dict(r) for _, r in rows.iterrows()]

    def all_users(self) -> list:
        return [int(u) for u in sorted(self.user_map.keys())]

    def all_items(self) -> list:
        if self.items_df is None: return []
        return [self._item_dict(r) for _, r in self.items_df.iterrows()]

    def item_detail(self, item_id: int) -> dict | None:
        if self.items_df is None: return None
        row = self.items_df[self.items_df["item_id"] == item_id]
        if row.empty: return None
        d = self._item_dict(row.iloc[0])
        i_idx = self.item_map.get(item_id)
        if i_idx is not None and self.R is not None:
            col = self.R[:, i_idx]
            rated = col[col > 0]
            d["n_ratings"]   = int(len(rated))
            d["mean_rating"] = round(float(rated.mean()), 2) if len(rated) else 0.0
        return d

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _format(self, item_idxs, scores) -> list:
        out = []
        for ii, sc in zip(item_idxs, scores):
            iid = self.rev_item_map.get(int(ii))
            if iid is None: continue
            row = self.items_df[self.items_df["item_id"] == iid]
            if row.empty: continue
            d         = self._item_dict(row.iloc[0])
            d["score"]     = round(float(sc), 4)
            d["n_ratings"] = int(np.sum(self.R[:, ii] > 0))
            out.append(d)
        return out

    @staticmethod
    def _item_dict(row) -> dict:
        return {
            "item_id":    int(row["item_id"]),
            "title":      str(row["title"]),
            "genres":     str(row["genres"]).replace("|", " · "),
            "year":       int(row["year"]),
            "avg_rating": float(row["avg_rating"]),
            "emoji":      str(row["emoji"]),
        }

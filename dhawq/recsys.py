"""Recommendation models.

All models score every product for a user given that user's interaction vector, so
they work the same for customers in the training data and for a live session that
started a minute ago (fold-in, no retraining needed).

- PopularModel   : time-decayed popularity ("رائج الآن"), the cold-start fallback.
- ItemKNN        : item-to-item collaborative filtering (cosine with shrinkage).
- ImplicitALS    : matrix factorisation for implicit feedback (Hu, Koren & Volinsky 2008),
                   solved exactly with NumPy; users are folded in on the fly.
- ContentModel   : semantic similarity of Gemini embeddings of the Arabic product text.
- HybridRecommender: z-score blend of the four with weights tuned on a validation
                   window, then business rules: no already-bought items, a cap per
                   category and MMR diversity, plus a human reason for every item.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse

from .catalog import Catalog

EVENT_WEIGHT = {"view": 1.0, "cart": 3.0, "purchase": 5.0}
DAY = 86400


@dataclass
class Interactions:
    """User x item matrix built from an event log."""
    X: sparse.csr_matrix                    # log1p(weighted counts)
    Xdecay: sparse.csr_matrix               # same with 30-day recency decay (for scoring history)
    users: list[int]
    uindex: dict[int, int]
    bought: dict[int, set[int]] = field(default_factory=dict)   # user id -> item rows purchased

    @classmethod
    def build(cls, events, cat: Catalog, now: int, users: list[int] | None = None) -> "Interactions":
        users = users if users is not None else sorted({e[0] for e in events})
        uindex = {u: k for k, u in enumerate(users)}
        rows, cols, vals, dvals = [], [], [], []
        bought: dict[int, set[int]] = defaultdict(set)
        for u, pid, typ, ts in events:
            if u not in uindex or pid not in cat.index:
                continue
            r, c = uindex[u], cat.index[pid]
            w = EVENT_WEIGHT[typ]
            rows.append(r)
            cols.append(c)
            vals.append(w)
            dvals.append(w * 0.5 ** (max(0, now - ts) / (30 * DAY)))
            if typ == "purchase":
                bought[u].add(c)
        shape = (len(users), cat.n)
        X = sparse.csr_matrix((vals, (rows, cols)), shape=shape, dtype=np.float32)
        Xd = sparse.csr_matrix((dvals, (rows, cols)), shape=shape, dtype=np.float32)
        X.data = np.log1p(X.data)
        Xd.data = np.log1p(Xd.data)
        return cls(X, Xd, users, uindex, dict(bought))


def history_vector(events, cat: Catalog, now: int) -> tuple[np.ndarray, np.ndarray, set[int]]:
    """(plain, decayed, bought rows) for one user's events, e.g. a live session."""
    x = np.zeros(cat.n, np.float32)
    xd = np.zeros(cat.n, np.float32)
    bought: set[int] = set()
    for _u, pid, typ, ts in events:
        if pid not in cat.index:
            continue
        c = cat.index[pid]
        w = EVENT_WEIGHT[typ]
        x[c] += w
        xd[c] += w * 0.5 ** (max(0, now - ts) / (30 * DAY))
        if typ == "purchase":
            bought.add(c)
    return np.log1p(x), np.log1p(xd), bought


class PopularModel:
    name = "popular"

    def fit(self, events, cat: Catalog, now: int, half_life_days: float = 14):
        s = np.zeros(cat.n)
        for _u, pid, typ, ts in events:
            if pid in cat.index:
                s[cat.index[pid]] += EVENT_WEIGHT[typ] * 0.5 ** (max(0, now - ts) / (half_life_days * DAY))
        self.scores = np.log1p(s)
        return self

    def score(self, x, xd):
        return self.scores


class ItemKNN:
    name = "itemknn"

    def fit(self, X: sparse.csr_matrix, shrink: float = 10.0):
        Xc = X.tocsc()
        co = (Xc.T @ Xc).toarray()
        norms = np.sqrt(np.diag(co))
        self.S = co / (np.outer(norms, norms) + shrink)
        np.fill_diagonal(self.S, 0.0)
        return self

    def score(self, x, xd):
        return xd @ self.S


class ImplicitALS:
    name = "als"

    def __init__(self, factors: int = 16, reg: float = 1.0, alpha: float = 10.0, iters: int = 12, seed: int = 3):
        # chosen on the validation window (days 71-80), see README
        self.f, self.reg, self.alpha, self.iters, self.seed = factors, reg, alpha, iters, seed

    def _solve(self, Y: np.ndarray, YtY: np.ndarray, M: sparse.csr_matrix) -> np.ndarray:
        out = np.zeros((M.shape[0], self.f), np.float32)
        lam = self.reg * np.eye(self.f)
        for r in range(M.shape[0]):
            lo, hi = M.indptr[r], M.indptr[r + 1]
            idx, val = M.indices[lo:hi], M.data[lo:hi]
            if len(idx) == 0:
                continue
            conf = self.alpha * val                     # C - I on observed entries
            Yi = Y[idx]
            A = YtY + (Yi.T * conf) @ Yi + lam
            b = (Yi.T * (1 + conf)).sum(1)
            out[r] = np.linalg.solve(A, b)
        return out

    def fit(self, X: sparse.csr_matrix):
        rng = np.random.default_rng(self.seed)
        n_u, n_i = X.shape
        self.U = rng.normal(0, 0.01, (n_u, self.f)).astype(np.float32)
        self.V = rng.normal(0, 0.01, (n_i, self.f)).astype(np.float32)
        Xt = X.T.tocsr()
        for _ in range(self.iters):
            self.U = self._solve(self.V, self.V.T @ self.V, X)
            self.V = self._solve(self.U, self.U.T @ self.U, Xt)
        self._VtV = self.V.T @ self.V
        return self

    def fold_in(self, x: np.ndarray) -> np.ndarray:
        idx = np.nonzero(x)[0]
        if len(idx) == 0:
            return np.zeros(self.f, np.float32)
        conf = self.alpha * x[idx]
        Yi = self.V[idx]
        A = self._VtV + (Yi.T * conf) @ Yi + self.reg * np.eye(self.f)
        return np.linalg.solve(A, (Yi.T * (1 + conf)).sum(1))

    def score(self, x, xd):
        return self.V @ self.fold_in(x)


class ContentModel:
    name = "content"

    def fit(self, cat: Catalog):
        self.E = cat.emb
        return self

    def score(self, x, xd):
        if not xd.any():
            return np.zeros(len(self.E))
        prof = xd @ self.E
        return self.E @ (prof / (np.linalg.norm(prof) + 1e-9))


REASONS = {
    "itemknn": "لأنك {verb} «{item}»",
    "als": "يعجب عملاء ذوقهم قريب من ذوقك",
    "content": "يشبه ما تهتم به من {cat}",
    "popular": "رائج هذا الأسبوع",
}


def _z(s: np.ndarray) -> np.ndarray:
    sd = s.std()
    return (s - s.mean()) / sd if sd > 1e-9 else np.zeros_like(s)


class HybridRecommender:
    DEFAULT_WEIGHTS = {"als": 1.0, "itemknn": 1.0, "content": 0.5, "popular": 0.5}

    def __init__(self, cat: Catalog, weights: dict | None = None):
        self.cat = cat
        self.weights = dict(weights or self.DEFAULT_WEIGHTS)
        self.prices = np.array([p["price"] for p in cat.items])
        self.cats = np.array([p["category"] for p in cat.items])
        self.stock = np.array([p["stock"] for p in cat.items])

    def fit(self, events, now: int):
        self.now = now
        self.inter = Interactions.build(events, self.cat, now)
        self.models = {
            "popular": PopularModel().fit(events, self.cat, now),
            "itemknn": ItemKNN().fit(self.inter.X),
            "als": ImplicitALS().fit(self.inter.X),
            "content": ContentModel().fit(self.cat),
        }
        self._bought_together(events)
        return self

    # ---- user vectors
    def user_vectors(self, user_id: int):
        k = self.inter.uindex.get(user_id)
        if k is None:
            z = np.zeros(self.cat.n, np.float32)
            return z, z, set()
        x = self.inter.X[k].toarray().ravel()
        xd = self.inter.Xdecay[k].toarray().ravel()
        return x, xd, self.inter.bought.get(user_id, set())

    def component_scores(self, x, xd) -> dict[str, np.ndarray]:
        out = {}
        for name, m in self.models.items():
            if name == "popular" or x.any():
                out[name] = m.score(x, xd)
        return out

    def blend(self, comps: dict[str, np.ndarray], weights: dict | None = None) -> np.ndarray:
        w = weights or self.weights
        if set(comps) == {"popular"}:            # cold start: nothing known about the user yet
            return _z(comps["popular"])
        return sum(w.get(k, 0) * _z(v) for k, v in comps.items())

    def rank(self, x, xd, bought: set[int], k: int = 10, weights=None, exclude=(), diversify: bool = True,
             category: str | None = None):
        comps = self.component_scores(x, xd)
        s = self.blend(comps, weights).astype(float)
        mask = np.zeros(self.cat.n, bool)
        mask[list(bought)] = True
        mask[list(exclude)] = True
        mask |= self.stock <= 0
        if category:
            mask |= self.cats != category
        s[mask] = -np.inf
        rows = self._mmr(s, k) if diversify else [int(i) for i in np.argsort(-s)[:k] if np.isfinite(s[i])]
        return rows, comps

    def _mmr(self, s: np.ndarray, k: int, lam: float = 0.8, per_cat: int = 3) -> list[int]:
        cand = [int(i) for i in np.argsort(-s)[:60] if np.isfinite(s[i])]
        if not cand:
            return []
        rel = np.array([s[i] for i in cand])
        rel = (rel - rel.min()) / (rel.max() - rel.min() + 1e-9)
        E = self.cat.emb
        chosen: list[int] = []
        count: dict[str, int] = defaultdict(int)
        while cand and len(chosen) < k:
            best, best_v = None, -1e9
            for j, i in enumerate(cand):
                if count[self.cats[i]] >= per_cat:
                    continue
                sim = max((float(E[i] @ E[c]) for c in chosen), default=0.0)
                v = lam * rel[j] - (1 - lam) * sim
                if v > best_v:
                    best, best_v = j, v
            if best is None:
                break
            i = cand.pop(best)
            rel = np.delete(rel, best)
            chosen.append(i)
            count[self.cats[i]] += 1
        return chosen

    # ---- explanations
    def explain(self, row: int, x, xd, comps, bought: set[int]) -> dict:
        contrib = {name: self.weights.get(name, 0) * _z(v)[row] for name, v in comps.items()}
        top = max(contrib, key=contrib.get)
        reason = REASONS[top]
        if top == "itemknn":
            hist = np.nonzero(xd)[0]
            src = int(hist[np.argmax(self.models["itemknn"].S[hist, row] * xd[hist])])
            reason = reason.format(verb="اشتريت" if src in bought else "شاهدت", item=self.cat.items[src]["name"])
        elif top == "content":
            reason = reason.format(cat=self.cat.items[row]["category_ar"])
        total = sum(max(v, 0) for v in contrib.values()) or 1.0
        return {"reason": reason, "source": top,
                "mix": {k: round(max(v, 0) / total, 2) for k, v in contrib.items()}}

    def recommend(self, x, xd, bought, k=10, explain=True, **kw) -> list[dict]:
        rows, comps = self.rank(x, xd, bought, k=k, **kw)
        out = []
        for r in rows:
            item = {"id": self.cat.items[r]["id"]}
            if explain:
                item.update(self.explain(r, x, xd, comps, bought))
            out.append(item)
        return out

    # ---- item pages
    def similar(self, pid: int, k: int = 8) -> list[int]:
        r = self.cat.index[pid]
        s = 0.6 * _z(self.cat.emb @ self.cat.emb[r]) + 0.4 * _z(self.models["itemknn"].S[r])
        s[r] = -np.inf
        s[self.stock <= 0] = -np.inf
        return self.cat.ids(np.argsort(-s)[:k])

    def _bought_together(self, events, window: int = 2 * DAY):
        """Lift of item pairs bought by the same customer within two days."""
        by_user: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for u, pid, typ, ts in events:
            if typ == "purchase" and pid in self.cat.index:
                by_user[u].append((ts, self.cat.index[pid]))
        n = self.cat.n
        pair = np.zeros((n, n))
        single = np.zeros(n)
        baskets = 0
        for lst in by_user.values():
            lst.sort()
            i = 0
            while i < len(lst):                      # split purchases into baskets
                j = i
                while j + 1 < len(lst) and lst[j + 1][0] - lst[i][0] <= window:
                    j += 1
                items = {r for _, r in lst[i:j + 1]}
                baskets += 1
                for a in items:
                    single[a] += 1
                    for b in items:
                        if a != b:
                            pair[a, b] += 1
                i = j + 1
        p = single / max(baskets, 1)
        lift = (pair / max(baskets, 1)) / (np.outer(p, p) + 1e-12)
        lift[pair < 3] = 0                           # need real support, not noise
        self.pair_counts, self.lift, self.baskets = pair, lift, baskets

    def bought_together(self, pid: int, k: int = 4) -> list[dict]:
        r = self.cat.index[pid]
        order = np.argsort(-self.lift[r])[:k]
        return [{"id": self.cat.items[j]["id"], "lift": round(float(self.lift[r, j]), 1),
                 "count": int(self.pair_counts[r, j])} for j in order if self.lift[r, j] > 1.2]

    def cart_addons(self, cart_pids: list[int], k: int = 4) -> list[int]:
        rows = [self.cat.index[p] for p in cart_pids if p in self.cat.index]
        if not rows:
            return []
        s = self.lift[rows].sum(0) + 0.3 * self.models["itemknn"].S[rows].sum(0)
        s[rows] = -np.inf
        s[self.stock <= 0] = -np.inf
        return [self.cat.items[j]["id"] for j in np.argsort(-s)[:k] if np.isfinite(s[j]) and s[j] > 0]

    def trending(self, k: int = 10) -> list[int]:
        return self.cat.ids(np.argsort(-self.models["popular"].scores)[:k])

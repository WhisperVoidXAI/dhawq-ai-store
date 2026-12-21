"""Offline evaluation and a simulated A/B test.

Protocol (time-based, no peeking at the future):
  * validation: train on days 1-70, measure on days 71-80 -> tune the blend weights
  * test:       train on days 1-80, measure on days 81-90 with the tuned weights
A hit is a product the customer added to cart or bought in the measured window that
they had not already bought before it. Metrics @10: Recall, NDCG, HitRate, plus catalog
coverage. Every model is scored on the same users.

The A/B test replays the last day for every test customer: control shows the "most
popular" list, treatment shows the hybrid list. Clicks and purchases are drawn from
the simulation's hidden utility (with position bias), which the models never saw.
"""
from __future__ import annotations

import itertools
import math
from collections import defaultdict

import numpy as np

from .catalog import Catalog
from .recsys import DAY, HybridRecommender
from .simulate import World

K = 10


def split(events, t0: int, t1: int):
    train = [e for e in events if e[3] < t0]
    target: dict[int, set[int]] = defaultdict(set)
    for u, pid, typ, ts in events:
        if t0 <= ts < t1 and typ in ("cart", "purchase"):
            target[u].add(pid)
    return train, target


def _metrics(ranked: list[int], rel: set[int]) -> tuple[float, float, float]:
    hits = [1.0 if p in rel else 0.0 for p in ranked[:K]]
    dcg = sum(h / math.log2(i + 2) for i, h in enumerate(hits))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(rel), K)))
    return sum(hits) / len(rel), dcg / idcg if idcg else 0.0, float(any(hits))


def evaluate(rec: HybridRecommender, target: dict[int, set[int]], policies: dict) -> dict:
    """policies: name -> dict(weights=..., diversify=bool) or 'popular'."""
    cat = rec.cat
    res = {name: {"recall": [], "ndcg": [], "hit": [], "items": set()} for name in policies}
    n_users = 0
    for u, rel_ids in target.items():
        if u not in rec.inter.uindex:
            continue                                   # evaluate known customers only
        x, xd, bought = rec.user_vectors(u)
        rel = {p for p in rel_ids if cat.index[p] not in bought}
        if not rel:
            continue
        n_users += 1
        comps = rec.component_scores(x, xd)
        for name, pol in policies.items():
            if pol == "popular":
                s = comps["popular"].astype(float).copy()
                s[list(bought)] = -np.inf
                rows = [int(i) for i in np.argsort(-s)[:K]]
            elif "only" in pol:
                s = comps.get(pol["only"], np.zeros(cat.n)).astype(float).copy()
                s[list(bought)] = -np.inf
                rows = [int(i) for i in np.argsort(-s)[:K]]
            else:
                rows, _ = rec.rank(x, xd, bought, k=K, weights=pol.get("weights"), diversify=pol.get("diversify", False))
            ranked = cat.ids(rows)
            r, n, h = _metrics(ranked, rel)
            res[name]["recall"].append(r)
            res[name]["ndcg"].append(n)
            res[name]["hit"].append(h)
            res[name]["items"].update(ranked)
    out = {"users": n_users}
    for name, m in res.items():
        out[name] = {"recall": round(float(np.mean(m["recall"])), 4), "ndcg": round(float(np.mean(m["ndcg"])), 4),
                     "hit_rate": round(float(np.mean(m["hit"])), 4),
                     "coverage": round(len(m["items"]) / cat.n, 3)}
    return out


def tune_weights(cat: Catalog, events, t0: int, t1: int, log=print) -> tuple[dict, list]:
    train, target = split(events, t0, t1)
    rec = HybridRecommender(cat).fit(train, t0)
    grid = [0.0, 0.5, 1.0, 2.0]
    trials = []
    users = [u for u in target if u in rec.inter.uindex]
    cache = {}
    for u in users:
        x, xd, bought = rec.user_vectors(u)
        rel = {p for p in target[u] if cat.index[p] not in bought}
        if rel:
            from .recsys import _z
            comps = {k: _z(v) for k, v in rec.component_scores(x, xd).items()}
            cache[u] = (comps, bought, rel)
    for w in itertools.product(grid, repeat=4):
        if not any(w[:3]):
            continue
        weights = dict(zip(["als", "itemknn", "content", "popular"], w))
        nd = []
        for comps, bought, rel in cache.values():
            s = sum(weights[k] * v for k, v in comps.items()).astype(float)
            s[list(bought)] = -np.inf
            ranked = cat.ids(np.argsort(-s)[:K])
            nd.append(_metrics(ranked, rel)[1])
        trials.append((float(np.mean(nd)), weights))
    trials.sort(key=lambda t: -t[0])
    log(f"validation users={len(cache)} best ndcg={trials[0][0]:.4f} weights={trials[0][1]}")
    return trials[0][1], trials[:10]


def ab_test(world: World, rec: HybridRecommender, users: list[int], now: int, seed: int = 5,
            rounds: int = 20) -> dict:
    """Simulated online test: same customers, same day, two policies."""
    rng = np.random.default_rng(seed)
    cat = rec.cat
    prices = np.array([p["price"] for p in cat.items])
    pos_bias = 1 / np.log2(np.arange(K) + 2)
    stats = {"control": defaultdict(float), "treatment": defaultdict(float)}
    for u in users:
        x, xd, bought = rec.user_vectors(u)
        util = world.utility[u - 1] + world.trend_bonus
        s = rec.models["popular"].scores.astype(float).copy()
        s[list(bought)] = -np.inf
        lists = {"control": [int(i) for i in np.argsort(-s)[:K]],
                 "treatment": rec.rank(x, xd, bought, k=K, diversify=True)[0]}
        for arm, rows in lists.items():
            p_click = pos_bias[:len(rows)] / (1 + np.exp(-(util[rows] - 1.0)))
            p_buy = 0.3 / (1 + np.exp(-(util[rows] - 2.0)))
            for _ in range(rounds):                 # repeated visits smooth the estimate
                clicks = rng.random(len(rows)) < p_click
                buys = clicks & (rng.random(len(rows)) < p_buy)
                st = stats[arm]
                st["impressions"] += 1
                st["sessions_with_click"] += float(clicks.any())
                st["clicks"] += clicks.sum()
                st["orders"] += float(buys.any())
                st["revenue"] += float(prices[rows][buys].sum())
    out = {}
    for arm, st in stats.items():
        n = st["impressions"]
        out[arm] = {"ctr": round(st["sessions_with_click"] / n, 4), "clicks_per_visit": round(float(st["clicks"]) / n, 3),
                    "conversion": round(st["orders"] / n, 4), "revenue_per_visit": round(st["revenue"] / n, 2)}
    c, t = out["control"], out["treatment"]
    out["uplift"] = {k: round(float(t[k] / c[k] - 1) * 100, 1) if c[k] else None for k in c}
    out["visits_per_arm"] = int(stats["control"]["impressions"])
    return out


def run_all(cat: Catalog, world: World, events, end_ts: int, log=print) -> dict:
    t_val0, t_test0 = end_ts - 20 * DAY, end_ts - 10 * DAY
    weights, top_trials = tune_weights(cat, events, t_val0, t_test0, log)
    train, target = split(events, t_test0, end_ts + 1)
    rec = HybridRecommender(cat, weights).fit(train, t_test0)
    policies = {
        "popular": "popular",
        "content": {"only": "content"},
        "itemknn": {"only": "itemknn"},
        "als": {"only": "als"},
        "hybrid": {"weights": weights, "diversify": False},
        "hybrid_diverse": {"weights": weights, "diversify": True},
    }
    test = evaluate(rec, target, policies)
    log(f"test users={test['users']}")
    for name in policies:
        log(f"  {name:15s} {test[name]}")
    users = [u for u in target if u in rec.inter.uindex]
    ab = ab_test(world, rec, users, t_test0)
    log(f"A/B: {ab}")
    return {"weights": weights, "validation_top": [{"ndcg": round(n, 4), "weights": w} for n, w in top_trials[:5]],
            "test": test, "ab_test": ab, "k": K,
            "split": {"validation": "days 71-80 (train 1-70)", "test": "days 81-90 (train 1-80)"}}

"""Simulated shoppers for a Jordanian online store.

There is no public Arabic e-commerce interaction log, so the store is seeded with
synthetic customers whose behaviour follows an explicit, hidden utility model:

    utility(u, i) = taste for the category      (from the customer's personas)
                  + fit between price and budget
                  + product quality (rating + a hidden per-item term)
                  + loyalty to 1-2 favourite brands
                  + an idiosyncratic taste vector  · a content-derived item vector
                  - a penalty for products aimed at the other gender

Sessions pick an intent, browse a few products (softmax over utility), sometimes add
to cart and buy, and after a purchase often browse complementary products
(phone -> case, dress -> shoes). Two categories trend during the last two weeks.

Because the utility is known, the same function also scores what each policy shows
in the simulated A/B test (expected clicks and revenue), so the evaluation never
looks at its own predictions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np

from .catalog import Catalog

PERSONAS = {
    "mom":      {"ar": "أم عاملة", "gender": "نساء", "budget": 25,
                 "cats": {"beauty": 3, "skin-care": 3, "kitchen-accessories": 3, "groceries": 4, "home-decoration": 2,
                          "womens-bags": 1.5, "tops": 1}},
    "athlete":  {"ar": "شاب رياضي", "gender": "رجال", "budget": 30,
                 "cats": {"sports-accessories": 5, "mens-shoes": 3, "mens-shirts": 2, "groceries": 2,
                          "mobile-accessories": 1.5, "sunglasses": 1}},
    "techie":   {"ar": "محب التقنية", "gender": "رجال", "budget": 120,
                 "cats": {"smartphones": 4, "laptops": 3, "tablets": 3, "mobile-accessories": 4, "mens-watches": 1}},
    "fashion":  {"ar": "عاشقة الموضة", "gender": "نساء", "budget": 45,
                 "cats": {"womens-dresses": 4, "tops": 3, "womens-shoes": 3, "womens-bags": 3, "womens-jewellery": 2,
                          "sunglasses": 2, "fragrances": 2, "womens-watches": 1}},
    "cook":     {"ar": "طاهٍ منزلي", "gender": None, "budget": 15,
                 "cats": {"kitchen-accessories": 5, "groceries": 5, "home-decoration": 1}},
    "exec":     {"ar": "رجل أعمال", "gender": "رجال", "budget": 150,
                 "cats": {"mens-watches": 3, "mens-shirts": 3, "fragrances": 3, "laptops": 2, "sunglasses": 2,
                          "mens-shoes": 2}},
    "student":  {"ar": "طالب جامعي", "gender": None, "budget": 20,
                 "cats": {"mobile-accessories": 4, "tablets": 2, "laptops": 1, "sports-accessories": 2, "groceries": 2,
                          "sunglasses": 1}},
    "skincare": {"ar": "مهتمة بالعناية", "gender": "نساء", "budget": 30,
                 "cats": {"skin-care": 5, "beauty": 4, "fragrances": 3, "womens-jewellery": 1}},
    "nester":   {"ar": "يؤثث بيتاً جديداً", "gender": None, "budget": 80,
                 "cats": {"furniture": 4, "home-decoration": 4, "kitchen-accessories": 3}},
}
PERSONA_SHARE = {"mom": 14, "athlete": 12, "techie": 13, "fashion": 13, "cook": 10, "exec": 8, "student": 14,
                 "skincare": 9, "nester": 7}

COMPLEMENTS = {
    "smartphones": ["mobile-accessories"], "tablets": ["mobile-accessories"], "laptops": ["mobile-accessories"],
    "beauty": ["skin-care", "beauty"], "skin-care": ["beauty"], "fragrances": ["womens-jewellery", "fragrances"],
    "womens-dresses": ["womens-shoes", "womens-bags", "womens-jewellery"], "tops": ["womens-bags", "sunglasses"],
    "womens-shoes": ["womens-bags"], "mens-shirts": ["mens-shoes", "mens-watches"], "mens-shoes": ["mens-shirts"],
    "kitchen-accessories": ["groceries", "kitchen-accessories"], "groceries": ["groceries", "kitchen-accessories"],
    "furniture": ["home-decoration"], "home-decoration": ["furniture", "kitchen-accessories"],
    "sports-accessories": ["groceries", "sports-accessories"],
}
TRENDING = {"sports-accessories": 0.9, "fragrances": 0.8}   # boosted in the last 14 days

MALE = ["أحمد", "محمد", "عمر", "خالد", "يوسف", "زيد", "سامر", "ليث", "مراد", "فراس", "حمزة", "طارق", "باسل", "رامي",
        "عبدالله", "مالك", "أنس", "قيس", "نزار", "هاني"]
FEMALE = ["سارة", "ليلى", "رنا", "دانة", "هبة", "نور", "سلمى", "رهف", "ديما", "لانا", "جنى", "تالا", "ميس", "روان",
          "آية", "شهد", "بيان", "لين", "غدير", "ريم"]
FAMILY = ["الخطيب", "العمري", "الزعبي", "الحسن", "النجار", "المصري", "الشريف", "الرواشدة", "العبادي", "القضاة",
          "الحوراني", "الطراونة", "البطاينة", "الكيلاني", "عبيدات"]
CITIES = ["عمّان", "عمّان", "عمّان", "إربد", "الزرقاء", "العقبة", "السلط", "مادبا", "جرش", "الكرك"]

EVENT_TYPES = ("view", "cart", "purchase")


@dataclass
class World:
    """Hidden ground truth of the simulation (never shown to the models)."""
    cat: Catalog
    persona_of: list[str]
    mix: np.ndarray            # (n_users, n_personas) persona mixture
    utility: np.ndarray        # (n_users, n_items) static utility
    users: list[dict] = field(default_factory=list)
    trend_bonus: np.ndarray | None = None   # (n_items,) extra utility in the trending window


def build_world(cat: Catalog, n_users: int = 2000, seed: int = 7) -> World:
    rng = np.random.default_rng(seed)
    keys = list(PERSONAS)
    cats = [p["category"] for p in cat.items]
    share = np.array([PERSONA_SHARE[k] for k in keys], float)
    share /= share.sum()

    # category taste matrix (persona x item)
    taste = np.full((len(keys), cat.n), -2.5)
    for k, key in enumerate(keys):
        w = PERSONAS[key]["cats"]
        for i, c in enumerate(cats):
            if c in w:
                taste[k, i] = np.log(w[c])

    prices = np.array([p["price"] for p in cat.items])
    rating = np.array([p["rating"] for p in cat.items])
    item_q = rng.normal(0, 0.45, cat.n) + 0.5 * (rating - rating.mean())
    proj = rng.normal(0, 1, (cat.emb.shape[1], 8)) / np.sqrt(cat.emb.shape[1])
    item_lat = cat.emb @ proj
    item_lat /= item_lat.std(0, keepdims=True)
    brands = np.array([p["brand"] or f"_{p['id']}" for p in cat.items])
    audience = np.array([p["audience"] for p in cat.items])

    persona_of, mixes, utils, users = [], [], [], []
    for u in range(n_users):
        main = rng.choice(len(keys), p=share)
        second = rng.choice(len(keys), p=share)
        mix = np.zeros(len(keys))
        mix[main] += 0.75
        mix[second] += 0.25
        key = keys[main]
        gender = PERSONAS[key]["gender"] or ("رجال" if rng.random() < 0.5 else "نساء")
        budget = PERSONAS[key]["budget"] * np.exp(rng.normal(0, 0.45))
        cat_taste = np.log(np.exp(taste).T @ mix + 1e-6)          # mixture over personas
        price_fit = -0.9 * np.abs(np.log(prices / budget))
        price_fit -= np.where(prices > 6 * budget, 3.0, 0.0)
        fav_pool = np.where(cat_taste > 0)[0]
        fav_brands = set(rng.choice(brands[fav_pool], size=min(2, len(fav_pool)), replace=False)) if len(fav_pool) else set()
        brand = np.array([1.0 if b in fav_brands else 0.0 for b in brands])
        z = rng.normal(0, 1, 8)
        idio = 0.55 * (item_lat @ z) / np.sqrt(8)
        other = "نساء" if gender == "رجال" else "رجال"
        gender_pen = np.where(audience == other, -2.5, 0.0)
        utils.append(1.3 * cat_taste + price_fit + item_q + brand + idio + gender_pen)
        mixes.append(mix)
        persona_of.append(key)
        first = (MALE if gender == "رجال" else FEMALE)[rng.integers(20)]
        users.append({"id": u + 1, "name": f"{first} {FAMILY[rng.integers(len(FAMILY))]}",
                      "city": CITIES[rng.integers(len(CITIES))], "gender": gender,
                      "persona": key, "persona_ar": PERSONAS[key]["ar"],
                      "second_persona": keys[second], "budget": round(float(budget), 1)})

    trend = np.array([TRENDING.get(c, 0.0) for c in cats])
    return World(cat, persona_of, np.array(mixes), np.array(utils), users, trend)


def _softmax_pick(rng, scores: np.ndarray, temp: float = 0.8) -> int:
    z = (scores - scores.max()) / temp
    p = np.exp(z)
    p /= p.sum()
    return int(rng.choice(len(scores), p=p))


def simulate_events(world: World, days: int = 90, end: datetime | None = None, seed: int = 11) -> list[tuple]:
    """Return events as (user_id, product_id, type, unix_ts), sorted by time."""
    rng = np.random.default_rng(seed)
    cat = world.cat
    end = end or datetime(2026, 12, 20, 22, 0)
    start = end - timedelta(days=days)
    cats = np.array([p["category"] for p in cat.items])
    by_cat = {c: np.where(cats == c)[0] for c in set(cats)}
    keys = list(PERSONAS)
    events: list[tuple] = []

    for u, user in enumerate(world.users):
        activity = rng.gamma(2.0, 4.0)                       # sessions over the whole window
        n_sessions = max(1, rng.poisson(activity))
        util = world.utility[u]
        # intent distribution over categories from the persona mixture
        intent_w: dict[str, float] = {}
        for k, m in zip(keys, world.mix[u]):
            if m == 0:
                continue
            tot = sum(PERSONAS[k]["cats"].values())
            for c, w in PERSONAS[k]["cats"].items():
                intent_w[c] = intent_w.get(c, 0) + m * w / tot
        for _ in range(n_sessions):
            t = start + timedelta(seconds=float(rng.uniform(0, days * 86400)))
            recent = (end - t).days < 14
            names = list(intent_w)
            w = np.array([intent_w[c] * (1 + (TRENDING.get(c, 0) if recent else 0)) for c in names])
            intent = names[rng.choice(len(names), p=w / w.sum())] if rng.random() > 0.12 else str(rng.choice(cats))
            u_now = util + (world.trend_bonus if recent else 0)
            seen: set[int] = set()
            last = None
            for _v in range(int(rng.integers(2, 8))):
                if last is not None and rng.random() < 0.25 and cats[last] in COMPLEMENTS:
                    pool = by_cat[str(rng.choice(COMPLEMENTS[cats[last]]))]
                else:
                    pool = by_cat[intent]
                pool = np.array([i for i in pool if i not in seen])
                if len(pool) == 0:
                    break
                scores = u_now[pool].copy()
                if last is not None:   # keep browsing similar things
                    scores += 1.2 * (cat.emb[pool] @ cat.emb[last])
                i = int(pool[_softmax_pick(rng, scores)])
                seen.add(i)
                last = i
                t += timedelta(seconds=float(rng.uniform(20, 140)))
                pid = cat.items[i]["id"]
                events.append((user["id"], pid, "view", int(t.timestamp())))
                if rng.random() < 1 / (1 + np.exp(-(u_now[i] - 2.2))) * 0.55:
                    t += timedelta(seconds=float(rng.uniform(5, 60)))
                    events.append((user["id"], pid, "cart", int(t.timestamp())))
                    if rng.random() < 0.6:
                        t += timedelta(seconds=float(rng.uniform(30, 300)))
                        events.append((user["id"], pid, "purchase", int(t.timestamp())))
                        comps = COMPLEMENTS.get(cats[i])
                        if comps and rng.random() < 0.45:   # basket completion
                            pool = np.array([j for j in by_cat[str(rng.choice(comps))] if j not in seen])
                            if len(pool):
                                j = int(pool[_softmax_pick(rng, u_now[pool] + 1.5 * (cat.emb[pool] @ cat.emb[i]))])
                                seen.add(j)
                                t += timedelta(seconds=float(rng.uniform(10, 90)))
                                events.append((user["id"], cat.items[j]["id"], "view", int(t.timestamp())))
                                if rng.random() < 1 / (1 + np.exp(-(u_now[j] - 1.5))) * 0.6:
                                    events.append((user["id"], cat.items[j]["id"], "cart", int(t.timestamp()) + 20))
                                    events.append((user["id"], cat.items[j]["id"], "purchase", int(t.timestamp()) + 60))
    events.sort(key=lambda e: e[3])
    return events

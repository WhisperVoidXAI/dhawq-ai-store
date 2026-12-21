"""Dhawq store API (FastAPI) + static storefront and admin dashboard."""
from __future__ import annotations

import asyncio
import json
import threading
import time
from collections import Counter, defaultdict
from contextlib import asynccontextmanager
from datetime import datetime

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .assistant import Assistant
from .catalog import Catalog
from .config import ROOT, Settings
from .db import Database
from .evaluate import run_all
from .llm import LLM
from .recsys import DAY, HybridRecommender, history_vector
from .search import SearchEngine
from .simulate import build_world, simulate_events

SIM_END = datetime(2026, 12, 20, 22, 0)
SHOWCASE = ["fashion", "techie", "athlete", "mom", "exec", "nester", "skincare", "cook", "student"]


class EventIn(BaseModel):
    user_id: int
    product_id: int
    type: str = Field(pattern="^(view|cart|purchase)$")


class CheckoutItem(BaseModel):
    id: int
    qty: int = Field(1, ge=1, le=20)
    from_rec: bool = False


class CheckoutIn(BaseModel):
    user_id: int
    items: list[CheckoutItem] = Field(min_length=1, max_length=50)


class ChatIn(BaseModel):
    user_id: int
    messages: list[dict] = Field(min_length=1, max_length=20)


class Service:
    def __init__(self, s: Settings, llm: LLM | None = None, n_users: int = 2000):
        self.s = s
        self.cat = Catalog.load(s.data_dir)
        self.db = Database(s.db_path)
        self.llm = llm or LLM(s)
        self.world = build_world(self.cat, n_users=n_users)
        if not self.db.is_seeded():
            self.db.seed(self.world.users, simulate_events(self.world))
        self.metrics_file = s.data_dir / "metrics.json"
        self.metrics = json.loads(self.metrics_file.read_text(encoding="utf-8")) if self.metrics_file.exists() else None
        self.search = SearchEngine(self.cat, self.llm)
        self.assistant = Assistant(self.cat, self.llm, self.search)
        self.train_lock = threading.Lock()
        self.training = False
        self.rec: HybridRecommender | None = None
        self.train()
        self.showcase = self._pick_showcase()

    # ---- training
    def train(self) -> dict:
        with self.train_lock:
            self.training = True
            t = time.time()
            events = self.db.all_events()
            weights = (self.metrics or {}).get("weights")
            rec = HybridRecommender(self.cat, weights).fit(events, int(time.time()))
            self.rec = rec
            self.model_info = {"trained_at": int(time.time()), "seconds": round(time.time() - t, 2),
                               "events": len(events), "customers": len(rec.inter.users), "products": self.cat.n,
                               "weights": rec.weights, "baskets": rec.baskets}
            self.training = False
            return self.model_info

    def evaluate(self) -> dict:
        sim = [e for e in self.db.all_events() if e[3] <= int(SIM_END.timestamp())]
        m = run_all(self.cat, self.world, sim, int(SIM_END.timestamp()), log=lambda *_: None)
        m["generated_at"] = int(time.time())
        self.metrics_file.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
        self.metrics = m
        if self.rec is not None:                    # serve with the tuned blend straight away
            self.rec.weights = dict(m["weights"])
            self.model_info["weights"] = self.rec.weights
        return m

    def _pick_showcase(self) -> list[dict]:
        rows = self.db.q("SELECT u.id, u.persona, u.name, u.city, u.persona_ar, "
                         "SUM(e.type='purchase') buys, COUNT(*) n FROM users u JOIN events e ON e.user_id=u.id "
                         "WHERE u.live=0 GROUP BY u.id")
        second = {u["id"]: u["second_persona"] for u in self.world.users}
        best: dict[str, dict] = {}
        for r in rows:
            pure = second.get(r["id"]) == r["persona"]
            key = (pure, r["buys"], r["n"])
            if r["persona"] in SHOWCASE and (r["persona"] not in best or key > best[r["persona"]]["_k"]):
                best[r["persona"]] = {**r, "_k": key}
        return [{k: v for k, v in best[p].items() if k != "_k"} for p in SHOWCASE if p in best]

    # ---- per-user state
    def user_state(self, uid: int):
        events = self.db.user_events(uid)
        x, xd, bought = history_vector(events, self.cat, int(time.time()))
        return events, x, xd, bought

    def card(self, pid: int, **extra) -> dict:
        p = self.cat.by_id[pid]
        keys = ("id", "name", "brand", "category", "category_ar", "price", "old_price", "rating", "image", "stock",
                "audience")
        return {**{k: p[k] for k in keys}, **extra}

    def home(self, uid: int) -> dict:
        rec = self.rec
        events, x, xd, bought = self.user_state(uid)
        sections = []
        recent = {self.cat.index[e[1]] for e in events if e[2] == "view" and e[3] > time.time() - 6 * 3600}
        personal = rec.recommend(x, xd, bought, k=12, exclude=recent)   # just-viewed items live in "because"
        known = bool(x.any())
        sections.append({"key": "for_you", "title": "مختارة لك" if known else "الأكثر طلباً في ذوق",
                         "subtitle": "توصيات شخصية تتغير مع كل نقرة" if known else "تصفّح أي منتج وستتغير هذه التوصيات فوراً",
                         "items": [self.card(r["id"], reason=r["reason"], source=r["source"], mix=r["mix"])
                                   for r in personal]})
        last_view = next((e for e in reversed(events) if e[2] == "view"), None)
        if last_view:
            name = self.cat.by_id[last_view[1]]["name"]
            sections.append({"key": "because", "title": f"لأنك شاهدت «{name}»", "subtitle": "منتجات مشابهة",
                             "items": [self.card(i) for i in rec.similar(last_view[1], 8)]})
        sections.append({"key": "trending", "title": "رائج هذا الأسبوع", "subtitle": "الأكثر تفاعلاً في آخر أيام",
                         "items": [self.card(i) for i in rec.trending(10)]})
        comps = rec.component_scores(x, xd)
        score = rec.blend(comps)
        deals = sorted([p for p in self.cat.items if p["old_price"]],
                       key=lambda p: -score[self.cat.index[p["id"]]])[:10]
        sections.append({"key": "deals", "title": "عروض تناسبك", "subtitle": "خصومات مرتّبة حسب ذوقك",
                         "items": [self.card(p["id"]) for p in deals]})
        return {"user": self.profile(uid, events), "sections": sections}

    def profile(self, uid: int, events=None) -> dict:
        u = self.db.user(uid)
        if not u:
            raise HTTPException(404, "العميل غير موجود")
        events = events if events is not None else self.db.user_events(uid)
        catw: Counter = Counter()
        spend = 0.0
        for _u, pid, typ, _ts in events:
            p = self.cat.by_id.get(pid)
            if not p:
                continue
            catw[p["category_ar"]] += {"view": 1, "cart": 3, "purchase": 5}[typ]
            if typ == "purchase":
                spend += p["price"]
        tot = sum(catw.values()) or 1
        buys = [e for e in events if e[2] == "purchase"]
        views = [e for e in events if e[2] == "view"]
        return {"id": u["id"], "name": u["name"], "city": u["city"], "persona": u["persona_ar"], "live": bool(u["live"]),
                "stats": {"views": len(views), "purchases": len(buys), "spend": round(spend, 2)},
                "top_categories": [{"name": c, "share": round(w / tot, 2)} for c, w in catw.most_common(5)],
                "recent_purchases": [self.card(e[1], ts=e[3]) for e in buys[-5:][::-1]],
                "recent_views": [self.card(pid) for pid in list(dict.fromkeys(e[1] for e in reversed(views)))[:6]]}

    def product(self, pid: int, uid: int | None) -> dict:
        if pid not in self.cat.by_id:
            raise HTTPException(404, "المنتج غير موجود")
        p = dict(self.cat.by_id[pid])
        together = [{**self.card(t["id"]), "lift": t["lift"], "count": t["count"]}
                    for t in self.rec.bought_together(pid)]
        return {"product": p, "similar": [self.card(i) for i in self.rec.similar(pid, 8)], "together": together}

    def overview(self) -> dict:
        events = self.db.all_events()
        now = int(time.time())
        prices = {p["id"]: p["price"] for p in self.cat.items}
        cat_of = {p["id"]: p["category_ar"] for p in self.cat.items}
        day0 = int(SIM_END.timestamp()) - 89 * DAY
        rev_day = defaultdict(float)
        orders_day = defaultdict(int)
        by_cat = defaultdict(float)
        buyers, revenue, n_buy, n_view, n_cart = set(), 0.0, 0, 0, 0
        for u, pid, typ, ts in events:
            if typ == "view":
                n_view += 1
            elif typ == "cart":
                n_cart += 1
            else:
                n_buy += 1
                revenue += prices.get(pid, 0)
                buyers.add(u)
                by_cat[cat_of.get(pid, "")] += prices.get(pid, 0)
                d = (ts - day0) // DAY
                if 0 <= d < 92:
                    rev_day[int(d)] += prices.get(pid, 0)
                    orders_day[int(d)] += 1
        days = max(rev_day) + 1 if rev_day else 0
        pairs = []
        rec = self.rec
        iu = np.triu_indices(self.cat.n, 1)
        lifts = rec.lift[iu]
        for k in np.argsort(-(lifts * np.log1p(rec.pair_counts[iu])))[:10]:
            a, b = int(iu[0][k]), int(iu[1][k])
            if rec.lift[a, b] > 1:
                pairs.append({"a": self.card(self.cat.items[a]["id"]), "b": self.card(self.cat.items[b]["id"]),
                              "lift": round(float(rec.lift[a, b]), 1), "count": int(rec.pair_counts[a, b])})
        live_orders = self.db.q("SELECT o.*, u.name FROM orders o LEFT JOIN users u ON u.id=o.user_id "
                                "ORDER BY o.id DESC LIMIT 10")
        personas = Counter(u["persona_ar"] for u in self.world.users)
        return {
            "kpi": {"customers": len(rec.inter.users), "buyers": len(buyers), "revenue": round(revenue),
                    "orders": n_buy, "views": n_view, "carts": n_cart,
                    "view_to_cart": round(n_cart / max(n_view, 1), 3), "cart_to_buy": round(n_buy / max(n_cart, 1), 3),
                    "aov": round(revenue / max(n_buy, 1), 2)},
            "revenue_series": {"start": day0, "values": [round(rev_day.get(d, 0), 1) for d in range(days)],
                               "orders": [orders_day.get(d, 0) for d in range(days)]},
            "by_category": sorted([{"name": k, "revenue": round(v)} for k, v in by_cat.items()],
                                  key=lambda r: -r["revenue"])[:10],
            "trending": [self.card(i, score=round(float(rec.models["popular"].scores[self.cat.index[i]]), 2))
                         for i in rec.trending(8)],
            "pairs": pairs, "personas": [{"name": k, "count": v} for k, v in personas.most_common()],
            "evaluation": self.metrics, "model": self.model_info, "training": self.training,
            "live_events": [{**e, "product": self.cat.by_id.get(e["product_id"], {}).get("name")}
                            for e in self.db.live_events(20)],
            "live_orders": [{**o, "items": json.loads(o["items"])} for o in live_orders],
            "ai": self.llm.enabled, "now": now,
        }


def create_app(settings: Settings | None = None, llm: LLM | None = None, n_users: int = 2000) -> FastAPI:
    s = settings or Settings()
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        svc = await asyncio.to_thread(Service, s, llm, n_users)
        state["svc"] = svc
        if svc.metrics is None:                     # first run: evaluate in the background
            threading.Thread(target=svc.evaluate, daemon=True).start()
        yield

    app = FastAPI(title="Dhawq — AI store", lifespan=lifespan)

    @app.middleware("http")
    async def no_cache_static(request, call_next):
        resp = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/") and not request.url.path.startswith("/static/img/"):
            resp.headers["Cache-Control"] = "no-cache"
        return resp

    def svc() -> Service:
        return state["svc"]

    def uid_ok(uid: int) -> int:
        if not svc().db.user(uid):
            raise HTTPException(404, "العميل غير موجود")
        return uid

    @app.get("/api/status")
    def status():
        return {"ok": True, "ai": svc().llm.enabled, "products": svc().cat.n, "model": svc().model_info}

    @app.get("/api/demo-users")
    def demo_users():
        return [{"id": u["id"], "name": u["name"], "persona": u["persona_ar"], "city": u["city"],
                 "purchases": u["buys"]} for u in svc().showcase]

    @app.post("/api/visitor")
    def visitor():
        u = svc().db.new_visitor()
        return {"id": u["id"], "name": u["name"]}

    @app.get("/api/categories")
    def categories():
        counts = Counter(p["category"] for p in svc().cat.items)
        return [{"key": k, "name": v, "count": counts[k]} for k, v in svc().cat.categories()]

    @app.get("/api/catalog")
    def catalog(category: str | None = None, sort: str = "personal", user_id: int | None = None):
        sv = svc()
        items = [p for p in sv.cat.items if not category or p["category"] == category]
        if sort == "price_asc":
            items.sort(key=lambda p: p["price"])
        elif sort == "price_desc":
            items.sort(key=lambda p: -p["price"])
        elif sort == "rating":
            items.sort(key=lambda p: -p["rating"])
        else:
            score = sv.rec.models["popular"].scores
            if user_id:
                _e, x, xd, _b = sv.user_state(user_id)
                score = sv.rec.blend(sv.rec.component_scores(x, xd))
            items.sort(key=lambda p: -score[sv.cat.index[p["id"]]])
        return [sv.card(p["id"]) for p in items]

    @app.get("/api/home")
    def home(user_id: int):
        return svc().home(uid_ok(user_id))

    @app.get("/api/users/{uid}")
    def user(uid: int):
        return svc().profile(uid)

    @app.get("/api/products/{pid}")
    def product(pid: int, user_id: int | None = None):
        return svc().product(pid, user_id)

    @app.post("/api/events")
    def event(e: EventIn):
        sv = svc()
        uid_ok(e.user_id)
        if e.product_id not in sv.cat.by_id:
            raise HTTPException(404, "المنتج غير موجود")
        sv.db.add_event(e.user_id, e.product_id, e.type)
        return {"ok": True}

    @app.get("/api/cart/addons")
    def addons(ids: str, user_id: int | None = None):
        sv = svc()
        pids = [int(i) for i in ids.split(",") if i.strip().isdigit()]
        return [sv.card(i) for i in sv.rec.cart_addons(pids)]

    @app.post("/api/checkout")
    def checkout(c: CheckoutIn):
        sv = svc()
        uid_ok(c.user_id)
        items, total, from_rec = [], 0.0, 0
        for it in c.items:
            p = sv.cat.by_id.get(it.id)
            if not p:
                raise HTTPException(404, f"المنتج {it.id} غير موجود")
            for _ in range(it.qty):
                sv.db.add_event(c.user_id, it.id, "purchase")
            total += p["price"] * it.qty
            from_rec += int(it.from_rec)
            items.append({"id": it.id, "name": p["name"], "qty": it.qty, "price": p["price"], "from_rec": it.from_rec})
        oid = sv.db.add_order(c.user_id, items, round(total, 2), from_rec)
        return {"order_id": oid, "total": round(total, 2), "items": items}

    @app.get("/api/search")
    async def search(q: str, user_id: int | None = None):
        sv = svc()
        q = q.strip()[:200]
        if not q:
            raise HTTPException(400, "اكتب ما تبحث عنه")
        personal = None
        if user_id:
            _e, x, xd, _b = sv.user_state(user_id)
            if x.any():
                personal = sv.rec.blend(sv.rec.component_scores(x, xd))
        r = await sv.search.search(q, personal)
        r["items"] = [sv.card(i) for i in r.pop("results")]
        return r

    @app.post("/api/assistant")
    async def assistant(c: ChatIn):
        sv = svc()
        uid_ok(c.user_id)
        _e, x, xd, bought = sv.user_state(c.user_id)
        personal = [r["id"] for r in sv.rec.recommend(x, xd, bought, k=6, explain=False)] if x.any() else []
        prof = sv.profile(c.user_id)
        about = f"اسمه {prof['name'] if not prof['live'] else 'غير معروف'}، {prof['persona']}، يهتم بـ {', '.join(t['name'] for t in prof['top_categories'][:3]) or 'غير معروف بعد'}"
        r = await sv.assistant.reply(c.messages, personal, about)
        r["items"] = [sv.card(i) for i in r.pop("products")]
        return r

    @app.get("/api/admin/overview")
    def overview():
        return svc().overview()

    @app.post("/api/admin/retrain")
    async def retrain():
        sv = svc()
        if sv.training:
            raise HTTPException(409, "التدريب جارٍ بالفعل")
        return await asyncio.to_thread(sv.train)

    @app.post("/api/admin/evaluate")
    async def reevaluate():
        return await asyncio.to_thread(svc().evaluate)

    static = ROOT / "static"
    app.mount("/static", StaticFiles(directory=static), name="static")

    @app.get("/")
    def index():
        return FileResponse(static / "index.html")

    return app


def run() -> None:
    import uvicorn
    uvicorn.run(create_app(), host="127.0.0.1", port=8060)


if __name__ == "__main__":
    run()

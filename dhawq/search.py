"""Arabic natural-language product search.

"هدية لأمي تحت 30 دينار" -> {occasion: هدية, audience: نساء, max_price: 30} + a semantic query.

1. Understand: Gemini turns the query into validated filters; a rule-based Arabic parser
   is the fallback (no key, quota, timeout) and also fills in anything the model missed.
2. Retrieve: hard filters (price, category, audience), then rank by
   semantic similarity (Gemini embeddings) + Arabic lexical match + a light
   personal boost from the recommender.
"""
from __future__ import annotations

import asyncio
import re
from collections import OrderedDict

import numpy as np

from .catalog import Catalog
from .llm import LLM

DIACRITICS = re.compile(r"[\u064B-\u0652\u0640]")
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def norm(s: str) -> str:
    s = DIACRITICS.sub("", s.lower().translate(ARABIC_DIGITS))
    s = re.sub("[إأآٱ]", "ا", s).replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    return s


STOP = {norm(w) for w in "ابحث عن بدي اريد أريد ممكن شي شيء في من على الى إلى مع او أو و لل ال هل عندكم بدنا ابغى أبغى "
        "اعطيني اعرض لي ل ب دينار دنانير د.ا jod jd تحت اقل أقل اكثر أكثر فوق حتى بين سعر بسعر ارخص أرخص رخيص "
        "اغلى أغلى افضل أفضل".split()}

CATEGORY_WORDS = {
    "smartphones": "موبايل جوال هاتف تلفون تليفون ايفون آيفون سامسونج smartphone phone",
    "laptops": "لابتوب لاب توب كمبيوتر حاسوب ماك بوك laptop",
    "tablets": "تابلت ايباد آيباد لوحي tablet",
    "mobile-accessories": "شاحن سماعه سماعات كفر غطاء كابل باور بانك airpods",
    "fragrances": "عطر عطور برفان بارفان perfume",
    "beauty": "مكياج ماسكارا احمر شفاه ظلال بودره روج",
    "skin-care": "بشره كريم سيروم مرطب غسول عنايه",
    "womens-bags": "شنطه شنط حقيبه حقائب",
    "womens-dresses": "فستان فساتين",
    "tops": "بلوزه بلايز توب",
    "womens-jewellery": "مجوهرات خاتم سلسال اسواره حلق ذهب",
    "sunglasses": "نظاره نظارات شمسيه",
    "kitchen-accessories": "مطبخ طبخ طناجر مقلاه خلاط سكاكين",
    "groceries": "اكل طعام بقاله مواد غذائيه فواكه خضار لحمه",
    "furniture": "اثاث كنبه سرير طاوله كرسي",
    "home-decoration": "ديكور زينه مزهريه لوحه",
    "sports-accessories": "رياضه رياضي جيم كره تمارين",
    "mens-shirts": "قميص قمصان",
    "mens-watches": "ساعه ساعات",
    "womens-watches": "ساعه ساعات",
    "mens-shoes": "حذاء احذيه بوط كندره سنيكرز",
    "womens-shoes": "حذاء احذيه كعب صندل",
}
AUDIENCE_WORDS = {
    "نساء": "لامي لماما لزوجتي لاختي لبنتي لصديقتي لخطيبتي نسائي نسائيه للنساء لها بنات ستات امي ماما زوجتي اختي",
    "رجال": "لابي لبابا لابوي لزوجي لاخي لصديقي لخطيبي رجالي رجاليه للرجال له شباب ابي بابا زوجي اخي",
    "أطفال": "لابني لطفل اطفال للاطفال ولاد",
}
OCCASIONS = {"هدية": "هديه هدايا", "رياضة": "رياضه جيم", "سفر": "سفر رحله", "عمل": "دوام مكتب شغل",
             "مدرسة": "مدرسه جامعه دراسه", "المنزل": "بيت منزل", "مناسبات": "عرس حفله سهره مناسبه"}

SEARCH_PROMPT = """أنت محرك فهم بحث لمتجر إلكتروني أردني (الأسعار بالدينار). حوّل طلب العميل إلى فلاتر JSON:
{"categories": [مفاتيح من القائمة فقط أو []], "max_price": رقم أو null, "min_price": رقم أو null,
 "audience": "نساء" أو "رجال" أو "أطفال" أو null, "occasion": واحدة من %s أو null,
 "sort": "relevance" أو "price_asc" أو "price_desc" أو "rating",
 "keywords": "صياغة عربية قصيرة لما يريده العميل للبحث الدلالي"}
- "لأمي" أو "لزوجتي" تعني audience نساء، و"لأبي" تعني رجال.
- لا تحدد categories إلا إذا كان الطلب واضحاً في نوع المنتج؛ "هدية" وحدها ليست فئة.
- "رخيص" تعني sort price_asc.
الفئات: %s
الطلب: %s"""


def rule_parse(query: str, cat: Catalog) -> dict:
    q = norm(query)
    words = re.findall(r"[\w.]+", q)
    out = {"categories": [], "max_price": None, "min_price": None, "audience": None, "occasion": None,
           "sort": "relevance"}
    m = re.search(r"بين\s*(\d+(?:\.\d+)?)\s*(?:و|الى|-)\s*(\d+(?:\.\d+)?)", q)
    if m:
        out["min_price"], out["max_price"] = sorted([float(m.group(1)), float(m.group(2))])
    m = re.search(r"(?:تحت|اقل من|باقل من|ما يزيد عن|لا يزيد عن|حتى|حدود|بحدود|ميزانيتي|ميزانيه|الميزانيه|ب)\s*"
                  r"(\d+(?:\.\d+)?)", q)
    if m and out["max_price"] is None:
        out["max_price"] = float(m.group(1))
    m = re.search(r"(?:فوق|اكثر من|اعلى من|ابتداء من)\s*(\d+(?:\.\d+)?)", q)
    if m:
        out["min_price"] = float(m.group(1))
    for aud, ws in AUDIENCE_WORDS.items():
        if any(w in ws.split() for w in words):
            out["audience"] = aud
            break
    for occ, ws in OCCASIONS.items():
        if any(w in ws.split() for w in words):
            out["occasion"] = occ
            break
    valid = {k for k, _ in cat.categories()}
    for key, ws in CATEGORY_WORDS.items():
        vocab = set(ws.split())
        if any(w in vocab or (w.startswith("ال") and w[2:] in vocab) or (w.startswith("لل") and w[2:] in vocab)
               for w in words) and key in valid:
            out["categories"].append(key)
    # gendered categories: keep the side that matches the audience
    if out["audience"] in ("نساء", "رجال") and len(out["categories"]) > 1:
        other = "mens-" if out["audience"] == "نساء" else "womens-"
        out["categories"] = [c for c in out["categories"] if not c.startswith(other)] or out["categories"]
    if re.search(r"ارخص|رخيص|اقتصادي", q):
        out["sort"] = "price_asc"
    elif re.search(r"اغلى|فخم|فاخر", q):
        out["sort"] = "price_desc"
    elif re.search(r"افضل|اعلى تقييم|الاحسن", q):
        out["sort"] = "rating"
    out["keywords"] = query
    return out


def validate(f: dict, cat: Catalog) -> dict:
    valid = {k for k, _ in cat.categories()}

    def num(v):
        try:
            v = float(v)
            return v if 0 < v < 100000 else None
        except (TypeError, ValueError):
            return None
    return {
        "categories": [c for c in (f.get("categories") or []) if c in valid][:4],
        "max_price": num(f.get("max_price")), "min_price": num(f.get("min_price")),
        "audience": f.get("audience") if f.get("audience") in ("نساء", "رجال", "أطفال") else None,
        "occasion": f.get("occasion") if f.get("occasion") in OCCASIONS else None,
        "sort": f.get("sort") if f.get("sort") in ("relevance", "price_asc", "price_desc", "rating") else "relevance",
        "keywords": str(f.get("keywords") or "")[:200],
    }


def chips(f: dict, cat: Catalog) -> list[str]:
    names = dict(cat.categories())
    out = [f"الفئة: {names[c]}" for c in f["categories"]]
    if f["min_price"] and f["max_price"]:
        out.append(f"السعر: {f['min_price']:g}–{f['max_price']:g} د.أ")
    elif f["max_price"]:
        out.append(f"السعر: حتى {f['max_price']:g} د.أ")
    elif f["min_price"]:
        out.append(f"السعر: من {f['min_price']:g} د.أ")
    if f["audience"]:
        out.append(f"لـ: {f['audience']}")
    if f["occasion"]:
        out.append(f"المناسبة: {f['occasion']}")
    out += {"price_asc": ["الأرخص أولاً"], "price_desc": ["الأغلى أولاً"], "rating": ["الأعلى تقييماً"]}.get(f["sort"], [])
    return out


class SearchEngine:
    def __init__(self, cat: Catalog, llm: LLM):
        self.cat, self.llm = cat, llm
        self.docs = [norm(" ".join([p["name"], p["name_en"], p["brand"], p["category_ar"], " ".join(p["tags"]),
                                    " ".join(p["occasions"]), p["description"]])) for p in cat.items]
        self.titles = [norm(" ".join([p["name"], p["name_en"], p["brand"], " ".join(p["tags"])])) for p in cat.items]
        self.prices = np.array([p["price"] for p in cat.items])
        self.rating = np.array([p["rating"] for p in cat.items])
        self._cache: OrderedDict[str, tuple] = OrderedDict()

    def lexical(self, query: str) -> np.ndarray:
        toks = [t for t in re.findall(r"\w+", norm(query)) if t not in STOP and len(t) > 1 and not t.isdigit()]
        toks = [t[2:] if t.startswith("ال") and len(t) > 4 else t for t in toks]
        s = np.zeros(self.cat.n)
        for t in toks:
            s += np.array([2.0 if t in ti else 1.0 if t in d else 0.0 for ti, d in zip(self.titles, self.docs)])
        return s / max(len(toks), 1)

    async def understand(self, query: str, use_llm: bool = True) -> tuple[dict, str]:
        rules = rule_parse(query, self.cat)
        if not self.llm.enabled or not use_llm:
            return validate(rules, self.cat), "local"
        cats = "، ".join(f"{k} ({v})" for k, v in self.cat.categories())
        try:
            f = await asyncio.wait_for(self.llm.chat_json(SEARCH_PROMPT % (list(OCCASIONS), cats, query),
                                                          temperature=0), 12)
            f = validate(f, self.cat)
            for key in ("max_price", "min_price", "audience", "occasion"):   # rules catch what the model missed
                if f[key] is None and rules[key] is not None:
                    f[key] = rules[key]
            if not f["categories"]:
                f["categories"] = [c for c in rules["categories"]]
            return f, "ai"
        except Exception:  # noqa: BLE001
            return validate(rules, self.cat), "local"

    async def _embed(self, text: str):
        if not self.llm.enabled:
            return None
        if text in self._cache:
            self._cache.move_to_end(text)
            return self._cache[text]
        try:
            v = np.asarray((await asyncio.wait_for(self.llm.embed([text]), 10))[0], np.float32)
            v /= np.linalg.norm(v) + 1e-9
        except Exception:  # noqa: BLE001
            return None
        self._cache[text] = v
        if len(self._cache) > 500:
            self._cache.popitem(last=False)
        return v

    async def search(self, query: str, personal: np.ndarray | None = None, limit: int = 24,
                     use_llm: bool = True) -> dict:
        (f, engine), qvec = await asyncio.gather(self.understand(query, use_llm), self._embed(query))
        if f["keywords"] and f["keywords"] != query and qvec is not None:
            kv = await self._embed(f["keywords"])
            if kv is not None:
                qvec = (qvec + kv) / 2
        mask = np.ones(self.cat.n, bool)
        if f["categories"]:
            mask &= np.isin([p["category"] for p in self.cat.items], f["categories"])
        if f["max_price"]:
            mask &= self.prices <= f["max_price"]
        if f["min_price"]:
            mask &= self.prices >= f["min_price"]
        if f["audience"] in ("نساء", "رجال"):
            other = "رجال" if f["audience"] == "نساء" else "نساء"
            mask &= np.array([p["audience"] != other for p in self.cat.items])
        lex = self.lexical(f["keywords"] or query)
        if qvec is not None:
            sem = self.cat.emb @ qvec
            score = 4.0 * sem + 0.6 * lex
        else:
            score = lex.copy()
            if not f["categories"] and lex.max() == 0:   # nothing understood: do not show the whole store
                mask &= False
        if f["occasion"]:
            score += 1.0 * np.array([f["occasion"] in p["occasions"] for p in self.cat.items])
        if f["occasion"] == "هدية":       # a gift is not groceries or a 1-dinar item
            mask &= np.array([p["category"] != "groceries" and p["price"] >= 3 for p in self.cat.items])
        if f["audience"]:
            score += 0.6 * np.array([p["audience"] == f["audience"] for p in self.cat.items])
        score += 0.08 * (self.rating - 4)
        if personal is not None and personal.std() > 0:
            score += 0.15 * (personal - personal.mean()) / personal.std()
        score[~mask] = -np.inf
        order = [int(i) for i in np.argsort(-score) if np.isfinite(score[i])]
        if qvec is not None and not f["categories"] and order:   # drop the long semantic tail
            top = score[order[0]]
            order = [i for i in order if score[i] >= top - 1.2]
        if f["sort"] == "price_asc":
            order = sorted(order[:limit], key=lambda i: self.prices[i])
        elif f["sort"] == "price_desc":
            order = sorted(order[:limit], key=lambda i: -self.prices[i])
        elif f["sort"] == "rating":
            order = sorted(order[:limit], key=lambda i: -self.rating[i])
        return {"query": query, "engine": engine, "semantic": qvec is not None, "filters": f,
                "chips": chips(f, self.cat), "results": self.cat.ids(order[:limit]), "total": len(order)}

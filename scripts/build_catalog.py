"""Build the Arabic product catalog.

1. Fetch the DummyJSON test catalog (https://dummyjson.com, free data for prototypes).
2. Download each product thumbnail into static/img/products/.
3. Translate names, descriptions and tags to Arabic with Gemini and add
   audience/occasion attributes used by search and the shopping assistant.
4. Embed every product (Gemini embeddings) for semantic search and content similarity.

Output: data/catalog.json and data/item_embeddings.npy. Re-running skips finished steps.
Usage: python scripts/build_catalog.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dhawq.config import Settings  # noqa: E402
from dhawq.llm import LLM  # noqa: E402

CATEGORIES_AR = {
    "beauty": "تجميل", "fragrances": "عطور", "furniture": "أثاث", "groceries": "بقالة",
    "home-decoration": "ديكور المنزل", "kitchen-accessories": "أدوات المطبخ", "laptops": "لابتوبات",
    "mens-shirts": "قمصان رجالية", "mens-shoes": "أحذية رجالية", "mens-watches": "ساعات رجالية",
    "mobile-accessories": "إكسسوارات الموبايل", "skin-care": "العناية بالبشرة", "smartphones": "هواتف ذكية",
    "sports-accessories": "مستلزمات رياضية", "sunglasses": "نظارات شمسية", "tablets": "أجهزة لوحية",
    "tops": "بلايز نسائية", "womens-bags": "حقائب نسائية", "womens-dresses": "فساتين",
    "womens-jewellery": "مجوهرات", "womens-shoes": "أحذية نسائية", "womens-watches": "ساعات نسائية",
}
SKIP = {"vehicle", "motorcycle"}
USD_TO_JOD = 0.709

PROMPT = """ترجم منتجات متجر إلكتروني أردني إلى العربية. لكل منتج أعد كائناً فيه:
- id: نفس الرقم
- name: اسم عربي قصير وطبيعي كما يكتبه متجر عربي (أبقِ اسم الماركة بالإنجليزية إن وجد)
- description: وصف تسويقي عربي من جملتين، دقيق ولا يخترع مواصفات غير موجودة
- tags: 3 إلى 6 كلمات مفتاحية عربية يبحث بها الناس
- audience: واحدة من "رجال" أو "نساء" أو "الجميع" أو "أطفال"
- occasions: من 0 إلى 3 من هذه فقط: "هدية" "رياضة" "عمل" "سفر" "مدرسة" "المنزل" "مناسبات" "يومي"
أعد JSON فقط بالشكل {"items": [...]}.

المنتجات:
"""


def fetch_catalog() -> list[dict]:
    r = httpx.get("https://dummyjson.com/products", params={"limit": 0}, timeout=60)
    r.raise_for_status()
    return [p for p in r.json()["products"] if p["category"] not in SKIP]


def download_images(products: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=30) as c:
        for p in products:
            f = out / f"{p['id']}.webp"
            if f.exists() and f.stat().st_size > 0:
                continue
            r = c.get(p["thumbnail"])
            r.raise_for_status()
            f.write_bytes(r.content)
    print("images:", len(list(out.glob("*.webp"))))


def translate(llm: LLM, products: list[dict], cache: Path) -> dict[int, dict]:
    done: dict[int, dict] = {}
    if cache.exists():
        done = {int(k): v for k, v in json.loads(cache.read_text(encoding="utf-8")).items()}
    todo = [p for p in products if p["id"] not in done]
    for i in range(0, len(todo), 15):
        batch = todo[i:i + 15]
        payload = [{"id": p["id"], "title": p["title"], "brand": p.get("brand", ""), "category": p["category"],
                    "description": p["description"], "tags": p.get("tags", [])} for p in batch]
        for attempt in range(3):
            try:
                out = llm.chat_json_sync(PROMPT + json.dumps(payload, ensure_ascii=False), temperature=0.2)
                items = {int(x["id"]): x for x in out["items"]}
                missing = [p["id"] for p in batch if p["id"] not in items]
                if missing:
                    raise ValueError(f"missing ids {missing}")
                done.update(items)
                break
            except Exception as e:  # noqa: BLE001
                print("retry", i, e)
                time.sleep(3)
        cache.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"translated {len(done)}/{len(products)}")
        time.sleep(4)   # stay under the free-tier requests-per-minute limit
    return done


FOOD_TAGS = {"مكسرات", "طعام", "وجبة", "فواكه", "خضار"}


def clean_text(s: str) -> str:
    """Drop stray non-Arabic/Latin words the translator sometimes leaks (e.g. Cyrillic)."""
    s = re.sub(r"\S*[\u0400-\u04FF\u4e00-\u9fff]\S*", "", s)
    return re.sub(r"\s{2,}", " ", s).strip()


def audience_for(category: str, guess: str | None) -> str:
    if category.startswith("mens-"):
        return "رجال"
    if category.startswith("womens-") or category == "tops":
        return "نساء"
    return guess if guess in {"رجال", "نساء", "الجميع", "أطفال"} else "الجميع"


def price_jod(usd: float) -> float:
    return round(usd * USD_TO_JOD * 4) / 4 or 0.25   # quarter-dinar steps


def main() -> None:
    if "--images" in sys.argv:          # product photos only: no key needed, the catalog ships in data/
        download_images(fetch_catalog(), ROOT / "static" / "img" / "products")
        return
    s = Settings()
    llm = LLM(s)
    if not s.ai_enabled:
        sys.exit("GEMINI_API_KEY is required to build the catalog (translation and embeddings).")
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    products = fetch_catalog()
    print("products:", len(products))
    download_images(products, ROOT / "static" / "img" / "products")
    ar = translate(llm, products, data / "_translations.json")

    catalog = []
    for p in products:
        t = ar[p["id"]]
        audience = audience_for(p["category"], t.get("audience"))
        tags = [clean_text(x) for x in t.get("tags", [])]
        tags = [x for x in tags if x and (p["category"] == "groceries" or x not in FOOD_TAGS)]
        occ = [o for o in t.get("occasions", []) if o in {"هدية", "رياضة", "عمل", "سفر", "مدرسة", "المنزل", "مناسبات", "يومي"}]
        price = price_jod(p["price"])
        catalog.append({
            "id": p["id"], "name": clean_text(t["name"]), "name_en": p["title"], "brand": p.get("brand") or "",
            "category": p["category"], "category_ar": CATEGORIES_AR[p["category"]],
            "description": clean_text(t["description"]), "tags": tags[:6],
            "audience": audience, "occasions": occ, "price": price,
            "old_price": round(price / (1 - p["discountPercentage"] / 100) * 4) / 4 if p["discountPercentage"] >= 8 else None,
            "rating": round(p["rating"], 1), "stock": int(p["stock"]),
            "image": f"/static/img/products/{p['id']}.webp",
        })
    (data / "catalog.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=1), encoding="utf-8")
    print("catalog.json:", len(catalog))

    emb_file = data / "item_embeddings.npy"
    if not emb_file.exists():
        texts = [f"{c['name']} — {c['category_ar']} — {c['brand']}. {c['description']} {' '.join(c['tags'])} "
                 f"لِـ{c['audience']} {' '.join(c['occasions'])}" for c in catalog]
        vecs = []
        for i in range(0, len(texts), 20):
            vecs.extend(llm.embed_sync(texts[i:i + 20]))
            print(f"embedded {len(vecs)}/{len(texts)}")
            time.sleep(8)
        np.save(emb_file, np.asarray(vecs, dtype=np.float32))
        print("embeddings:", len(vecs))


if __name__ == "__main__":
    main()

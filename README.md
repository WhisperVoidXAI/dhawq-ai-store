# Dhawq (ذوق) — an Arabic AI store that learns each shopper's taste

Dhawq is a working e-commerce demo built around a real recommendation engine. It is an RTL Arabic storefront where every shopper sees a different home page. The shelves re-rank after every click, and each recommendation says *why* it is there. Search understands requests like «هدية لأمي تحت 30 دينار» ("a gift for my mother under 30 JOD"). A chat assistant suggests products from the catalog and cannot invent them. An admin dashboard compares the models on held-out data and shows a simulated A/B test.

![Home page personalised for a fashion shopper](docs/screenshots/01-home-for-you.jpg)

## Results (held-out test, top-10)

Every model trains on days 1–80 and is tested on what 405 customers actually bought on days 81–90. The blend weights were tuned on a separate validation window (train 1–70, measure 71–80), so the test data was never used for tuning.

| Model | NDCG@10 | Recall@10 | Hit rate | Catalog coverage |
|---|---|---|---|---|
| Most popular (baseline) | 0.135 | 0.226 | 33.6% | 8.7% |
| Content similarity (Gemini embeddings) | 0.137 | — | 31.4% | — |
| Implicit ALS (matrix factorisation) | 0.186 | 0.337 | 42.5% | — |
| Item-kNN collaborative filtering | 0.234 | 0.401 | 50.4% | — |
| **Hybrid (Dhawq)** | **0.258** | **0.408** | **51.8%** | **64.7%** |
| Hybrid + MMR diversity (what users see) | 0.252 | — | 51.6% | — |

On NDCG the hybrid beats the popularity baseline by **+91%**. It also covers 7× more of the catalog, so it does not just keep pushing best-sellers.

**Simulated A/B test (8,800 visits per arm):** compared with the popularity shelf, Dhawq lifts click-through by +25%, conversion by +69% and revenue per visit by +197%.
> ⚠️ This is a **simulation**. Shoppers are virtual customers who choose according to hidden preferences that the models never see. It shows the method, not a real store's numbers.

## What it does

| | |
|---|---|
| **Personal home page** | Every customer gets a different "picked for you" shelf, plus "because you viewed…", trending this week, and deals ranked by taste. |
| **Learns live** | A new visitor starts with the trending shelf. After two laptop views, "for you" is laptops and accessories. No retraining is needed: the session is folded into the trained models. |
| **Explanations** | Each card carries a reason ("because you bought …", "loved by shoppers with taste like yours"). A *Why?* popover shows how much each model contributed. |
| **Bought together** | Association rules (lift, support ≥ 3, baskets within 2 days) power the product-page bundle and cart add-ons. |
| **Arabic smart search** | Gemini turns the query into filters (category, price range, audience, occasion, sort) and an Arabic rule parser fills any gaps. Results are ranked by embedding similarity, Arabic lexical match and a light personal boost. Without an API key it falls back to the rule parser. |
| **Shopping assistant** | A chat in Jordanian-flavoured Arabic. Each turn retrieves candidates from the catalog, and the model may only return ids from that list, so invented products are dropped. |
| **Admin dashboard** | KPIs, the model comparison, the A/B result, tuned blend weights, revenue chart, revenue by category, top bought-together pairs, customer segments, live events, and a one-click retrain (about 0.7 s on 79k events). |

| | |
|---|---|
| ![Why this recommendation](docs/screenshots/02-why-this-recommendation.jpg) | ![Another customer, another store](docs/screenshots/03-home-other-customer.jpg) |
| ![Bought together](docs/screenshots/04-product-bought-together.jpg) | ![Arabic smart search](docs/screenshots/05-arabic-smart-search.jpg) |
| ![Shopping assistant](docs/screenshots/06-shopping-assistant.jpg) | ![Admin: models and A/B](docs/screenshots/07-admin-models-ab.jpg) |

## How it works

```
DummyJSON catalog (184 products) ──► Gemini: Arabic names, descriptions, tags, audience, occasions
                                  └► Gemini embeddings (256-d) ─────────────┐
Simulated shoppers: 2,000 users × 9 personas × 90 days                      │
(views → carts → purchases, complements, a late trend) ≈ 79k events         │
        │                                                                   ▼
        ▼                     ┌── Popular (time-decayed, half-life 14 days)
   SQLite (events, orders) ──►├── Item-kNN (cosine, shrinkage)
        ▲                     ├── Implicit ALS (confidence-weighted, fold-in for new users)
        │                     ├── Content (embeddings)
   live clicks / checkout     └── z-score blend (weights tuned on validation) → MMR diversity → reasons
```

- **Simulation with ground truth.** Each persona has category affinities, a budget, complementary purchases and a second interest. Purchases follow a utility model that the recommender never sees. That makes offline metrics and the A/B test meaningful instead of circular.
- **Honest evaluation.** Time-based splits only. Weights are chosen on validation and reported on test.
- **No heavy ML stack.** ALS is an exact NumPy/SciPy solve, kNN is a sparse matrix product, and the whole model trains in under a second.

## Run it

```bash
python -m venv .venv && .venv/Scripts/activate      # Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
python scripts/build_catalog.py --images            # product photos from the DummyJSON CDN (no key needed)
cp .env.example .env                                # optional: add GEMINI_API_KEY for AI search + assistant
uvicorn dhawq.main:create_app --factory --port 8060
```

Open http://localhost:8060. Switch customers from the menu at the top, or pick **زائر جديد** ("new visitor") to watch the shelves learn from you. The first run seeds `data/store.db` from the simulation, which takes a few seconds.

Docker: `docker build -t dhawq . && docker run -p 8000:8000 -v dhawq:/data dhawq`

Other commands:

```bash
pytest                                  # 19 tests: parser, recommender, API, assistant grounding (Gemini mocked)
python scripts/evaluate.py              # re-run tuning + test metrics + simulated A/B → data/metrics.json
python scripts/build_catalog.py         # rebuild the Arabic catalog and embeddings (needs GEMINI_API_KEY)
```

## API

| Endpoint | |
|---|---|
| `GET /api/home?user_id=` | personalised sections with reasons and model mix |
| `GET /api/products/{id}` | product, similar items, bought-together with lift |
| `POST /api/events` | `{user_id, product_id, type: view\|cart\|purchase}` |
| `GET /api/search?q=&user_id=` | understood filters, chips, ranked results |
| `POST /api/assistant` | `{user_id, messages}` → reply + grounded products |
| `GET /api/cart/addons?ids=` · `POST /api/checkout` | add-ons and orders |
| `GET /api/admin/overview` · `POST /api/admin/retrain` | dashboard data and retraining |

## Limits

- Customers, events and the A/B test are simulated. A real deployment would plug in the store's event stream; the models and the evaluation code stay the same.
- 184 products is a small catalog. For tens of thousands of items, swap the dense item-item matrix for approximate nearest neighbours.
- There is no payment: checkout records a purchase event and an order.

## Credits

Product data and photos come from [DummyJSON](https://dummyjson.com), free test data for prototypes. Arabic translation and embeddings use Google Gemini. MIT licensed.

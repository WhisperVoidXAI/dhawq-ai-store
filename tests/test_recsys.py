from datetime import datetime

import pytest

from dhawq.catalog import Catalog
from dhawq.config import ROOT
from dhawq.evaluate import _metrics
from dhawq.recsys import HybridRecommender, history_vector
from dhawq.simulate import build_world, simulate_events

END = datetime(2026, 12, 20, 22, 0)


@pytest.fixture(scope="module")
def setup():
    cat = Catalog.load(ROOT / "data")
    world = build_world(cat, n_users=300)
    events = simulate_events(world, end=END)
    rec = HybridRecommender(cat).fit(events, int(END.timestamp()))
    return cat, world, events, rec


def test_simulation_is_deterministic(setup):
    cat, world, events, _ = setup
    again = simulate_events(build_world(cat, n_users=300), end=END)
    assert events[:50] == again[:50] and len(events) == len(again)
    assert {e[2] for e in events} == {"view", "cart", "purchase"}


def test_recommendations_skip_bought_and_explain(setup):
    cat, _w, events, rec = setup
    uid = next(e[0] for e in events if e[2] == "purchase")
    mine = [e for e in events if e[0] == uid]
    x, xd, bought = history_vector(mine, cat, int(END.timestamp()))
    recs = rec.recommend(x, xd, bought, k=10)
    assert len(recs) == 10 and len({r["id"] for r in recs}) == 10
    assert not {cat.index[r["id"]] for r in recs} & bought
    assert all(r["reason"] and abs(sum(r["mix"].values()) - 1) < 0.05 for r in recs)


def test_diversity_caps_categories(setup):
    cat, _w, events, rec = setup
    uid = events[0][0]
    x, xd, bought = history_vector([e for e in events if e[0] == uid], cat, int(END.timestamp()))
    recs = rec.recommend(x, xd, bought, k=10)
    per_cat = {}
    for r in recs:
        c = cat.by_id[r["id"]]["category"]
        per_cat[c] = per_cat.get(c, 0) + 1
    assert max(per_cat.values()) <= 3


def test_cold_start_falls_back_to_trending(setup):
    cat, _w, _e, rec = setup
    x, xd, bought = history_vector([], cat, int(END.timestamp()))
    assert [r["id"] for r in rec.recommend(x, xd, bought, k=5)]


def test_similar_and_bought_together(setup):
    cat, _w, _e, rec = setup
    pid = cat.items[0]["id"]
    sim = rec.similar(pid, 6)
    assert pid not in sim and len(sim) == 6
    for t in rec.bought_together(pid):
        assert t["lift"] > 1 and t["id"] != pid


def test_ranking_metrics():
    recall, ndcg, hit = _metrics([5, 1, 9], {1})
    assert hit == 1 and recall == 1 and 0 < ndcg < 1
    assert _metrics([5, 6], {1}) == (0.0, 0.0, 0.0)

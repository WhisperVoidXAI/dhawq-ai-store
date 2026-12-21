def test_home_personalised_per_user(make_client):
    c = make_client()
    users = c.get("/api/demo-users").json()
    assert len(users) >= 5
    homes = [c.get("/api/home", params={"user_id": u["id"]}).json() for u in users[:3]]
    tops = [tuple(i["id"] for i in h["sections"][0]["items"][:5]) for h in homes]
    assert len(set(tops)) == 3                     # different people, different shelves
    assert all(i["reason"] for i in homes[0]["sections"][0]["items"])


def test_live_clicks_change_recommendations(make_client):
    c = make_client()
    v = c.post("/api/visitor").json()
    phones = [p["id"] for p in c.get("/api/catalog", params={"category": "smartphones"}).json()][:3]
    for pid in phones:
        assert c.post("/api/events", json={"user_id": v["id"], "product_id": pid, "type": "view"}).json()["ok"]
    home = c.get("/api/home", params={"user_id": v["id"]}).json()
    cats = [i["category"] for i in home["sections"][0]["items"][:6]]
    assert cats.count("smartphones") + cats.count("mobile-accessories") >= 2
    assert home["sections"][1]["key"] == "because"


def test_checkout_records_purchases(make_client):
    c = make_client()
    v = c.post("/api/visitor").json()
    r = c.post("/api/checkout", json={"user_id": v["id"], "items": [{"id": 1, "qty": 2}]}).json()
    assert r["order_id"] >= 1 and r["items"][0]["qty"] == 2
    prof = c.get(f"/api/users/{v['id']}").json()
    assert prof["stats"]["purchases"] == 2
    assert c.post("/api/checkout", json={"user_id": v["id"], "items": [{"id": 999999}]}).status_code == 404


def test_validation_errors(make_client):
    c = make_client()
    assert c.post("/api/events", json={"user_id": 1, "product_id": 1, "type": "hack"}).status_code == 422
    assert c.get("/api/home", params={"user_id": 987654}).status_code == 404
    assert c.get("/api/products/999999").status_code == 404
    assert c.get("/api/search", params={"q": "  "}).status_code == 400


def test_search_offline(make_client):
    c = make_client()
    r = c.get("/api/search", params={"q": "موبايل رخيص"}).json()
    assert r["engine"] == "local" and r["items"]
    assert all(i["category"] == "smartphones" for i in r["items"])
    prices = [i["price"] for i in r["items"]]
    assert prices == sorted(prices)


def test_assistant_drops_invented_products(make_client):
    reply = {"reply": "هذه أفضل خيارات للدراسة", "products": [99999, "abc"]}
    c = make_client(key="test-key", chat_reply=reply)
    laptops = {p["id"] for p in c.get("/api/catalog", params={"category": "laptops"}).json()}
    reply["products"].insert(0, next(iter(laptops)))
    c2 = make_client(key="test-key", chat_reply=reply)
    r = c2.post("/api/assistant", json={"user_id": c2.get("/api/demo-users").json()[0]["id"],
                                        "messages": [{"role": "user", "content": "بدي لابتوب للدراسة"}]}).json()
    assert r["engine"] == "ai" and r["reply"]
    assert [i["id"] for i in r["items"]] == [reply["products"][0]]   # 99999 and "abc" removed
    assert not any(str(path).endswith("/chat/completions") and "إلى فلاتر" in str(body)
                   for path, body in c2.calls)                      # one LLM call per turn


def test_assistant_offline_fallback(make_client):
    c = make_client()
    uid = c.get("/api/demo-users").json()[0]["id"]
    r = c.post("/api/assistant", json={"user_id": uid, "messages": [{"role": "user", "content": "عطر نسائي"}]}).json()
    assert r["engine"] == "local" and r["items"]


def test_admin_overview_and_retrain(make_client):
    c = make_client()
    o = c.get("/api/admin/overview").json()
    assert o["kpi"]["orders"] > 0 and o["evaluation"]["test"]["hybrid"]["ndcg"] > o["evaluation"]["test"]["popular"]["ndcg"]
    assert len(o["revenue_series"]["values"]) >= 85
    m = c.post("/api/admin/retrain").json()
    assert m["events"] > 1000 and m["customers"] > 0

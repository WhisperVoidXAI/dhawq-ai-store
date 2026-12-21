from dhawq.catalog import Catalog
from dhawq.config import ROOT
from dhawq.search import chips, norm, rule_parse, validate

cat = Catalog.load(ROOT / "data")


def test_normalisation():
    assert norm("هديّة لأمّي") == norm("هديه لامي")
    assert norm("٣٠") == "30"


def test_gift_for_mother_under_30():
    f = rule_parse("هدية لأمي تحت 30 دينار", cat)
    assert f["max_price"] == 30 and f["audience"] == "نساء" and f["occasion"] == "هدية"
    assert f["categories"] == []          # "gift" alone is not a category


def test_category_sort_and_range():
    assert rule_parse("موبايل رخيص", cat)["categories"] == ["smartphones"]
    assert rule_parse("موبايل رخيص", cat)["sort"] == "price_asc"
    f = rule_parse("شي للمطبخ بين 15 و 5", cat)
    assert f["categories"] == ["kitchen-accessories"] and (f["min_price"], f["max_price"]) == (5, 15)
    assert rule_parse("ميزانيتي 40 دينار", cat)["max_price"] == 40


def test_gendered_category_follows_audience():
    assert rule_parse("حذاء لأختي", cat)["categories"] == ["womens-shoes"]
    assert rule_parse("ساعة لزوجي", cat)["categories"] == ["mens-watches"]


def test_validate_drops_unknown_values():
    f = validate({"categories": ["smartphones", "rockets"], "max_price": "abc", "audience": "aliens",
                  "sort": "random"}, cat)
    assert f["categories"] == ["smartphones"] and f["max_price"] is None
    assert f["audience"] is None and f["sort"] == "relevance"
    assert "الفئة: هواتف ذكية" in chips(f, cat)

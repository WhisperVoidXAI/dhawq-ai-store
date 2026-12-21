"""Re-run the offline evaluation (weight tuning, test metrics, simulated A/B) into data/metrics.json.

Usage: python scripts/evaluate.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dhawq.catalog import Catalog  # noqa: E402
from dhawq.config import Settings  # noqa: E402
from dhawq.evaluate import run_all  # noqa: E402
from dhawq.main import SIM_END  # noqa: E402
from dhawq.simulate import build_world, simulate_events  # noqa: E402

if __name__ == "__main__":
    s = Settings()
    cat = Catalog.load(s.data_dir)
    world = build_world(cat)
    m = run_all(cat, world, simulate_events(world, end=SIM_END), int(SIM_END.timestamp()))
    (s.data_dir / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(m["test"], indent=1))

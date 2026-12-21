import json
import shutil
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from dhawq.config import ROOT, Settings
from dhawq.llm import LLM
from dhawq.main import create_app


def _copy_data(tmp: Path) -> Path:
    d = tmp / "data"
    d.mkdir()
    for f in ("catalog.json", "item_embeddings.npy", "metrics.json"):
        shutil.copy(ROOT / "data" / f, d / f)
    return d


def fake_transport(chat_reply: dict, dim: int = 256):
    """Stands in for Gemini: fixed chat JSON, deterministic embeddings."""
    calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        calls.append((req.url.path, body))
        if req.url.path.endswith("/embeddings"):
            rng = np.random.default_rng(len(body["input"][0]))
            return httpx.Response(200, json={"data": [{"embedding": rng.normal(size=dim).tolist()}
                                                      for _ in body["input"]]})
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(chat_reply, ensure_ascii=False)}}]})
    return httpx.MockTransport(handler), calls


@pytest.fixture
def make_client(tmp_path):
    clients = []

    def _make(key: str = "", chat_reply: dict | None = None):
        base = tmp_path / f"c{len(clients)}"
        base.mkdir()
        d = _copy_data(base)
        s = Settings(gemini_api_key=key, data_dir=d, db_path=d / "store.db")
        llm, calls = None, []
        if key:
            transport, calls = fake_transport(chat_reply or {})
            llm = LLM(s, transport=transport)
        c = TestClient(create_app(s, llm=llm, n_users=300))
        c.__enter__()
        clients.append(c)
        c.calls = calls
        return c
    yield _make
    for c in clients:
        c.__exit__(None, None, None)

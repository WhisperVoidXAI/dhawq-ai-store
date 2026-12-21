"""Shopping assistant: a chat that answers in Arabic and recommends real products.

Grounding: every turn retrieves candidates from the store (semantic search on the
message + the customer's personal recommendations), and the model may only pick
product ids from that list. Unknown ids are dropped, so it cannot invent products
or prices. Without a key (or if the model fails) a template reply uses the search
results directly.
"""
from __future__ import annotations

import asyncio
import json

from .catalog import Catalog
from .llm import LLM
from .search import SearchEngine

SYSTEM = """أنت "مساعد ذوق"، مساعد تسوق ودود لمتجر ذوق الإلكتروني في الأردن. تتكلم بالعربية بلهجة بيضاء قريبة من الأردنية.
- اقترح فقط منتجات من قائمة "المنتجات المتاحة" باستخدام أرقامها (id). لا تخترع منتجات أو أسعاراً أو خصومات.
- الأسعار بالدينار الأردني (د.أ).
- اختر من 1 إلى 4 منتجات مناسبة فعلاً، واشرح باختصار لماذا كل واحد يناسب الطلب.
- إذا كان الطلب غير واضح فاسأل سؤالاً واحداً قصيراً (مثلاً عن الميزانية أو لمن الهدية) واقترح ما يناسب مبدئياً.
- إذا لم يوجد شيء مناسب فقل ذلك بصراحة.
- ردك قصير: من جملتين إلى 5 جمل.
- "ذوق" اسم المتجر وليس اسم العميل. نادِ العميل باسمه الأول إن عُرف، أو بدون اسم.
أعد JSON فقط: {"reply": "نص الرد", "products": [أرقام id]}"""


def _brief(p: dict) -> dict:
    return {"id": p["id"], "name": p["name"], "category": p["category_ar"], "price": p["price"],
            "for": p["audience"], "rating": p["rating"], "about": p["description"][:140]}


class Assistant:
    def __init__(self, cat: Catalog, llm: LLM, search: SearchEngine):
        self.cat, self.llm, self.search = cat, llm, search

    async def reply(self, messages: list[dict], personal_ids: list[int], profile: str) -> dict:
        msgs = [m for m in messages if m.get("role") in ("user", "assistant") and str(m.get("content", "")).strip()][-8:]
        last = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), "")
        context = " ".join(m["content"] for m in msgs if m["role"] == "user")[-400:]
        # rules + embeddings only: the chat model itself does the understanding, one LLM call per turn
        found = await self.search.search(context or last, limit=14, use_llm=False)
        cand = list(dict.fromkeys(found["results"][:14] + personal_ids[:6]))
        if not self.llm.enabled:
            return self._fallback(found)
        listing = json.dumps([_brief(self.cat.by_id[i]) for i in cand], ensure_ascii=False)
        prompt = [{"role": m["role"], "content": str(m["content"])[:600]} for m in msgs]
        prompt[-1] = {"role": "user", "content": f"{prompt[-1]['content']}\n\n[عن العميل: {profile}]\n"
                                                 f"[المنتجات المتاحة: {listing}]"}
        try:
            out = await asyncio.wait_for(self.llm.chat_json(prompt, temperature=0.4, system=SYSTEM), 25)
            ids = [int(i) for i in out.get("products", []) if str(i).isdigit() and int(i) in cand][:4]
            text = str(out.get("reply", "")).strip()
            if not text:
                raise ValueError("empty reply")
            return {"reply": text, "products": ids, "engine": "ai", "chips": found["chips"]}
        except Exception:  # noqa: BLE001
            return self._fallback(found)

    def _fallback(self, found: dict) -> dict:
        ids = found["results"][:4]
        if not ids:
            return {"reply": "ما لقيت شي مناسب لطلبك. جرّب تكتب نوع المنتج أو الميزانية، مثلاً: «عطر نسائي تحت 40 دينار».",
                    "products": [], "engine": "local", "chips": found["chips"]}
        extra = f" ({'، '.join(found['chips'])})" if found["chips"] else ""
        return {"reply": f"هذه أنسب المنتجات لطلبك{extra}:", "products": ids, "engine": "local", "chips": found["chips"]}

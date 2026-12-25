"""Seeded synthetic content and histories for Lab A. Provided; not an exercise.

SYNTHETIC. Word lists are tiny, so error rates here say nothing about real text in these
languages. The strata differ in script, digits, punctuation and images.
"""
from __future__ import annotations

import json
import pathlib
import random

import toytok

_EN = ("the service returns an error when a request exceeds configured timeout and the client "
       "should retry only after checking idempotency of this operation because duplicate payments "
       "are expensive for customers").split()
_VI = ("dịch vụ trả về lỗi khi yêu cầu vượt quá thời gian chờ và khách hàng nên thử lại sau khi "
       "kiểm tra tính nhất quán của giao dịch này").split()
_ZH = "当请求超过配置的超时时间时服务会返回错误客户端应该在检查操作幂等性之后再重试因为重复付款代价很高"
_NAMES = "timeout_ms retry_count is_valid user_id payload max_items cursor batch_size".split()
STRATA = ("english", "vietnamese", "chinese", "code", "numeric_log", "json_tool", "image")


def text(stratum: str, size: int, rng: random.Random) -> str:
    """Roughly `size` items of the given stratum."""
    if stratum == "english":
        return " ".join(rng.choice(_EN) for _ in range(size)) + "."
    if stratum == "vietnamese":
        return " ".join(rng.choice(_VI) for _ in range(size)) + "."
    if stratum == "chinese":
        return "".join(rng.choice(_ZH) for _ in range(size)) + "。"
    if stratum == "code":
        return "\n".join(f"    if {rng.choice(_NAMES)} > {rng.randint(0, 999)}:\n        "
                         f"{rng.choice(_NAMES)} = compute({rng.choice(_NAMES)}, {rng.randint(0, 9)})"
                         for _ in range(max(1, size // 8)))
    if stratum == "numeric_log":
        return "\n".join(f"{rng.randint(10**9, 10**10)} {rng.random() * 1000:.4f} {rng.randint(0, 65535)}"
                         for _ in range(max(1, size // 4)))
    if stratum == "json_tool":
        rows = [{n: rng.choice([rng.randint(0, 99999), True, None, "ok"]) for n in rng.sample(_NAMES, 4)}
                for _ in range(max(1, size // 8))]
        return toytok.compact_json(rows)
    raise ValueError(stratum)


def message(stratum: str, size: int, rng: random.Random) -> dict:
    if stratum == "image":
        side = [rng.choice([256, 512, 768, 1024]) for _ in range(2)]
        return {"role": "user", "content": "What is wrong in this screenshot?", "images": [side]}
    return {"role": "user", "content": text(stratum, size, rng)}


def messages(n_per_stratum: int, seed: int, sizes=(20, 80, 320)) -> list[tuple[str, dict]]:
    rng = random.Random(seed)
    return [(s, message(s, rng.choice(sizes), rng)) for s in STRATA for _ in range(n_per_stratum)]


def history(rng: random.Random, turns: int = 8) -> list[dict]:
    """Valid tool-calling history. Some assistant messages make two calls at once."""
    out: list[dict] = []
    for t in range(turns):
        out.append({"role": "user", "content": text("english", rng.randint(5, 40), rng)})
        if rng.random() < 0.6:
            ids = [f"call_{t}_{i}" for i in range(rng.choice([1, 1, 2]))]
            out.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": i, "name": "search", "args": {"q": text("english", 4, rng)}} for i in ids]})
            out += [{"role": "tool", "tool_call_id": i, "content": text("json_tool", rng.randint(8, 160), rng)} for i in ids]
        out.append({"role": "assistant", "content": text("english", rng.randint(5, 60), rng)})
    return out


def trim_by_message(messages: list[dict], budget: int, size) -> list[dict]:
    """Baseline: drop the oldest message until the rest fits. Ignores call/result pairs."""
    kept = list(messages)
    while kept and sum(size(m) for m in kept) > budget:
        kept.pop(0)
    return kept


def load_ledger(name: str):
    """(category keyword dicts, combined limit, reserve) from ledgers.json."""
    doc = json.loads((pathlib.Path(__file__).parent / "ledgers.json").read_text(encoding="utf-8"))[name]
    cats = []
    for c in doc["categories"]:
        c = dict(c)
        if "chunks" in c:
            n, size = c.pop("chunks")
            c["units"] = [[f"{c['name'][:3]}{i + 1}", size] for i in range(n)]
        cats.append(c)
    return cats, doc["combined"], doc["reserve"]

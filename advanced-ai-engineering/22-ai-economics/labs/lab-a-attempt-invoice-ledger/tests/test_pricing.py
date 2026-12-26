import json
import pathlib
from decimal import Decimal as D

from pricing import gateway_estimate, price_usage
from records import Attempt, PriceEntry, Rates, Usage

FIX = json.loads((pathlib.Path(__file__).parents[1] / "fixtures" / "trace_cases.json").read_text())


def rates(d):
    return Rates(**{k: D(v) for k, v in d.items()})


def price_map():
    out = {}
    for model, e in FIX["price_map"].items():
        base = {k: v for k, v in e.items() if k not in ("threshold_tokens", "above")}
        out[model] = PriceEntry(rates(base), e["threshold_tokens"], rates(e["above"]))
    return out


def case(name):
    c = next(c for c in FIX["cases"] if c["name"] == name)
    return Attempt(name, "t", c["model"], Usage(**c["usage"]), c["status"], 1.0,
                   partial_usage_recorded=c.get("partial_usage_recorded", False),
                   gateway_cache_hit=c.get("gateway_cache_hit", False))


def test_lesson_22_3_snapshot_example():
    entry = PriceEntry(Rates(input=D(1), output=D(5), cache_write_5m=D("1.25"), cache_read=D("0.10")))
    u = Usage(uncached_input=1_200_000, cache_write_5m=300_000, cache_read=2_500_000, output=400_000)
    got = price_usage(u, entry)
    assert got == D("3.825"), "HINT: four disjoint classes, four rates, exact decimals"


def test_five_trace_fixtures():
    pm = price_map()
    # 1000*1 + 2000*1.25 + 3000*2 + 40000*0.1 + 500*5 = 16000 micro-dollars
    assert gateway_estimate(case("cache_split"), pm) == (D("0.016"), "priced"), "HINT: each class once"
    # 211000 prompt tokens: all rates come from the upper tier; its 1h write rate is absent
    assert gateway_estimate(case("tier_threshold"), pm) == (D("0.3215"), "priced"), \
        "HINT: what rate does a class use when the active tier lists none?"
    for name, reason in [("missing_model", "unpriced_model"), ("gateway_hit", "gateway_cache_hit"),
                         ("interrupted_stream", "failed_no_usage")]:
        assert gateway_estimate(case(name), pm) == (0, reason), f"HINT: zero path for {name}"


def test_threshold_is_strict_and_modifiers_stack():
    entry = PriceEntry(Rates(D(1), D(0)), 100, Rates(D(2), D(0)), uplift=D("1.1"),
                       discount=D("0.2"), margin=D("0.5"))
    assert price_usage(Usage(uncached_input=100), entry) == D("0.000132"), "HINT: 'above' is strict"
    assert price_usage(Usage(uncached_input=101), entry) == D("0.00026664"), "HINT: re-rate the whole prompt"


def test_recorded_partial_stream_is_priced():
    pm = price_map()
    a = case("interrupted_stream")
    a = Attempt(**{**a.__dict__, "partial_usage_recorded": True})
    assert gateway_estimate(a, pm) == (D("0.0056"), "priced"), "HINT: stashed partial usage is billable"

import pytest

import fake_server
import ledger


def span(name, a, b, deps=()):
    return {"name": name, "start": a, "end": b, "deps": list(deps)}


TWO_IMAGES = [span("p1", 0, 42), span("p2", 42, 84, ["p1"]),
              span("e1", 42, 137, ["p1"]), span("e2", 137, 232, ["p2", "e1"])]


def test_worked_two_image_example():
    assert ledger.sum_of_spans(TWO_IMAGES) == 274, "HINT: total work."
    assert ledger.busy_union(TWO_IMAGES) == 232, "HINT: shared time counts once."
    assert ledger.critical_path(TWO_IMAGES) == ["p1", "e1", "e2"], \
        "HINT: which stage was the request waiting on at each instant?"


def test_union_with_gap_and_nesting():
    spans = [span("a", 0, 100), span("b", 10, 20), span("c", 150, 160, ["a"])]
    assert ledger.busy_union(spans) == 110, "HINT: nested spans add nothing; gaps are not busy."
    assert ledger.unledgered_ms(spans, 0, 170) == 60, "HINT: wall time minus busy time."
    with pytest.raises(ValueError):
        ledger.unledgered_ms(spans, 5, 170)


def test_serial_request_sums(inputs):
    spans = ledger.predict_timeline(inputs["stage_costs_ms"], 1, 1)
    assert max(s["end"] for s in spans) == 335, "HINT: Lesson 21.1, step 1: stages serialize."


@pytest.mark.parametrize("workers", [1, 2, 6])
def test_six_photos_encoder_is_the_bottleneck(workers):
    costs = {"decode": 0, "processor": 35, "queue": 0, "encoder": 70, "projector": 0, "prefill": 0, "emit": 0}
    spans = ledger.predict_timeline(costs, 6, workers)
    assert max(s["end"] for s in spans) == 455, "HINT: after the first prep, does the encoder ever idle?"
    assert ledger.sum_of_spans(spans) == 630, "HINT: summing spans overstates the path."


def test_slow_cpu_makes_workers_matter():
    costs = {"decode": 0, "processor": 100, "queue": 0, "encoder": 10, "projector": 0, "prefill": 0, "emit": 0}
    one = max(s["end"] for s in ledger.predict_timeline(costs, 4, 1))
    four = max(s["end"] for s in ledger.predict_timeline(costs, 4, 4))
    assert (one, four) == (410, 140), "HINT: a span waits for both its data and its worker."


def test_text_only_request(inputs):
    spans = ledger.predict_timeline(inputs["stage_costs_ms"], 0, 1)
    assert [s["name"] for s in spans] == ["queue", "prefill", "emit"], "HINT: no media, no media stages."


def test_critical_path_on_measured_run(inputs):
    run = fake_server.measure(inputs["stage_costs_ms"], 3, 1, seed=3)
    path = ledger.critical_path(run["spans"])
    assert path[0] == "prep0" and path[-1] == "emit", "HINT: walk from the last span back to the first."
    assert "prep2" not in path, "HINT: hidden preprocessing is not on the path."
    assert ledger.unledgered_ms(run["spans"], run["t_arrive"], run["t_emit"]) > 0, \
        "HINT: does every millisecond belong to a declared stage?"

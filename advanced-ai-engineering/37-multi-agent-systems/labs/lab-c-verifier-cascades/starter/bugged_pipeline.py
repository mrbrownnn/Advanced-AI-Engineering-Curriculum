"""The batch runner a team already uses. It runs and its numbers look reasonable.

It uses your `produce` and `verify`. Returns the traces and a usage counter.
"""
from __future__ import annotations

from config import Config, Stage, Trace, uniform
from pipeline import produce, verify


def run_batch(cfg: Config, task_ids) -> tuple[list[Trace], dict[str, int]]:
    traces, verdicts = [], {}
    usage = {"producer_calls": 0, "verifier_calls": 0}
    for task_id in task_ids:
        p_wrong, stages = cfg.error_prob(task_id), []
        for j in range(cfg.k):
            key = (cfg.seed, task_id, j)
            first = produce(uniform(*key, "error"), uniform(*key, "type"), p_wrong, cfg.field_share)
            usage["producer_calls"] += 1
            accepted, retried = None, None
            if cfg.verifier != "none":
                seen = (task_id, first.wrong, first.error_type)
                if seen not in verdicts:
                    verdicts[seen] = verify(cfg, first, uniform(*key, "blind"), uniform(*key, "catch"))
                    usage["verifier_calls"] += 1
                accepted = verdicts[seen]
                if not accepted:
                    retried = produce(uniform(*key, "retry"), uniform(*key, "retry-type"),
                                      1 - cfg.retry_success, cfg.field_share)
                    usage["producer_calls"] += 1
            stages.append(Stage(j, first, accepted, retried))
        traces.append(Trace(task_id, cfg.verifier, tuple(stages)))
    return traces, usage

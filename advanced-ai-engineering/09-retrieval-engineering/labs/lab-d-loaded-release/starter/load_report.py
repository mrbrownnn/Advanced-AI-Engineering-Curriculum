"""What clients experienced under open-loop load (Lesson 9.6). Fill the TODOs."""
from __future__ import annotations


def quantile(values, q: float) -> float:
    """Smallest value v in `values` with at least a share q of all values <= v.

    values may contain math.inf. No interpolation. ValueError if empty.
    """
    raise NotImplementedError("HINT: sort, then find the rank ceil(q * n)")


def load_report(records: list[dict], quality: list, slo_ms: float) -> dict:
    """Aggregate one load run.

    records: from queuesim.simulate. quality: for each record the nDCG of the answer it would
    carry, or None when the query has no relevant document.
    Keys:
      offered, ok, timeout, cancelled    counts; offered = ok + timeout + cancelled
      p50_ms, p99_ms                     over ALL offered requests; a request without an
                                         answer has latency infinity
      within_slo                         share of offered requests answered within slo_ms
      goodput_per_s                      requests within the SLO / seconds from first to last
                                         arrival (None if that span is 0)
      delivered_ndcg                     mean over offered requests with a defined quality;
                                         no answer means 0. None if no quality is defined.
    ValueError for no records or a length mismatch.
    """
    raise NotImplementedError("HINT: decide the denominator of every line before you write it")

# LAB D — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug in this lab (see LAB C).

## Reference results (40 seeds, probes every 50 requests, 2% transient noise, 600 requests after onset)

Delay is the median number of requests from onset. Harm is the mean number of harmed users
before detection (600 requests if never detected), from an oracle production does not have.

| Change | Probe boundary | Probe delay | Monitor detected | Monitor delay | Harm probe / monitor | Canary |
|---|---|---|---|---|---|---|
| serializer | effective | 21.5 | 5/40 (= false-alarm rate) | 319 | 3.5 / 82.3 | hold |
| adapter | normalized | 21.5 | 5/40 (false alarms) | 319 | 0.9 / 22.5 | rollback |
| dialect | effective | 21.5 | 40/40 | 22 | 3.5 / 2.7 | rollback |
| endpoint | effective | 21.5 | 5/40 (false alarms) | 319 | 0 / 0 | hold |
| model | **missed** | never | 5/40 (false alarms) | 319 | 46.3 / 43.1 | promote (wrong) |
| event_shape | raw | 21.5 | 40/40 | 3 | 22.0 / 2.9 | rollback |
| degraded | effective | 21.5 | 40/40 | 3 | 22.0 / 2.9 | rollback |
| noop_key_order, noop_ids | none | — | 5/40 (false alarms) | 319 | 0 / 0 | promote |

Amplification under `dialect` drift, 1,000 roots: A = 1.38, A_tok = 1.70, 189 roots with
nothing accepted. Probe overhead: 4 calls per 50 requests (8%).

**Hypothesis: held for some changes, false for others.**
- Held for `serializer` and `adapter`: the monitor cannot see them at all.
- False for `event_shape` and `degraded`: total failure reaches the monitor in 3 requests,
  long before the next probe run. The probe delay is set by the probe period.
- `model` escapes both: no probe exercises large amounts, and the answers pass validation.

## Expected answers

- `serializer` shows at `effective`, but the harm comes from the model's reading of the
  joined lines. The boundary locates the change, not the mechanism of harm.
- `hold` for `serializer` is a weak decision: probes agree, yet 15% of traffic (memo lines
  reach the model joined) is at risk. The shipped memo probe shows the diff but its outcome
  is judged only by `terminal`. Comparing normalized values against an expected answer
  would catch it.
- `endpoint` drops usage. Recording it as 0 would hide this in cost reports.

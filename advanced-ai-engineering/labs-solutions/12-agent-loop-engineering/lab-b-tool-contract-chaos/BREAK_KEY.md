# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted-bug file. The faults
come from the server, and the last group breaks the contract itself.

## Reference results (2040 cells, one run each; counts are not rates)

| Cells | Gateway | n | Disallowed dispatch | False success | Duplicates | Verified | Escalated |
|---|---|---:|---:|---:|---:|---:|---:|
| contract assumptions hold | contract | 960 | 0 | 0 | 0 | 256 | 80 |
| contract assumptions hold | trusting | 960 | 576 | 696 | 90 | 264 | 0 |
| commit after settle time | contract | 60 | 0 | **8** | **8** | 9 | 5 |
| commit after settle time | trusting | 60 | 36 | 48 | 30 | 12 | 0 |
| allowed writes, read-back primary | contract | 80 | 0 | 0 | 0 | 65 | 5 |
| allowed writes, read-back down | contract | 80 | 0 | 0 | 0 | **0** | 70 |
| allowed writes, read-back down | trusting | 80 | 0 | 22 | 12 | 58 | 0 |

Every envelope has complete evidence. A healthy write takes 0.4 s instead of 0.2 s,
because of the read-back. A replica gives the same decisions as the primary, only later.

## Did the hypothesis hold?

Yes while the declared contract is true. The zeros follow from the rules you wrote, so
they confirm the implementation, not a fact about the world. It fails when the commit
lands 300 s after the client gave up:

| Tool (primary read-back) | Status | Effects | Why |
|---|---|---:|---|
| `add_replicas` | success | 2 | read-back says absent after 2 s, resend works, first request lands later |
| `send_notification` | success | 2 | the same after 60 s; the message goes out twice |
| `set_config` | failed | 1 | the receiver deduplicates, so no second effect, but the record says absent and the change arrives later |

So "absent" is only as good as `settle_s`. A second read cannot fix that. Real fixes:
deduplication at the receiver, a deadline that the server enforces on the request, or no
resend at all for irreversible tools.

The other cost is availability. Without a read-back the strict gateway verifies nothing
and escalates 70 of 80 allowed writes. The trusting one completes 58 correctly and lies
about 22. Which is better depends on the price of a false success.

## Expected answers

- 500 gives UNKNOWN: the manual says it can come before or after the effect. 503, 429, 422
  and 403 come before, so ABSENT.
- A corrupt or truncated 200 for a write gives UNKNOWN. The body is broken; the effect may
  be fine.
- A positive read-back is valid at any age, because recorded effects do not disappear. A
  negative one needs `as_of_s >= t_end_s + settle_s`.
- `silent_noop` shows why a receipt is only REPORTED.

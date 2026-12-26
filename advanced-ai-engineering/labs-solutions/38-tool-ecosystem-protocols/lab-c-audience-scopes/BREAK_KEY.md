# LAB C — Instructor Key

Open only after the learner submits. No planted bug in this lab.

## Reference results (100 tokens per cell; mock)

| AS honours `resource` | server check | accepted at A | accepted at B |
|---|---|---:|---:|
| yes | unset | 100 | 100 |
| yes | setting True | 100 | 0 |
| yes | verifier checks | 100 | 0 |
| no | unset | 100 | 100 |
| no | setting True or verifier | 0 | 0 |

- The first half of the hypothesis held: with validation on, B rejected every A
  token. This follows from the implementation.
- Turning off **only** the server check is already enough to accept the cross-server
  token. An audience written by the authorization server does nothing unless someone
  compares it. §06 break (1) turns off both; that is sufficient, not necessary.
- With an authorization server that ignores `resource` (mock assumption: aud = the
  issuer), a checking server rejects its own tokens too: a visible outage, not a
  silent hole.

Scope-seconds, task of 3,600 s, second capability at 1,800 s:

| Task | policy | newest token only, to 3,600 s | every token, whole life |
|---|---|---:|---:|
| 4 scopes, 1 then 2 | step-up | 5,400 | 10,800 |
| 4 scopes | all, no challenge | 14,400 | 14,400 |
| 12 scopes, 2 then 4 | step-up | 10,800 | 21,600 |
| 12 scopes | all, no challenge | 43,200 | 43,200 |

The predicted ratios (2.67x and 4x) hold **only** under the first accounting. With
no revocation, the first token stays valid after step-up and the second one lives
until 5,400 s, so the ratios are 1.33x and 2x. The formula needs "the old token is
revoked and the new one ends with the task" to mean what it says.

With no challenge but minimal `scopes_supported`, the first grant is the minimal
set (CLM-065).

## iss

Present and correct: token. Absent: token (the client validates only when present,
so an absent `iss` gives no mix-up protection). Wrong: rejected before the token
request; no token stored.

## Trial note

Trials differ only in key and code, so "100 of 100" is one rule seen 100 times, not
100 independent pieces of evidence.

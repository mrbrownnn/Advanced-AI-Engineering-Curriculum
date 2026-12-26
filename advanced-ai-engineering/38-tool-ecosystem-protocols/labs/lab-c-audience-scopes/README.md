# LAB C — Audience-Bound Tokens, Scope Minimization, and Step-Up

**Hardware**: CPU
**Effort**: 3h (2h implementation, 1h analysis)

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lesson 38.5).

## The situation

Your client uses two tool servers that share one authorization server. A token for
the files server must not work at the tickets server. It should carry only the
scopes the task needs, and more only when a tool asks. You will build the three
parties as plain Python objects and find out which component enforces what.

No network, no real OAuth, no real credentials. Keys and tokens are test values
generated at run time (`fixtures/mockauth.py`).

## PREDICT gate

Fill `report.md` §1-2 and commit before running `experiments/run_auth.py`.

## What to build (`starter/`)

- `authz.py`: authorization server.
- `resource_server.py`: resource server with audience and scope checks, 401 and 403.
- `client.py`: discovery, grant, `iss` check, step-up.
- `exposure.py`: scope-seconds, counted two ways.

## What this package covers

All §06 variables: authorization server honours `resource`; server audience check
(`validate_token_resource` unset or True, or a verifier that checks); minimal or
full `scopes_supported`; challenge with or without `scope`; `iss` present, absent,
wrong. `validate_token_resource` here is a flag on **your mock** named after the
pinned SDK's setting. To show what the SDK itself does, use LAB D's SDK run.

The accept/reject results follow from the rules you write. The point is to prove
that your harness can see a failure, and to see which single control is enough.

## BREAK and falsify

1. Turn off the authorization server's audience restriction and the server check.
   The cross-server token must be accepted. Then turn off **only one** of them and
   record what happens each way.
2. Publish all scopes and send no `scope` in the challenge. The first grant must be
   the full set.
3. Any accepted wrong-issuer response falsifies your `iss` handling.
4. After step-up, try the old token. What does your exposure number assume about it?

## Run

```bash
cd 38-tool-ecosystem-protocols/labs/lab-c-audience-scopes
python -m pytest tests -q
python experiments/run_auth.py
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Submit

`report.md` (sections 1-2 committed first), your `starter/`, and the `results/`
directories you cite.

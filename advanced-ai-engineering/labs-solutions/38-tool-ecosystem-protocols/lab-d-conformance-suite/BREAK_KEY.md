# LAB D — Instructor Key

Open only after the learner submits. No planted bug; each mock switch is a defect
the suite must find.

## Reference results on the MOCK

| Requirement | conforming | sdk_default | sdk_hardened |
|---|---|---|---|
| unknown_tool | pass | FAIL (isError result) | FAIL |
| invalid_args | pass | pass | pass |
| duplicate_name | pass | pass (first runs) | pass |
| unknown_version | pass | pass | pass |
| wrong_audience | pass | FAIL (accepted) | pass |
| insufficient_scope | pass | pass | pass |
| schema_lookup | pass | FAIL (served) | FAIL |

Coverage 7/7. These rows follow from how the fixture was written from Lesson 38.6.
**CLM-071 is untested.** Only the learner's SDK run can test it.

## Checking the SDK run

- Commit `77001c96…` recorded; default and hardened settings listed.
- The verifier does not check audience (otherwise the default passes for the wrong
  reason).
- Each row has captured wire bytes. A requirement that could not be tested is listed
  and lowers coverage.
- Behaviour that differs from the static reading is reported with file and symbol.
  Anything beyond what the module README pins: verify at the pinned commit.

## Trace answers supported by the README

(a, b) `ToolManager.call_tool` raises `ToolError` for an unknown tool; a Pydantic
`ValidationError` becomes `ToolError`; logs record field names only. (c)
`_handle_call_tool` re-raises only `MCPError`; other exceptions become
`CallToolResult(is_error=True)`. (d) `validate_token_resource` must be truthy, with
`resource_server_url`; unset warns and behaves as False. (e) the call is served
unvalidated. (f) a warning is logged and the existing tool is returned. All static.

## Interpretation

An unknown tool arriving as isError is a correctness divergence: the client should
reject names that are not in its pinned list before dispatch. Changing a setting
voids earlier results; re-run the suite.

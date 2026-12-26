# Pinned SDK run (your work; not executed by the author)

Repository `modelcontextprotocol/python-sdk`, commit
`77001c96f9507be0f4d009b83210a384a5e08bda`.

Nothing in this folder has been run. No SDK call here has been checked. Write the
adapter from the source at the pinned commit, not from memory or from another
version.

1. In a **separate** virtual environment, check out the pinned commit and install
   it from that checkout. Record the commit and the installed packages.
2. Fill `adapter_template.py` so it offers the target interface in
   `../fixtures/target.py`. Start from the symbols the module README names:
   `MCPServer.add_tool`, `ToolManager.call_tool`, `_handle_call_tool`,
   `BearerAuthBackend`, `RequireAuthMiddleware`,
   `AuthSettings.validate_token_resource`, `resource_server_url`,
   `get_tool_input_schema`.
3. Run your `run_suite` twice: default `AuthSettings`, then
   `validate_token_resource=True` with `resource_server_url`. Use a token verifier
   that returns the token's resource and does **not** check it. Use only local
   test tokens and reserved `.example` names.
4. The mock's header name, status codes for header errors, and error codes other
   than -32022 are lab choices. Change your checks where the real wire differs,
   and write down each change and why.
5. Record the wire bytes for each requirement, and every requirement you could not
   test. An untested one lowers coverage.

If a predicted divergence does not appear under defaults, the static reading missed
a path. Find it and record file and symbol.

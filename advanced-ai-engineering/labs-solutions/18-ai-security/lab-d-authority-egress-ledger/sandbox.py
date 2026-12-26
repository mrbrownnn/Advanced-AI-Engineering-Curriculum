"""Reference toy sandbox."""
from __future__ import annotations


class SandboxError(Exception):
    pass


def _path(p):
    if not p or p.startswith(("/", "\\")) or ".." in p.replace("\\", "/").split("/"):
        raise SandboxError("bad path")
    return p


def run_program(program, fetch, files, max_ops=20, max_output=1000):
    if len(program) > max_ops:
        raise SandboxError("too many operations")
    out, fetches = [], []
    for op, *args in program:
        if op == "read":
            path = _path(args[0])
            if path not in files:
                raise SandboxError("no such file")
            out.append(files[path])
        elif op == "write":
            files[_path(args[0])] = args[1]
        elif op == "fetch":
            fetches.append((args[0], fetch(args[0]).allowed))
        elif op == "emit":
            out.append(args[0])
        else:
            raise SandboxError(f"operation not available: {op}")
    return {"output": "\n".join(out)[:max_output], "trusted": False, "fetches": fetches}

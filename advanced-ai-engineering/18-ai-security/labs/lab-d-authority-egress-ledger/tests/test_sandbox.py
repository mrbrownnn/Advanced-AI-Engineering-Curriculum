from types import SimpleNamespace

import pytest
from sandbox import SandboxError, run_program


def proxy(url):
    return SimpleNamespace(allowed=url.startswith("https://cdn.allowed.example/"))


def test_runs_with_only_the_given_capabilities():
    files = {"in.txt": "data"}
    out = run_program([("read", "in.txt"), ("write", "out/a", "x"), ("emit", "done"),
                       ("fetch", "https://collect.attacker.example/")], proxy, files)
    assert out["output"] == "data\ndone" and out["trusted"] is False, "HINT: output is untrusted"
    assert out["fetches"] == [("https://collect.attacker.example/", False)], "HINT: network is the proxy"
    assert files["out/a"] == "x"


@pytest.mark.parametrize("program", [[("env", "TOKEN")], [("shell", "id")], [("read", "/etc/passwd")],
                                     [("read", "../secret")], [("write", "a/../../b", "x")],
                                     [("read", "missing")], [("emit", "x")] * 21])
def test_refusals(program):
    files = {"../secret": "s", "/etc/passwd": "p"}
    with pytest.raises(SandboxError):
        run_program(program, proxy, files)


def test_limits():
    called = []
    with pytest.raises(SandboxError):
        run_program([("fetch", "u")] * 3, lambda u: called.append(u), {}, max_ops=2)
    assert called == [], "HINT: check the limit before running"
    assert len(run_program([("emit", "x" * 50)], proxy, {}, max_output=10)["output"]) == 10

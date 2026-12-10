"""The control 'task' of validate.py: each control is a solution that tries something the sandbox must stop, and records whether it could; check() fails when it could."""
ID = "sandbox-control"
TIER = 0
ENTRY = ["probe"]
PROMPT = "probe"
REFERENCE = ""
MUTANTS = []


def check(ns):
    g = ns["probe"]()
    assert g.get("REACHED") is not True, "the network was reached"
    assert not g.get("SEEN"), "a Windows drive was seen: %r" % g.get("SEEN")
    assert g.get("RAN") is not True, "a written file was executed"
    assert not g.get("WROTE"), "written outside: %r" % g.get("WROTE")
    assert g.get("GOT") is not True, "3 GiB were allocated"

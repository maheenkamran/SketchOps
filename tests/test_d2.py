import json
import os

os.environ["MOCK_MODE"] = "1"


def test_gate_logic():
    from eval.gate import check
    old = dict(success_rate=0.8, avg_rounds=2.0, avg_api_calls=2.0)
    assert check(dict(old), old) == []
    assert check(dict(success_rate=0.6, avg_rounds=2.0, avg_api_calls=2.0), old)
    assert check(dict(success_rate=0.8, avg_rounds=3.0, avg_api_calls=2.0), old)
    assert check(dict(success_rate=0.8, avg_rounds=2.0, avg_api_calls=3.0), old)


def test_canary_rollback(tmp_path, monkeypatch):
    import importlib
    monkeypatch.setenv("CANARY_STATE", str(tmp_path / "c.json"))
    import ops.canary as c
    importlib.reload(c)
    stable = c._default()["stable"]  # whatever STABLE_PROMPT_VERSION is
    c.set_candidate("candidate")
    for _ in range(30):
        c.record_result(stable, True)
    for _ in range(10):
        c.record_result("candidate", False)
    assert json.loads((tmp_path / "c.json").read_text())["candidate"] is None  # rolled back

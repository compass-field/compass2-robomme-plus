"""Unit tests of tasks/premises.py and the task registry (no simulator, no model)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution  # noqa: E402


class Scripted(Premise):
    def __init__(self, name, verdicts, resolve=None, guess=None, stale_after=None):
        self.name, self.v, self._r, self._g, self.stale_after = name, verdicts, resolve, guess, stale_after

    def check(self, o, step):
        return Check(self.v(step))

    def resolve(self, w):
        return self._r

    def best_guess(self, w):
        return self._g


class Boom(Premise):
    name = "boom"

    def check(self, o, step):
        raise ValueError("bad input")


def run(mon, n):
    return [mon.update(object(), s) for s in range(n)]


def test_no_break_no_window_no_call():
    calls = []
    m = PremiseMonitor([Scripted("a", lambda s: OK)], rebuild=lambda w, i: calls.append(1))
    assert set(run(m, 50)) == {"ok"} and not calls and m.ledger()["windows"] == 0


def test_evidence_resolves_without_model():
    calls, applied = [], []
    p = Scripted("a", lambda s: BROKEN if 5 <= s < 10 else OK, resolve=Resolution(True, 1, "evidence:x"))
    m = PremiseMonitor([p], quiet=4, rebuild=lambda w, i: calls.append(1), on_resolved=lambda n, r: applied.append(r))
    st = run(m, 30)
    assert "window" in st and st.count("resolved") == 1 and not calls
    assert applied[0].how == "evidence:x" and not m.hold


def test_model_then_best_guess_and_budget():
    calls = []

    def rebuild(w, info):
        calls.append(info)
        return Resolution(True, 2, "model", uncertain=True)      # not confident -> not used

    p = Scripted("a", lambda s: BROKEN if s % 20 < 3 else OK, guess=Resolution(True, 0, "best_guess"))
    m = PremiseMonitor([p], quiet=5, max_rebuilds=2, rebuild=rebuild)
    run(m, 100)
    led = m.ledger()
    assert len(calls) == 2 and led["rebuilds"] == 2 and led["resolved_by"].get("best_guess", 0) == led["windows"]


def test_hold_and_deadline():
    p = Scripted("a", lambda s: BROKEN)                     # never settles
    m = PremiseMonitor([p], step_limit=100, reserve=30, quiet=5, quiet_max=1000)
    holds = []
    for s in range(100):
        m.update(object(), s)
        holds.append(m.hold)
    assert holds[10] and not holds[80] and m.expired and m.history[0]["reason"] == "deadline"


def test_unknown_is_not_broken_until_stale():
    m = PremiseMonitor([Scripted("a", lambda s: UNKNOWN, stale_after=10)], quiet=3)
    st = run(m, 9)
    assert set(st) == {"ok"}
    st = run(m, 5)
    assert "window" in st or "resolved" in st


def test_exceptions_never_raise():
    m = PremiseMonitor([Boom()], quiet=2)
    assert set(run(m, 10)) == {"ok"} and m.errors


def test_registry_empty_and_template_imports():
    from tasks import registry, template
    assert registry.TASKS == {}
    assert template.SPEC_EXAMPLE.robot == "gripper"
    try:
        registry.get("Anything")
    except KeyError as exc:
        assert "not registered" in str(exc)
    else:
        raise AssertionError("expected KeyError")


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)

"""B7 audit helpers: rendering, parsing, grading and sampling (no network)."""

from kwtfs.data import audit_v4
from kwtfs.data.schema import Item


def _item(**kw):
  base = dict(id="x", source="svamp", licence="MIT", genre="wordproblem", domain="d",
              question="2+2?", options=[], gold="4", answer_type="number",
              skill="arithmetic", source_split="train")
  return Item(**{**base, **kw})


def test_render_and_correct():
  mc = _item(options=["three", "four"], gold="four", answer_type="text")
  text, fmt = audit_v4.render(mc)
  assert "A. three" in text and "B. four" in text and "letter" in fmt
  assert audit_v4.correct(mc, "B") is True and audit_v4.correct(mc, "(A)") is False
  assert audit_v4.correct(mc, "four") is True
  num = _item()
  assert audit_v4.correct(num, 4) is True and audit_v4.correct(num, "4.0") is True
  assert audit_v4.correct(num, "5") is False and audit_v4.correct(num, "four") is None
  assert audit_v4.correct(num, None) is None


def test_parse_json_answer():
  assert audit_v4.parse('{"answer": "B", "confidence": 0.9}')["answer"] == "B"
  assert audit_v4.parse('text {"answer": 12} more')["answer"] == 12
  assert audit_v4.parse("no json") is None and audit_v4.parse('{"x": 1}') is None


def test_same_answer():
  mc = _item(options=["a", "b"], gold="a", answer_type="text")
  assert audit_v4.same_answer(mc, "B", "b.") and not audit_v4.same_answer(mc, "A", "B")
  assert audit_v4.same_answer(_item(), "12", 12.0) and not audit_v4.same_answer(_item(), None, 1)


def test_queue_needs_two_agreeing_disagreements():
  class Fake:
    model = "m"
    def __init__(self, replies):
      self.replies = replies
    def call(self, key, prompt):
      return {"text": self.replies[key.rsplit("|", 1)[1]]}
  it = _item()
  r = audit_v4.audit_item(Fake({"solve": '{"answer": 5}', "recheck": '{"answer": 5}'}), it)
  assert r["queued"] is True
  r = audit_v4.audit_item(Fake({"solve": '{"answer": 5}', "recheck": '{"answer": 4}'}), it)
  assert r["queued"] is False
  r = audit_v4.audit_item(Fake({"solve": '{"answer": 4}'}), it)
  assert r["queued"] is False and "recheck" not in r


def test_pilot_sample_spreads_and_skips_generated():
  items = [_item(id=f"s{i}", source="svamp") for i in range(50)]
  items += [_item(id=f"m{i}", source="math") for i in range(50)]
  items += [_item(id=f"g{i}", source="gen-count") for i in range(50)]
  got = audit_v4.pilot_sample(items, 20, extra_ids=["s49"])
  srcs = [it.source for it in got]
  assert srcs.count("svamp") >= 10 and srcs.count("math") == 10 and "gen-count" not in srcs
  assert "s49" in {it.id for it in got}


def test_decision_mapping():
  mc = _item(options=["a", "b", "c"], gold="a", answer_type="text")
  assert audit_v4.decision(mc, {"verdict": "KEY", "solve": "B"}) == ("keep", None)
  assert audit_v4.decision(mc, {"verdict": "SOLVER", "solve": "B"}) == ("fix", "b")
  assert audit_v4.decision(mc, {"verdict": "BOTH", "solve": "B"}) == ("drop", None)
  assert audit_v4.decision(mc, {"verdict": "NEITHER", "solve": "B"}) == ("drop", None)
  assert audit_v4.decision(_item(), {"verdict": "SOLVER", "solve": "180.0"}) == ("fix", "180")
  assert audit_v4.decision(_item(source="bev-decision"), {"verdict": "SOLVER", "solve": "1"}) == ("keep", None)
  assert audit_v4.parse_verdict('{"verdict": "solver", "reason": "x"}')["verdict"] == "SOLVER"
  assert audit_v4.parse_verdict("garbage")["verdict"] is None


def test_apply_policy_and_wilson():
  from kwtfs.data import apply_audit_v4 as P
  flags = {"a": {"queued": True, "source": "gsm8k"}, "b": {"queued": True, "source": "boolq"},
           "c": {"queued": True, "source": "bev-decision"}, "d": {"queued": False, "source": "x"},
           "e": {"queued": True, "source": "folio"}, "f": {"queued": True, "source": "siqa"}}
  adj = {"a": {"verdict": "SOLVER"}, "b": {"verdict": "KEY"}, "f": {"verdict": "BOTH"}}
  hand = {"fix_gold": {"e": {"gold": "Unknown", "reason": "r"}}, "drop": {}, "keep": {}}
  d = P.decide(flags, adj, hand)
  assert {k: v["action"] for k, v in d.items()} == {
      "a": "drop", "b": "keep", "c": "keep", "e": "fix", "f": "drop"}
  assert d["e"]["gold"] == "Unknown" and "d" not in d
  lo, hi = P.wilson(5, 100)
  assert 0.02 < lo < 0.05 < hi < 0.12 and P.wilson(0, 0) == (0.0, 0.0)


def test_hand_decisions_apply_even_when_not_queued():
  from kwtfs.data import apply_audit_v4 as P
  flags = {"s": {"queued": False, "source": "svamp"}}
  hand = {"fix_gold": {"s": {"gold": "25", "reason": "r"}}, "drop": {}, "keep": {}}
  assert P.decide(flags, {}, hand)["s"] == {"action": "fix", "gold": "25", "why": "hand: r"}

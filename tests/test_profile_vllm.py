"""v4 vLLM profiler logic with a fake engine (no GPU), and the equivalence check."""

import json
import math
import pathlib
import tempfile

from kwtfs.data import equivalence, profile_vllm as P
from kwtfs.data.schema import Item


def _mc(id_="m", gold="b", split="pool"):
  return Item(id=id_, source="arc", licence="x", genre="knowledge", domain="d",
              question="Q?", options=["a", "b", "c"], gold=gold, answer_type="text",
              split=split, skill="recall", source_split="train")


def _num(id_="n", split="pool"):
  return Item(id=id_, source="gsm8k", licence="x", genre="wordproblem", domain="d",
              question="2+2?", options=[], gold="4", answer_type="number", split=split,
              skill="arithmetic", source_split="train")


def test_letter_distribution():
  d = P.letter_distribution({10: math.log(0.6), 11: math.log(0.3), 99: -0.1}, [10, 11, 12], 3)
  assert abs(d["A"] - 2 / 3) < 1e-9 and abs(d["B"] - 1 / 3) < 1e-9 and d["C"] == 0.0
  assert P.letter_distribution({}, [10, 11], 2) == {"A": 0.5, "B": 0.5}


def test_jev_row_soft_and_argmax():
  r = P.jev_row(_mc(), {"A": 0.5, "B": 0.4, "C": 0.1}, 0.01)
  assert r["p_gold"] == 0.4 and r["jev_correct"] is False and r["answers"] == ["A"]


def test_topup_rule():
  sure = [{"mode": "jev", "p_gold": 0.95},
          {"mode": "direct", "correct": [False] * 4, "tokens": [3] * 4},
          {"mode": "cot", "correct": [False] * 4, "tokens": [100] * 4}]
  assert not P.needs_topup(sure)
  close = [{"mode": "direct", "correct": [True, True, False, True], "tokens": [3] * 4},
           {"mode": "cot", "correct": [True] * 4, "tokens": [100] * 4}]
  # margin 0.95 - 0.7485 > 0.10, but the halves disagree (direct 1.0 vs 0.5)
  assert P.needs_topup(close)
  split = [{"mode": "direct", "correct": [True, True, False, False], "tokens": [3] * 4},
           {"mode": "cot", "correct": [False, False, True, True], "tokens": [3] * 4}]
  assert P.needs_topup(split)


class FakeEngine:
  def __init__(self):
    self.calls = []

  def jev(self, items):
    self.calls.append(("jev", len(items)))
    return [P.jev_row(it, {"A": 0.1, "B": 0.8, "C": 0.1}, 0.001) for it in items]

  def sampled(self, items, mode, k, round_=1):
    self.calls.append((mode, len(items), k))
    text = "<answer>4</answer>" if mode == "cot" else "4"
    return [P.sampled_row(it, mode, [text] * k, [5] * k, [0.01] * k, round_) for it in items]


def test_run_profiles_every_mode_and_resumes():
  items = [_mc("m1"), _num("n1", split="test")]
  with tempfile.TemporaryDirectory() as d:
    eng = FakeEngine()
    path = P.run(eng, items, pathlib.Path(d), chunk=10, log=lambda *_: None)
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    modes = {(r["id"], r["mode"]) for r in rows}
    assert modes == {("m1", "jev"), ("m1", "direct"), ("m1", "cot"), ("n1", "direct"),
                     ("n1", "cot")}
    assert rows[0]["split"] in ("test", "pool") and all("seconds" in r for r in rows)
    eng2 = FakeEngine()
    P.run(eng2, items, pathlib.Path(d), chunk=10, log=lambda *_: None)
    assert eng2.calls == []  # nothing left to do


def test_ordered_puts_frozen_eval_first():
  got = P.ordered([_mc("p", split="pool"), _mc("t", split="test_v4"), _mc("v3", split="test")])
  assert [it.id for it in got] == ["v3", "t", "p"]


def test_equivalence_compare():
  v3 = {("a", "jev"): {"answers": ["B"]}, ("a", "cot"): {"correct": [True] * 40, "tokens": [100] * 40}}
  v4 = {("a", "jev"): {"answers": ["B"]}, ("a", "cot"): {"correct": [True] * 39 + [False], "tokens": [103] * 40}}
  out = equivalence.compare(v3, v4)
  assert out["jev"]["pass"] and out["cot"]["acc_pass"] and out["cot"]["tokens_pass"] and out["pass"]
  v4[("a", "cot")]["tokens"] = [120] * 40
  assert not equivalence.compare(v3, v4)["pass"]

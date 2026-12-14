"""R4 budget profiler: the cut-and-force rule and the oracle maths, without a GPU."""

import types

from kwtfs.data import budget_r4 as br
from kwtfs.data import schema


def _item(i, options=("10", "12"), gold="12", source="s"):
  return schema.Item(id=f"x{i}", source=source, licence="mit", genre="arith", domain="d",
                     question=f"q{i}", options=list(options), gold=gold, answer_type="text")


class FakeTok:
  """One character per token; token 9 is </think>."""

  def decode(self, ids):
    return "".join("</think>" if t == 9 else chr(t) for t in ids)

  def encode(self, s, add_special_tokens=False):
    return [ord(c) for c in s]


class FakeEngine:
  think_end = 9

  def __init__(self):
    self.tok = FakeTok()
    self.forced = []

  def enc(self, s):
    return self.tok.encode(s)

  def sample(self, prompts, max_tokens):
    outs = []
    for _ in prompts:
      if max_tokens == 256:  # cot: one short finished sample with an answer, three long ones
        short = "ok <answer>B</answer>"
        cs = [types.SimpleNamespace(token_ids=[ord(c) for c in short], finish_reason="stop",
                                    text=short)]
        cs += [types.SimpleNamespace(token_ids=[ord("a")] * 256, finish_reason="length",
                                     text="a" * 256) for _ in range(3)]
      else:  # think: closes at token 100 in one sample, never in the others
        ids = [ord("t")] * 99 + [9] + [ord("z")] * 50
        cs = [types.SimpleNamespace(token_ids=ids, finish_reason="stop", text="")]
        cs += [types.SimpleNamespace(token_ids=[ord("t")] * 512, finish_reason="length", text="")
               for _ in range(3)]
      outs.append(types.SimpleNamespace(prompt_token_ids=[1, 2, 3], outputs=cs))
    return outs

  def force(self, token_lists):
    self.forced += token_lists
    return [("B", 2) for _ in token_lists]


def test_plans():
  dec = lambda ids: lambda k: "".join(map(chr, ids[:k]))
  ids = [ord(c) for c in "abc <answer>7</answer> more text"]
  assert br.cot_plan(ids, True, dec(ids), 64) == ("natural", None)
  assert br.cot_plan(ids, False, dec(ids), 25)[0] == "tagged"
  assert br.cot_plan(ids, True, dec(ids), 4) == ("force", ids[:4])
  assert br.think_plan([1, 9, 2], 9, 5) == ([1, 9], True)
  assert br.think_plan([1, 2, 3, 9], 9, 2) == ([1, 2], False)


def test_budget_rows():
  eng = FakeEngine()
  rows, _ = br.budget_rows(eng, [_item(0)])
  r = rows[0]
  assert len(r["cot"]) == 4 and len(r["think"]) == 4
  first = r["cot"][0]["b"]
  assert first["32"]["how"] == "natural" and first["32"]["correct"] and first["32"]["tokens"] == 21
  long_ = r["cot"][1]["b"]
  assert long_["32"] == {"how": "forced", "answer": "B", "correct": True, "tokens": 34}
  assert long_["256"]["tokens"] == 258
  closed = r["think"][0]["b"]
  assert closed["128"]["tokens"] == 102 and closed["512"]["tokens"] == 102  # closed at 100
  assert closed["256"]["tokens"] == 102
  assert r["think"][1]["b"]["256"]["tokens"] == 258
  # every forced prompt keeps the prompt ids and the cut, then the fixed suffix
  assert all(f[:3] == [1, 2, 3] for f in eng.forced)
  # 3 long cot samples x 4 budgets + 4 think samples x 3 budgets
  assert len(eng.forced) == 12 + 12


def test_stratified_and_oracle():
  items = [_item(i, source="a") for i in range(30)] + [_item(100 + i, source="b") for i in range(10)]
  got = br.stratified(items, 8)
  assert len(got) == 8 and sum(it.source == "b" for it in got) == 2
  s = {"i1": {"jev": ([0.9], [1.0]), "cot32": ([1, 1, 0, 0], [30] * 4),
              "cot256": ([1, 1, 1, 1], [200] * 4)},
       "i2": {"cot32": ([1, 1, 1, 1], [20] * 4), "cot256": ([1, 1, 1, 1], [100] * 4),
              "direct": ([0, 0, 0, 0], [5] * 4)}}
  o = br.oracle_stats(s, ("jev", "cot32", "cot256"))
  assert o["n"] == 2
  assert abs(o["fixed"]["jev"] - (0.9 - 0.0005 + 0 - 0.0025) / 2) < 1e-4  # i2 falls back to direct
  assert abs(o["oracle_u"] - ((1 - 0.1) + (1 - 0.01)) / 2) < 1e-4  # i1: cot256 beats jev
  assert o["oracle_split_half_u"] <= o["oracle_u"] + 1e-9

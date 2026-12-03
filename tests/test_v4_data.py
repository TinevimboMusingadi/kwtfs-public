"""v4 corpus pieces: schema fields, register, loaders, contamination and paraphrase
dedup, sampling and split planning. Loader tests skip when raw data is absent."""

import collections
import json

import numpy as np
import pytest

from kwtfs.data import build_v4, dedup, generators, loaders_v4, register, schema, semantic
from kwtfs.data.schema import Item


def _item(**kw):
  base = dict(id="x", source="svamp", licence="MIT", genre="wordproblem", domain="d",
              question="Ann has 3 apples and buys 4 more at the market today. How many now?",
              options=[], gold="7", answer_type="number", skill="arithmetic",
              source_split="train")
  return Item(**{**base, **kw})


# -- schema ----------------------------------------------------------------------

def test_v4_fields_roundtrip_and_v3_rows_still_load():
  it = _item()
  assert Item.from_json(it.to_json()) == it
  v3_line = json.dumps({"id": "a", "source": "gsm8k", "licence": "MIT", "genre": "wordproblem",
                        "domain": "gsm8k", "question": "q?", "options": [], "gold": "1",
                        "answer_type": "number", "difficulty": {}, "split": "sft", "meta": {},
                        "hash": "abc"})
  old = Item.from_json(v3_line)
  assert old.skill == "" and old.lang == "en" and old.source_split == ""
  assert schema.problems(old) == []  # v3 rules unchanged


def test_problems_v4_rules():
  assert schema.problems_v4(_item()) == []
  assert any("source_split" in p for p in schema.problems_v4(_item(source_split="test")))
  assert any("missing skill" in p for p in schema.problems_v4(_item(skill="")))
  assert any("unknown skill" in p for p in schema.problems_v4(_item(skill="vibes")))
  assert any("unknown genre" in p for p in schema.problems_v4(_item(genre="poetry")))
  assert any("fewer than 2" in p for p in schema.problems_v4(
      _item(options=["7"], answer_type="text")))


# -- register --------------------------------------------------------------------

def test_register_is_complete():
  names = [s.name for s in register.SOURCES.values()]
  assert len(names) == len(set(names))
  for s in register.SOURCES.values():
    assert s.role in ("train", "eval", "rejected")
    assert s.reason and s.licence and s.redistribution in ("text", "ids-only", "no")
    if s.role == "train":
      assert s.train_files, s.name
      assert s.name in loaders_v4.TRAIN_LOADERS or s.name in (
          "bev-decision", "gsm8k", "aqua_rat", "arc", "openbookqa", "commonsenseqa")
    if s.role == "eval":
      assert not s.train_files and s.eval_files
  # non-commercial or no-train-split sources are not trained on
  for s in register.SOURCES.values():
    if "nc" in s.licence or "non-commercial" in s.card_terms:
      assert s.role != "train", s.name


def test_content_hash_is_order_free():
  reg = {"a": {"files": {"x": {"sha256": "1"}, "y": {"sha256": "2"}}}}
  reg2 = {"a": {"files": {"y": {"sha256": "2"}, "x": {"sha256": "1"}}}}
  assert register.content_hash("a", reg) == register.content_hash("a", reg2)


# -- MATH answer extraction ----------------------------------------------------------

@pytest.mark.parametrize("solution,want", [
    (r"so the answer is $\boxed{42}$.", "42"),
    (r"$\boxed{-3}$", "-3"),
    (r"$\boxed{1{,}234}$", "1234"),
    (r"$\boxed{12,345}$", "12345"),
    (r"$\boxed{\$18.90}$", "18.90"),
    (r"$\boxed{30^\circ}$", "30"),
    (r"$\boxed{\frac{1}{2}}$", None),
    (r"$\boxed{x^2+1}$", None),
    (r"$\boxed{(1, 2)}$", None),
    (r"first $\boxed{3}$ then $\boxed{\{5\}}$", None),
    ("no box here", None),
])
def test_math_numeric(solution, want):
  assert loaders_v4.math_numeric(loaders_v4.math_boxed(solution)) == want


def test_math_boxed_nested():
  assert loaders_v4.math_boxed(r"\boxed{\frac{a}{b}}") == r"\frac{a}{b}"


# -- contamination and dedup ----------------------------------------------------------

def test_contamination_ignores_gold_and_catches_near_copies():
  q = ("A farmer has 17 cows and buys 5 more cows at the weekly market. "
       "How many cows does the farmer have now in total on the farm?")
  ref = [_item(id="E", question=q, gold="22")]
  pool = [_item(id="copy", question=q.replace("weekly", "Weekly") + " ", gold="99"),
          _item(id="near", question=q + " Show the number.", gold="22"),
          _item(id="other", question="What is the capital city of Kenya, the country?",
                gold="Nairobi")]
  hits = dedup.contaminated(pool, ref)
  assert set(hits) == {"copy", "near"} and hits["copy"][0] == "E"


def test_semantic_nearest_only_looks_back():
  v = np.eye(3, dtype=np.float32)[[0, 0, 1]]
  best, arg = semantic.nearest(v, v, same=True)
  assert arg[1] == 0 and best[1] == pytest.approx(1.0)
  assert best[0] == -1.0  # the first row has nothing before it


def test_paraphrase_drops_with_fake_embedder():
  vecs = {"a": [1, 0, 0], "a2": [0.99, 0.14, 0], "b": [0, 1, 0], "e": [0, 0, 1],
          "e2": [0, 0.1, 0.995], "g": [1, 0, 0]}
  def emb(texts):
    out = np.array([vecs[t] for t in texts], dtype=np.float32)
    return out / np.linalg.norm(out, axis=1, keepdims=True)
  pool = [_item(id="a", question="a"), _item(id="a2", question="a2"),
          _item(id="b", question="b"), _item(id="e2", question="e2"),
          _item(id="g", question="g", source="gen-count")]  # exempt
  ref = [_item(id="E", question="e", source="eval:svamp")]
  drops, stats = semantic.paraphrase_drops(pool, ref, emb)
  assert drops["a2"][2] == "pool" and drops["e2"][2] == "eval"
  assert "a" not in drops and "b" not in drops and "g" not in drops
  assert stats["embedded_pool"] == 4
  # different gold: a paraphrase with another answer is kept inside the pool
  pool[1].gold = "8"
  drops, _ = semantic.paraphrase_drops(pool, ref, emb)
  assert "a2" not in drops


# -- sampling and splits --------------------------------------------------------------

def test_stratified_keeps_rare_strata():
  items = [_item(id=f"c{i}", domain="common") for i in range(100)]
  items += [_item(id=f"r{i}", domain="rare") for i in range(3)]
  got = build_v4.stratified(items, 10, 0)
  assert len(got) == 10 and sum(it.domain == "rare" for it in got) == 3
  assert build_v4.stratified(items, None, 0) == items


def test_expected_mode_is_defined_for_every_generator_item():
  for it in generators.all_generators(4):
    assert build_v4.expected_mode(it) in ("fast", "boundary", "cot")


def test_assign_splits_holds_out_whole_sources_and_skill():
  items = ([_item(id=f"s{i}", source="strategyqa") for i in range(10)]
           + [_item(id=f"g{i}", source="gen-logicgrid") for i in range(10)]
           + [_item(id=f"v{i}", source="svamp") for i in range(50)]
           + [_item(id=f"o{i}", source="gsm8k", meta={"v3_split": "sft"}) for i in range(5)])
  build_v4.assign_splits(items)
  split = {it.id: it.split for it in items}
  assert all(split[f"s{i}"] == "ood_v4" for i in range(10))
  assert all(split[f"g{i}"] == "ood_v4" for i in range(10))
  assert all(split[f"o{i}"] == "pool" for i in range(5))
  assert collections.Counter(split[f"v{i}"] for i in range(50)) == {"test_v4": 10, "pool": 40}


# -- loaders on real data (skipped without the raw downloads) ---------------------------

def _have(name):
  s = register.SOURCES[name]
  return all(register.local(name, f).exists() for f in s.train_files)


@pytest.mark.parametrize("name", sorted(loaders_v4.TRAIN_LOADERS))
def test_loader_rows_are_valid_and_balanced(name):
  if not _have(name):
    pytest.skip("raw data not downloaded")
  items = loaders_v4.TRAIN_LOADERS[name]("train")
  assert items
  bad = [it for it in items if schema.problems_v4(it)]
  assert len(bad) <= 0.01 * len(items), (name, schema.problems_v4(bad[0]))
  assert len({it.id for it in items}) == len(items)
  assert all(it.source == name and it.source_split == "train" for it in items)
  mc = [it for it in items if it.options and len(set(it.options)) == len(it.options)]
  for k in {len(it.options) for it in mc}:
    group = [it for it in mc if len(it.options) == k]
    if len(group) < 300:
      continue
    pos = collections.Counter(it.options.index(it.gold) for it in group)
    assert min(pos.values()) > 0.6 * len(group) / k, (name, k, pos)


def test_dedup_text_separates_same_stem_with_different_options():
  a = _item(id="a", question="Goal: shovel\nWhich solution achieves the goal?",
            options=["dig a hole with it", "stir soup with it"], gold="dig a hole with it",
            answer_type="text")
  b = _item(id="b", question=a.question, options=["clear snow with it", "brush teeth with it"],
            gold="clear snow with it", answer_type="text")
  c = _item(id="c", question=a.question, options=list(reversed(a.options)), gold=a.gold,
            answer_type="text")
  key = loaders_v4.dedup_text
  assert key(a) != key(b) and key(a) == key(c)  # option order does not matter
  assert dedup.contaminated([b, c], [a], key=key) == {"c": ("a", 1.0)}


def test_contamination_catches_open_copy_of_multiple_choice_eval():
  stem = ("The first term of a sequence is 1, and each later term is the sum of all the "
          "previous terms. What is the value of the first term which exceeds 5000?")
  opts = ["the answer is eight thousand one hundred and ninety two exactly",
          "the answer is four thousand and ninety six which is a power of two",
          "the answer is sixteen thousand three hundred and eighty four in total",
          "the answer is two thousand and forty eight because it doubles each time"]
  ref = [_item(id="E", question=stem, options=opts, gold=opts[0], answer_type="text")]
  pool = [_item(id="open", question=stem, gold="8192")]
  assert "open" not in dedup.contaminated(pool, ref, key=loaders_v4.dedup_text)  # options dilute
  assert "open" in dedup.contaminated_mixed(pool, ref, key=loaders_v4.dedup_text)

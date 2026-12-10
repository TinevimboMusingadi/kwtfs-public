"""v4 generators: valid items, exact gold (re-derived from meta), balance, knobs."""

import collections
import datetime
import itertools
import re

import pytest

from kwtfs.data import generators, schema

N = 24


@pytest.fixture(scope="module")
def items():
  return generators.all_generators(n_per_cell=N)


def _by(items, source):
  return [it for it in items if it.source == source]


def test_all_valid_unique_and_tagged(items):
  assert all(not schema.problems_v4(it) for it in items), [
      (it.id, schema.problems_v4(it)) for it in items if schema.problems_v4(it)][:3]
  ids = [it.id for it in items]
  assert len(ids) == len(set(ids))
  assert {it.source for it in items} == set(generators.GENERATORS)
  assert all(it.source_split == "generated" and it.lang == "en" for it in items)


def test_deterministic():
  a = generators.counting(5)
  b = generators.counting(5)
  assert [x.to_json() for x in a] == [x.to_json() for x in b]


def test_yesno_balanced_per_source(items):
  for src in generators.GENERATORS:
    yn = [it for it in _by(items, src) if sorted(it.options) == ["no", "yes"]]
    if not yn:
      continue
    c = collections.Counter(it.gold for it in yn)
    assert abs(c["yes"] - c["no"]) <= max(2, 0.06 * len(yn)), (src, c)


def test_gold_position_uniform(items):
  with_opts = [it for it in items if it.options]
  for k in (2, 3, 4, 5):
    group = [it for it in with_opts if len(it.options) == k]
    if len(group) < 60:
      continue
    pos = collections.Counter(it.options.index(it.gold) for it in group)
    expect = len(group) / k
    assert all(abs(pos[p] - expect) < 0.35 * expect for p in range(k)), (k, pos)


def test_numeric_items_show_options_for_half(items):
  num = [it for it in items if it.answer_type == "number" and "options_shown" in it.difficulty]
  shown = sum(it.difficulty["options_shown"] for it in num)
  assert 0.4 < shown / len(num) < 0.6
  assert all(bool(it.options) == it.difficulty["options_shown"] for it in num)


def _date(s):
  return datetime.date.fromisoformat(s)


def test_date_gold_exact(items):
  for it in _by(items, "gen-date"):
    start = _date(it.meta["start"])
    end = start + datetime.timedelta(days=sum(it.meta["shifts"]))
    if it.domain == "weekday":
      assert it.gold == generators.WEEKDAYS[end.weekday()]
      assert it.meta["weekday"] == generators.WEEKDAYS[start.weekday()]
    elif it.domain == "after":
      assert it.gold == f"{generators.MONTHS[end.month - 1]} {end.day}, {end.year}"
    elif it.domain == "between":
      assert int(it.gold) == (_date(it.meta["end"]) - start).days
    else:
      assert it.gold == ("yes" if it.meta["month"] == end.month else "no")


def test_count_gold_exact(items):
  for it in _by(items, "gen-count"):
    if it.domain == "letters":
      assert int(it.gold) == it.meta["text"].count(it.meta["letter"])
      assert f"\"{it.meta['text']}\"" in it.question
    else:
      words = {"a": 1, "an": 1, "two": 2, "three": 3, "four": 4, "five": 5}
      cat = generators._CATEGORIES[it.meta["target"]]  # pylint: disable=protected-access
      total = 0
      for p in it.meta["parts"]:
        k, name = p.split(" ", 1)
        base = re.sub(r"(es|s)$", "", name) if words[k] > 1 else name
        if base in cat or base + "e" in cat:
          total += words[k]
      assert int(it.gold) == total, it.question


def test_sort_gold_exact(items):
  for it in _by(items, "gen-sort"):
    if it.domain == "numbers":
      vals = sorted(it.meta["values"], reverse=it.meta["order"] == "largest")
      assert int(it.gold) == vals[it.difficulty["k"] - 1]
    elif it.domain == "alphabetical":
      assert it.gold == sorted(it.meta["words"])[it.difficulty["k"] - 1]
    else:  # ranking: clues are consistent with the stored order and pin it down
      order = it.meta["order"]
      clues = re.findall(r"(\w+) is \w+ than (\w+)\.", it.question)
      assert len(clues) == len(order) - 1
      solutions = [p for p in itertools.permutations(order)
                   if all(p.index(a) < p.index(b) for a, b in clues)]
      assert solutions == [tuple(order)]
      assert it.gold in order


def test_units_gold_exact(items):
  for it in _by(items, "gen-units"):
    m = it.meta
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", it.question)]
    if it.domain == "convert":
      x = nums[-1]
      want = x * m["ratio"] if m["down"] else x / m["ratio"]
      assert abs(float(it.gold) - want) < 1e-9, it.question
    else:
      assert it.gold == ("yes" if m["a"] * m["ratio"] > m["b"] else "no")


def test_multicompare_gold_exact(items):
  for it in _by(items, "gen-multicompare"):
    sides = it.question.split("Store B")
    def total(text):
      m = re.search(r"has (\d+) \w+ of (\d+) \w+(?: and (\d+) loose)?", text)
      if m:
        return int(m.group(1)) * int(m.group(2)) + int(m.group(3) or 0)
      return int(re.search(r"has (\d+) ", text).group(1))
    a, b = total(sides[0]), total(sides[1])
    assert (a, b) == (it.meta["total_a"], it.meta["total_b"])
    assert it.gold == ("yes" if a > b else "no")
    if it.difficulty["gap"] == "tiny":
      assert abs(a - b) <= 3


def test_logic_grid_unique_and_gold(items):
  for it in _by(items, "gen-logicgrid"):
    house_of, pet_of = it.meta["house_of"], it.meta["pet_of"]
    people, pets = list(house_of), list(pet_of.values())
    n = len(people)
    def holds(c, hs, ps):
      t = c[0]
      return {
          "house": lambda: hs[c[1]] == c[2], "pet": lambda: ps[c[1]] == c[2],
          "left": lambda: hs[c[1]] < hs[c[2]], "next": lambda: abs(hs[c[1]] - hs[c[2]]) == 1,
          "nothouse": lambda: hs[c[1]] != c[2], "notpet": lambda: ps[c[1]] != c[2],
          "pethouse": lambda: any(ps[p] == c[1] and hs[p] == c[2] for p in people),
      }[t]()
    sols = [(dict(zip(people, h)), dict(zip(people, pp)))
            for h in itertools.permutations(range(1, n + 1))
            for pp in itertools.permutations(pets)
            if all(holds(c, dict(zip(people, h)), dict(zip(people, pp)))
                   for c in it.meta["clues"])]
    assert len(sols) == 1 and sols[0] == (house_of, pet_of)
    m = re.search(r"Who owns the (\w+)\?$", it.question)
    if m:
      assert pet_of[it.gold] == m.group(1)
    else:
      h = int(re.search(r"house (\d)\?$", it.question).group(1))
      assert house_of[[p for p in people if pet_of[p] == it.gold][0]] == h


def test_knobs_cover_easy_and_hard(items):
  """Every family spans its knob range, so items land on both sides of the boundary."""
  spans = {
      "gen-date": ("span", {"small", "medium", "large"}),
      "gen-count": ("length", {1, 4, 8}),
      "gen-units": ("hops", {1, 2, 3}),
      "gen-multicompare": ("steps", {1, 2, 3}),
      "gen-logicgrid": ("people", {3, 4, 5}),
  }
  for src, (knob, want) in spans.items():
    got = {it.difficulty.get(knob) for it in _by(items, src)} - {None}
    assert want <= got, (src, got)


def test_yesno_order_does_not_leak_gold(items):
  yn = [it for it in items if sorted(it.options) == ["no", "yes"]]
  first_yes = [it.gold == "yes" for it in yn if it.options[0] == "yes"]
  first_no = [it.gold == "yes" for it in yn if it.options[0] == "no"]
  assert abs(sum(first_yes) / len(first_yes) - sum(first_no) / len(first_no)) < 0.1


def test_tracking_gold_exact(items):
  for it in _by(items, "gen-tracking"):
    holds = dict(it.meta["start"])
    for a, b in it.meta["swaps"]:
      holds[a], holds[b] = holds[b], holds[a]
    assert holds[it.gold] == it.meta["object"]
    assert len(it.meta["swaps"]) == it.difficulty["swaps"]
    assert all(sorted(x) != sorted(y) for x, y in zip(it.meta["swaps"], it.meta["swaps"][1:]))


def test_compare_ext_gold_exact(items):
  truth = {"more": lambda a, b: a > b, "at_least": lambda a, b: a >= b,
           "not_more": lambda a, b: a <= b, "less": lambda a, b: a < b}
  for it in _by(items, "gen-compare"):
    a, b = [int(x.replace(",", "")) for x in re.findall(r"\d[\d,]*", it.question)]
    assert (a, b) == (it.meta["a"], it.meta["b"])
    assert it.gold == ("yes" if truth[it.difficulty["frame"]](a, b) else "no")
    if it.difficulty["gap"] == "tiny":
      assert abs(a - b) <= 3


def test_arith_ext_gold_exact(items):
  for it in _by(items, "gen-arith"):
    x = None
    for sent in re.split(r"(?<=[.?])\s+", it.question):
      n = re.findall(r"\d+", sent)
      if sent.startswith("A warehouse starts"):
        x = int(n[0])
      elif "receives" in sent:
        x += int(n[0])
      elif "sends out" in sent:
        x -= int(n[0])
      elif "doubles" in sent:
        x *= 2
      elif "splits" in sent:
        x //= int(n[0])
    assert int(it.gold) == x and x >= 0, it.question
    assert len(it.meta["ops"]) == it.difficulty["steps"]


def test_new_knobs_span(items):
  assert {it.difficulty["swaps"] for it in _by(items, "gen-tracking")} == {1, 2, 3, 5, 7}
  assert {it.difficulty["digits"] for it in _by(items, "gen-compare")} == {2, 4, 6, 8, 9}
  assert {it.difficulty["steps"] for it in _by(items, "gen-arith")} == {1, 2, 3, 4, 5}

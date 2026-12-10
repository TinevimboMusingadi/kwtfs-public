"""v4 procedural generators: exact gold answers and difficulty knobs.

    from kwtfs.data import generators
    items = generators.all_generators(n_per_cell=40)

Nine families, each with knobs chosen so that the easy end is settled by a
one-step decision or an instant answer and the hard end needs reasoning, with
the switching boundary somewhere in between (and at a different place for
each model size):

| family | source id | knobs |
|---|---|---|
| date arithmetic | gen-date | operation, span (days), chained steps |
| counting | gen-count | letters: word/phrase length; objects: mentions, distractors |
| sorting and ranking | gen-sort | list length, value closeness; ranking chain length |
| unit conversion | gen-units | chained conversions, decimals, compare gap |
| multi-step comparison | gen-multicompare | expression steps, gap between the sides |
| logic grids | gen-logicgrid | people, attributes, clue mix |
| object tracking | gen-tracking | swaps (1-7), people |
| compare, extended from v3 | gen-compare | digits 2-9, gap, framing ("at least", "not more than") |
| arith, extended from v3 | gen-arith | digits 1-5, steps 1-5, options shown or not |

Balance rules, all checked in tests/test_generators.py:
- yes/no gold alternates by index, so it is 50/50 in every cell;
- options are shuffled with a seed per item, so the gold letter is uniform;
- numeric answers show options for half the items (jev possible) and none for
  the other half (direct/cot only), as in v3.

Every item records its knobs in `difficulty`, and every gold answer is
re-derivable from `meta`, which the tests do.
"""

from __future__ import annotations

import datetime
import hashlib
import itertools
import random

from kwtfs.data.schema import Item

WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December")


def _rng(*key) -> random.Random:
  return random.Random(hashlib.sha256(repr(("v4gen",) + key).encode()).hexdigest())


def _shuffle(options, gold, key):
  """Shuffle the distractors; put gold at a position that cycles with the item
  index (key[-1]), from a per-cell offset, so positions are exactly balanced."""
  assert list(options).count(gold) == 1, (options, gold)
  rest = [o for o in options if o != gold]
  _rng("opts", key).shuffle(rest)
  k = len(options)
  if isinstance(key[-1], int):
    pos = (key[-1] + _rng("pos", key[:-1]).randrange(k)) % k
  else:
    pos = _rng("pos", key).randrange(k)
  rest.insert(pos, gold)
  return rest


def _yesno(gold: str, key):
  """yes/no order from a hash of the key, not the index cycle: gold alternates
  with the index, so cycling would make the option order give the answer away."""
  opts = ["yes", "no"]
  _rng("yesno", key).shuffle(opts)
  return opts


def _num_options(rng, gold: int | float, key, k: int = 3, kind: str = "int",
                 steps=(1, 2, 3, 5, 10, 100)):
  """Near-miss distractors (off by one, digit slips, a wrong step)."""
  out: set = set()
  tries = 0
  while len(out) < k and tries < 200:
    tries += 1
    if kind == "int":
      d = rng.choice(steps) * rng.choice([1, -1])
      v = int(gold) + d
      if v >= 0 and v != gold:
        out.add(v)
    else:
      v = round(gold * rng.choice([0.1, 10, 0.5, 2, 1.1, 0.9]), 4)
      if v != gold and v > 0:
        out.add(v)
  opts = [_fmt(v) for v in [gold, *sorted(out)]]
  return _shuffle(opts, _fmt(gold), key)


def _fmt(v) -> str:
  if isinstance(v, float):
    s = f"{v:.4f}".rstrip("0").rstrip(".")
    return s
  return str(v)


def _item(source, genre, skill, domain, i, question, options, gold, answer_type, difficulty,
          meta=None, key=None) -> Item:
  key = key or "-".join(str(v) for v in difficulty.values())
  return Item(id=f"{source}-{domain}-{key}-{i}", source=source, licence="generated",
              genre=genre, domain=domain, question=question, options=options, gold=str(gold),
              answer_type=answer_type, difficulty=difficulty, meta=meta or {},
              skill=skill, lang="en", source_split="generated")


def _date_text(d: datetime.date) -> str:
  return f"{MONTHS[d.month - 1]} {d.day}, {d.year}"


def _rand_date(rng) -> datetime.date:
  return datetime.date(rng.randint(1995, 2035), 1, 1) + datetime.timedelta(days=rng.randint(0, 364))


# -- date arithmetic -------------------------------------------------------------

def dates(n_per_cell: int = 40) -> list[Item]:
  """Weekday shifts, date after N days, days between dates, and yes/no checks.

  Knobs: span (small <= 7 days, medium <= 60, large <= 1000) and steps (1-3
  chained shifts). Small one-step shifts are instant; large chained ones cross
  month ends and leap days and need working out.
  """
  items = []
  spans = {"small": (1, 7), "medium": (8, 60), "large": (61, 1000)}
  for span, (lo, hi) in spans.items():
    for steps in (1, 2, 3):
      for i in range(n_per_cell):
        rng = _rng("date", span, steps, i)
        kind = ("weekday", "after", "between", "yesno")[i % 4]
        start = _rand_date(rng)
        shifts = []
        for s in range(steps):
          mag = rng.randint(lo, hi)
          sign = 1 if s == 0 or rng.random() < 0.6 else -1
          shifts.append(sign * mag)
        total = sum(shifts)
        if total == 0:
          shifts[0] += 1
          total += 1
        end = start + datetime.timedelta(days=total)
        phrase = _shift_phrase(shifts)
        diff = {"span": span, "steps": steps, "kind": kind, "days": abs(total)}
        meta = {"start": start.isoformat(), "shifts": shifts}
        if kind == "weekday":
          wd = WEEKDAYS[start.weekday()]
          gold = WEEKDAYS[end.weekday()]
          q = f"Today is {wd}. If you {phrase}, what day of the week will it be?"
          pool = [w for w in WEEKDAYS if w != gold]
          rng.shuffle(pool)
          opts = _shuffle([gold] + pool[:3], gold, ("date", span, steps, i))
          items.append(_item("gen-date", "date", "date-arithmetic", "weekday", i, q, opts,
                             gold, "text", diff, {**meta, "weekday": wd}))
        elif kind == "after":
          gold = _date_text(end)
          q = f"Starting from {_date_text(start)}, {phrase}. What is the date?"
          wrong = {end + datetime.timedelta(days=d) for d in (1, -1, 7, -7, 30, -30, 2)}
          wrong |= {_month_slip(end)}
          wrong.discard(end)
          wrong = sorted(wrong)
          rng.shuffle(wrong)
          opts = _shuffle([gold] + [_date_text(w) for w in wrong[:3]], gold,
                          ("date", span, steps, i))
          items.append(_item("gen-date", "date", "date-arithmetic", "after", i, q, opts,
                             gold, "text", diff, meta))
        elif kind == "between":
          other = start + datetime.timedelta(days=abs(total))
          gold = abs(total)
          q = (f"How many days are there from {_date_text(start)} to {_date_text(other)}? "
               "Count the end date but not the start date.")
          shown = (i // 4) % 2 == 0
          opts = _num_options(rng, gold, ("date", span, steps, i)) if shown else []
          items.append(_item("gen-date", "date", "date-arithmetic", "between", i, q, opts,
                             gold, "number", {**diff, "options_shown": shown},
                             {**meta, "end": other.isoformat()}))
        else:  # yes/no: is the resulting date in a named month (or before a date)?
          want = (i // 4) % 2 == 0  # balance yes/no
          month = end.month if want else ((end.month + rng.choice([0, 1, 10])) % 12) + 1
          if not want and month == end.month:
            month = end.month % 12 + 1
          gold = "yes" if month == end.month else "no"
          q = (f"Starting from {_date_text(start)}, {phrase}. "
               f"Is the resulting date in {MONTHS[month - 1]}?")
          items.append(_item("gen-date", "date", "date-arithmetic", "yesno", i, q,
                             _yesno(gold, ("date", span, steps, i)), gold, "text", diff,
                             {**meta, "month": month}))
  return items


def _shift_phrase(shifts) -> str:
  parts = []
  for s in shifts:
    n = abs(s)
    unit = "day" if n == 1 else "days"
    if n % 7 == 0 and n <= 70:
      unit, n = ("week" if n == 7 else "weeks"), n // 7
    parts.append(f"{'go forward' if s > 0 else 'go back'} {n} {unit}")
  if len(parts) == 1:
    return parts[0]
  return ", then ".join(parts)


def _month_slip(d: datetime.date) -> datetime.date:
  m = d.month % 12 + 1
  y = d.year + (1 if d.month == 12 else 0)
  return datetime.date(y, m, min(d.day, 28))


# -- counting -----------------------------------------------------------------------

_WORDS = ("strawberry", "banana", "mississippi", "bookkeeper", "committee", "assessment",
          "parallel", "occurrence", "necessary", "possession", "referee", "tennessee",
          "balloon", "letter", "coffee", "address", "pepper", "success", "giraffe",
          "barrel", "cinnamon", "embarrass", "millennium", "accommodate", "programming")
_PHRASE_WORDS = ("the", "red", "barrel", "rolled", "across", "a", "narrow", "street",
                 "under", "tall", "green", "trees", "while", "seven", "small", "ducks",
                 "slept", "near", "river", "bank", "every", "summer", "evening")
_CATEGORIES = {
    "fruits": ("apple", "banana", "peach", "plum", "orange", "pear", "mango", "grape"),
    "animals": ("dog", "cat", "rabbit", "goat", "cow", "horse", "duck", "pig"),
    "instruments": ("violin", "piano", "flute", "drum", "trumpet", "guitar", "clarinet"),
    "vegetables": ("carrot", "potato", "onion", "cabbage", "lettuce", "turnip", "leek"),
}
_NUMBER_WORDS = {1: "a", 2: "two", 3: "three", 4: "four", 5: "five"}


def _count_phrase(k: int, name: str) -> str:
  if k == 1:
    return f"{'an' if name[0] in 'aeiou' else 'a'} {name}"
  return f"{_NUMBER_WORDS[k]} {name}{'es' if name.endswith(('sh', 'ch')) else 's'}"


def counting(n_per_cell: int = 40) -> list[Item]:
  """Letter counts in words or phrases, and category counts over a list.

  Knobs: letters, text length (1 word, 4-word phrase, 8-word phrase);
  objects, number of mentions (3, 6, 10) with plural multipliers and
  distractor categories. Short items are instant; long ones need a careful pass.
  """
  items = []
  for length in (1, 4, 8):
    for i in range(n_per_cell):
      rng = _rng("count-letters", length, i)
      text = (rng.choice(_WORDS) if length == 1 else
              " ".join(rng.choice(_PHRASE_WORDS) for _ in range(length)))
      present = sorted({c for c in text if c.isalpha()})
      letter = rng.choice(present) if i % 5 else rng.choice("zqxjv")  # some zero counts
      gold = text.count(letter)
      shown = i % 2 == 0
      q = f"How many times does the letter \"{letter}\" appear in \"{text}\"?"
      opts = (_num_options(rng, gold, ("count-letters", length, i), steps=(1, 2, 3))
              if shown else [])
      items.append(_item("gen-count", "count", "counting", "letters", i, q, opts, gold,
                         "number", {"length": length, "options_shown": shown},
                         {"text": text, "letter": letter}))
  for mentions in (3, 6, 10):
    for i in range(n_per_cell):
      rng = _rng("count-objects", mentions, i)
      target = rng.choice(sorted(_CATEGORIES))
      others = [c for c in _CATEGORIES if c != target]
      parts, gold = [], 0
      used = set()
      for _ in range(mentions):
        cat = target if rng.random() < 0.55 else rng.choice(others)
        name = rng.choice([w for w in _CATEGORIES[cat] if w not in used] or _CATEGORIES[cat])
        if name in used:
          continue
        used.add(name)
        k = rng.choice([1, 1, 1, 2, 3, 4, 5]) if mentions > 3 else rng.choice([1, 1, 2])
        parts.append(_count_phrase(k, name))
        if cat == target:
          gold += k
      if len(parts) < 2:
        continue
      listing = ", ".join(parts[:-1]) + f" and {parts[-1]}"
      shown = i % 2 == 0
      q = f"I have {listing}. How many {target} do I have?"
      opts = (_num_options(rng, gold, ("count-objects", mentions, i), steps=(1, 2, 3, 4))
              if shown else [])
      items.append(_item("gen-count", "count", "counting", "objects", i, q, opts, gold,
                         "number", {"mentions": mentions, "options_shown": shown},
                         {"parts": parts, "target": target}))
  return items


# -- sorting and ranking ------------------------------------------------------------

_NAMES = ("Amara", "Bongani", "Chipo", "Dalia", "Emeka", "Farah", "Gideon", "Hana", "Ines",
          "Jabu", "Kofi", "Lerato", "Musa", "Nia", "Omar", "Panashe", "Rudo", "Sipho",
          "Tariq", "Uzma", "Vusi", "Wanjiru", "Yaw", "Zanele")
_ADJ = (("taller", "tallest"), ("older", "oldest"), ("faster", "fastest"),
        ("heavier", "heaviest"))
_SORT_WORDS = ("apple", "anchor", "basket", "beacon", "candle", "canyon", "dragon", "debate",
               "ember", "engine", "falcon", "fabric", "garden", "gadget", "harbor", "hammer",
               "island", "insect", "jungle", "jacket", "kettle", "kernel", "lantern", "ladder")


def sorting(n_per_cell: int = 40) -> list[Item]:
  """k-th element of a sorted number list, alphabetical order, and rankings.

  Knobs: list length (3, 5, 8) and closeness (values far apart, or sharing
  leading digits); ranking: number of people (3, 4, 5) linked by pairwise
  clues given in shuffled order.
  """
  items = []
  for length in (3, 5, 8):
    for close in (False, True):
      for i in range(n_per_cell):
        rng = _rng("sort-num", length, close, i)
        if close:
          base = rng.randint(100, 900) * 10
          vals = rng.sample(range(base, base + 60), length)
        else:
          vals = rng.sample(range(1, 1000), length)
        order = "smallest" if i % 2 == 0 else "largest"
        k = rng.randint(1, length)
        ranked = sorted(vals, reverse=(order == "largest"))
        gold = ranked[k - 1]
        nth = _ordinal(k)
        q = (f"Consider the numbers {', '.join(map(str, vals))}. "
             f"Which is the {nth} {order}?")
        pool = [v for v in vals if v != gold]
        rng.shuffle(pool)
        opts = _shuffle([str(gold)] + [str(v) for v in pool[:3]], str(gold),
                        ("sort-num", length, close, i))
        items.append(_item("gen-sort", "sort", "sorting", "numbers", i, q, opts, gold,
                           "number", {"length": length, "close": close, "k": k},
                           {"values": vals, "order": order}))
  for length in (3, 5, 8):
    for i in range(n_per_cell):
      rng = _rng("sort-alpha", length, i)
      # close: many words share a first letter, so the second letter decides
      words = rng.sample(_SORT_WORDS, length)
      k = rng.randint(1, length)
      gold = sorted(words)[k - 1]
      q = f"In alphabetical order, which word comes {_ordinal(k)}: {', '.join(words)}?"
      pool = [w for w in words if w != gold]
      rng.shuffle(pool)
      opts = _shuffle([gold] + pool[:3], gold, ("sort-alpha", length, i))
      items.append(_item("gen-sort", "sort", "sorting", "alphabetical", i, q, opts, gold,
                         "text", {"length": length, "k": k}, {"words": words}))
  for people in (3, 4, 5):
    for i in range(n_per_cell):
      rng = _rng("rank", people, i)
      names = rng.sample(_NAMES, people)  # names[0] is the top of the true order
      comp, sup = rng.choice(_ADJ)
      clues = [f"{names[j]} is {comp} than {names[j + 1]}." for j in range(people - 1)]
      rng.shuffle(clues)
      ask_top = i % 2 == 0
      k = rng.randint(1, people)
      gold = names[k - 1]
      if ask_top:
        ask = f"Who is the {_ordinal(k) + ' ' if k > 1 else ''}{sup}?"
      else:
        rev = people - k + 1
        least = {"tallest": "shortest", "oldest": "youngest", "fastest": "slowest",
                 "heaviest": "lightest"}[sup]
        ask = f"Who is the {_ordinal(rev) + ' ' if rev > 1 else ''}{least}?"
      q = " ".join(clues) + " " + ask
      opts = _shuffle(list(names), gold, ("rank", people, i)) if people <= 6 else []
      items.append(_item("gen-sort", "sort", "sorting", "ranking", i, q, opts, gold, "text",
                         {"people": people, "k": k}, {"order": names, "comparative": comp}))
  return items


def _ordinal(k: int) -> str:
  return {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth",
          7: "seventh", 8: "eighth"}[k]


# -- unit conversion ----------------------------------------------------------------

# (unit, factor to base, dimension)
_UNITS = {
    "time": [("seconds", 1), ("minutes", 60), ("hours", 3600), ("days", 86400)],
    "length": [("millimetres", 1), ("centimetres", 10), ("metres", 1000),
               ("kilometres", 1_000_000)],
    "mass": [("milligrams", 1), ("grams", 1000), ("kilograms", 1_000_000)],
    "volume": [("millilitres", 1), ("litres", 1000)],
}


def units(n_per_cell: int = 40) -> list[Item]:
  """Convert between units, or compare two quantities in different units.

  Knobs: hops (1 = adjacent units, 2-3 = units further apart), decimals (whole
  numbers or a half/quarter), and for compare items the gap (tiny or large).
  """
  items = []
  for hops in (1, 2, 3):
    for decimals in (False, True):
      for i in range(n_per_cell):
        rng = _rng("units", hops, decimals, i)
        dims = [d for d, us in _UNITS.items() if len(us) > hops]
        dim = rng.choice(dims)
        us = _UNITS[dim]
        lo = rng.randrange(len(us) - hops)
        small, big = us[lo], us[lo + hops]
        ratio = big[1] // small[1]
        down = rng.random() < 0.6  # big -> small gives whole answers more often
        if down:
          x = rng.randint(2, 40) + (rng.choice([0.5, 0.25, 0.75]) if decimals else 0)
          gold = x * ratio
          q = f"How many {small[0]} are in {_fmt(float(x)) if decimals else x} {big[0]}?"
        else:
          y = rng.randint(2, 40) + (rng.choice([0.5, 0.25]) if decimals else 0)
          x = y * ratio
          gold = y
          q = f"How many {big[0]} are in {_fmt(float(x)) if isinstance(x, float) else x} {small[0]}?"
        gold = int(gold) if float(gold).is_integer() else float(gold)
        shown = i % 2 == 0
        kind = "int" if isinstance(gold, int) else "float"
        opts = _num_options(rng, gold, ("units", hops, decimals, i), kind=kind) if shown else []
        items.append(_item("gen-units", "units", "unit-conversion", "convert", i, q, opts,
                           _fmt(gold), "number",
                           {"hops": hops, "decimals": decimals, "options_shown": shown},
                           {"dim": dim, "from": big[0] if down else small[0],
                            "to": small[0] if down else big[0], "ratio": ratio,
                            "down": down}))
  for hops in (1, 2):
    for gap in ("tiny", "large"):
      for i in range(n_per_cell):
        rng = _rng("units-cmp", hops, gap, i)
        dim = rng.choice([d for d, us in _UNITS.items() if len(us) > hops])
        us = _UNITS[dim]
        lo = rng.randrange(len(us) - hops)
        small, big = us[lo], us[lo + hops]
        ratio = big[1] // small[1]
        a_big = rng.randint(2, 30) + rng.choice([0, 0.5])
        a_small = a_big * ratio
        delta = (max(1, int(a_small * rng.uniform(0.01, 0.04))) if gap == "tiny"
                 else max(2, int(a_small * rng.uniform(0.3, 0.6))))
        want_yes = i % 2 == 0
        b_small = int(a_small - delta) if want_yes else int(a_small + delta)
        gold = "yes" if a_small > b_small else "no"
        q = (f"Is {_fmt(float(a_big)) if a_big % 1 else int(a_big)} {big[0]} more than "
             f"{b_small} {small[0]}?")
        items.append(_item("gen-units", "units", "unit-conversion", "compare", i, q,
                           _yesno(gold, ("units-cmp", hops, gap, i)), gold, "text",
                           {"hops": hops, "gap": gap},
                           {"a": a_big, "a_unit": big[0], "b": b_small, "b_unit": small[0],
                            "ratio": ratio}))
  return items


# -- multi-step comparison ----------------------------------------------------------

_CONTAINERS = (("crates", "bottles"), ("boxes", "pencils"), ("bags", "apples"),
               ("trays", "eggs"), ("shelves", "books"))


def multicompare(n_per_cell: int = 40) -> list[Item]:
  """Compare two quantities that each take 1-3 operations to compute.

  Knobs: steps per side (1 = a product against a number, 2 = product against
  product, 3 = product plus a remainder on each side) and gap (tiny: the two
  totals differ by 1-3; large: by 30% or more).
  """
  items = []
  for steps in (1, 2, 3):
    for gap in ("tiny", "large"):
      for i in range(n_per_cell):
        rng = _rng("mcmp", steps, gap, i)
        outer, inner = rng.choice(_CONTAINERS)
        a1, a2 = rng.randint(3, 19), rng.randint(6, 29)
        a_extra = rng.randint(1, 15) if steps == 3 else 0
        total_a = a1 * a2 + a_extra
        delta = rng.randint(1, 3) if gap == "tiny" else max(5, int(total_a * rng.uniform(0.3, 0.6)))
        want_yes = i % 2 == 0
        target_b = total_a - delta if want_yes else total_a + delta
        if steps == 1:
          side_b = f"Store B has {target_b} {inner}."
          total_b = target_b
        else:
          got = _factor_near(rng, target_b, with_extra=steps == 3)
          if got is None:
            continue
          b1, b2, b_extra = got
          total_b = b1 * b2 + b_extra
          side_b = (f"Store B has {b1} {outer} of {b2} {inner}"
                    + (f" and {b_extra} loose {inner}." if b_extra else "."))
        side_a = (f"Store A has {a1} {outer} of {a2} {inner}"
                  + (f" and {a_extra} loose {inner}." if a_extra else "."))
        gold = "yes" if total_a > total_b else "no"
        if total_a == total_b:
          continue
        q = f"{side_a} {side_b} Does Store A have more {inner} than Store B?"
        items.append(_item("gen-multicompare", "compare", "comparison", "stores", i, q,
                           _yesno(gold, ("mcmp", steps, gap, i)), gold, "text",
                           {"steps": steps, "gap": gap, "diff": abs(total_a - total_b)},
                           {"total_a": total_a, "total_b": total_b}))
  return items


def _factor_near(rng, target: int, with_extra: bool):
  """b1 * b2 + extra == target exactly, with b1 in 3..19 when possible."""
  for _ in range(200):
    b1 = rng.randint(3, 19)
    extra = rng.randint(1, 15) if with_extra else 0
    rest = target - extra
    if rest > 0 and rest % b1 == 0 and rest // b1 >= 2:
      return b1, rest // b1, extra
  return None


# -- logic grids --------------------------------------------------------------------

_PETS = ("cat", "dog", "parrot", "rabbit", "turtle")
_COLOURS = ("red", "blue", "green", "yellow", "white")


def logic_grids(n_per_cell: int = 40) -> list[Item]:
  """People in numbered houses with a pet each; clues pin a unique solution.

  Knobs: people (3, 4, 5) and clue style (direct: mostly "X lives in house k";
  relational: "left of", "next to", "not" clues that need chaining). Clues are
  added until brute force over all assignments leaves exactly one solution.
  """
  items = []
  for n in (3, 4, 5):
    for style in ("direct", "relational"):
      for i in range(n_per_cell):
        rng = _rng("grid", n, style, i)
        people = rng.sample(_NAMES, n)
        pets = rng.sample(_PETS, n)
        house_of = dict(zip(people, rng.sample(range(1, n + 1), n)))
        pet_of = dict(zip(people, pets))
        clues = _grid_clues(rng, people, pets, house_of, pet_of, style)
        if clues is None:
          continue
        ask_pet = i % 2 == 0
        stated = {c[1] for c in clues if c[0] == "pet"}  # people whose pet is given
        stated |= {p for p in people for c in clues
                   if c[0] == "pethouse" and c[2] == house_of[p]}
        free = [p for p in people if p not in stated]
        if style == "relational" and not free:
          continue
        who = rng.choice(free if style == "relational" else people)
        if ask_pet:
          q_text = f"Who owns the {pet_of[who]}?"
          gold, opts = who, list(people)
        else:
          q_text = f"Which pet lives in house {house_of[who]}?"
          gold, opts = pet_of[who], list(pets)
        intro = (f"{', '.join(people[:-1])} and {people[-1]} live in houses numbered 1 to {n} "
                 f"in a row, one person per house. Each keeps a different pet: "
                 f"{', '.join(pets[:-1])} or {pets[-1]}.")
        q = intro + " " + " ".join(_clue_text(c) for c in clues) + " " + q_text
        items.append(_item("gen-logicgrid", "logic", "constraint-solving", style, i, q,
                           _shuffle(opts, gold, ("grid", n, style, i)), gold, "text",
                           {"people": n, "style": style, "clues": len(clues)},
                           {"house_of": house_of, "pet_of": pet_of,
                            "clues": [list(c) for c in clues]}))
  return items


def _grid_clues(rng, people, pets, house_of, pet_of, style):
  n = len(people)
  def candidates():
    out = []
    for p in people:
      out.append(("house", p, house_of[p]))
      out.append(("pet", p, pet_of[p]))
      for q in people:
        if p != q:
          if house_of[p] < house_of[q]:
            out.append(("left", p, q))
          if abs(house_of[p] - house_of[q]) == 1:
            out.append(("next", p, q))
      for h in range(1, n + 1):
        if h != house_of[p]:
          out.append(("nothouse", p, h))
      for pet in pets:
        if pet != pet_of[p]:
          out.append(("notpet", p, pet))
      out.append(("pethouse", pet_of[p], house_of[p]))
    return out

  def holds(c, hs, ps):
    t = c[0]
    if t == "house":
      return hs[c[1]] == c[2]
    if t == "pet":
      return ps[c[1]] == c[2]
    if t == "left":
      return hs[c[1]] < hs[c[2]]
    if t == "next":
      return abs(hs[c[1]] - hs[c[2]]) == 1
    if t == "nothouse":
      return hs[c[1]] != c[2]
    if t == "notpet":
      return ps[c[1]] != c[2]
    if t == "pethouse":
      return any(ps[p] == c[1] and hs[p] == c[2] for p in people)
    raise ValueError(t)

  worlds = [(dict(zip(people, h)), dict(zip(people, pp)))
            for h in itertools.permutations(range(1, n + 1))
            for pp in itertools.permutations(pets)]
  cands = candidates()
  direct = [c for c in cands if c[0] in ("house", "pet")]
  relational = [c for c in cands if c[0] not in ("house", "pet")]
  rng.shuffle(direct)
  rng.shuffle(relational)
  if style == "direct":
    order = direct + relational
  else:  # at most one direct clue up front, so the solver has to chain
    order = relational[: 3 * n] + direct[:1] + relational[3 * n:] + direct[1:]
  chosen = []
  alive = worlds
  for c in order:
    nxt = [w for w in alive if holds(c, *w)]
    if len(nxt) < len(alive):
      chosen.append(c)
      alive = nxt
    if len(alive) == 1:
      break
  if len(alive) != 1:
    return None
  # drop clues that are not needed, last first, keeping uniqueness
  for c in list(reversed(chosen)):
    rest = [x for x in chosen if x is not c]
    if sum(1 for w in worlds if all(holds(x, *w) for x in rest)) == 1:
      chosen = rest
  rng.shuffle(chosen)
  return chosen


def _clue_text(c) -> str:
  t = c[0]
  if t == "house":
    return f"{c[1]} lives in house {c[2]}."
  if t == "pet":
    return f"{c[1]} keeps the {c[2]}."
  if t == "left":
    return f"{c[1]} lives somewhere to the left of {c[2]}."
  if t == "next":
    return f"{c[1]} lives next door to {c[2]}."
  if t == "nothouse":
    return f"{c[1]} does not live in house {c[2]}."
  if t == "notpet":
    return f"{c[1]} does not keep the {c[2]}."
  if t == "pethouse":
    return f"The {c[1]} lives in house {c[2]}."
  raise ValueError(t)


# -- object tracking ------------------------------------------------------------------

_OBJECTS = ("ball", "key", "book", "hat", "coin", "map")


def tracking(n_per_cell: int = 40) -> list[Item]:
  """People swap objects in a chain; who holds a given object at the end?

  Knob: swaps (1, 2, 3, 5, 7) among 3-5 people. One or two swaps can be read off
  at a glance; five or more need the swaps applied in order.
  """
  items = []
  for swaps in (1, 2, 3, 5, 7):
    for i in range(n_per_cell):
      rng = _rng("track", swaps, i)
      n = 3 if swaps <= 2 else rng.choice([3, 4, 5])
      people = rng.sample(_NAMES, n)
      objects = rng.sample(_OBJECTS, n)
      holds = dict(zip(people, objects))
      lines = [f"{p} has the {o}." for p, o in holds.items()]
      steps = []
      for _ in range(swaps):
        a, b = rng.sample(people, 2)
        while steps and sorted([a, b]) == sorted(steps[-1]):  # no immediate undo
          a, b = rng.sample(people, 2)
        holds[a], holds[b] = holds[b], holds[a]
        steps.append([a, b])
        lines.append(f"Then {a} and {b} swap what they hold.")
      ask_obj = rng.choice(objects)
      gold = next(p for p, o in holds.items() if o == ask_obj)
      q = " ".join(lines) + f" Who has the {ask_obj} now?"
      items.append(_item("gen-tracking", "logic", "object-tracking", "swaps", i, q,
                         _shuffle(people, gold, ("track", swaps, i)), gold, "text",
                         {"swaps": swaps, "people": n},
                         {"start": dict(zip(people, objects)), "swaps": steps,
                          "object": ask_obj}))
  return items


# -- compare, extended from v3 -------------------------------------------------------

_FRAMES = {  # framing -> (question template, truth function)
    "more": ("Is {a} more than {b}?", lambda a, b: a > b),
    "at_least": ("Is {a} at least {b}?", lambda a, b: a >= b),
    "not_more": ("Is {a} not more than {b}?", lambda a, b: a <= b),
    "less": ("Is {a} less than {b}?", lambda a, b: a < b),
}


def compare_ext(n_per_cell: int = 40) -> list[Item]:
  """v3 compare with digits 2-9, gaps from 1 to large, and negated framings.

  Knobs: digits, gap (tiny 1-3, small, large), framing. Equal pairs are included
  for "at least" / "not more than", where they test reading the comparison.
  """
  items = []
  for digits in (2, 4, 6, 8, 9):
    for gap in ("tiny", "small", "large"):
      for frame in _FRAMES:
        for i in range(n_per_cell):
          rng = _rng("cmpx", digits, gap, frame, i)
          a = rng.randint(10 ** (digits - 1), 10 ** digits - 1)
          if gap == "tiny":
            d = rng.randint(0 if frame in ("at_least", "not_more") else 1, 3)
          elif gap == "small":
            d = rng.randint(4, max(5, 10 ** max(1, digits - 2)))
          else:
            d = rng.randint(max(5, a // 3), max(6, a - 1))
          want = i % 2 == 0  # balance yes/no
          tmpl, truth = _FRAMES[frame]
          b = a - d if rng.random() < 0.5 else a + d
          if b <= 0:
            b = a + d
          if truth(a, b) != want:
            a, b = b, a
          if truth(a, b) != want:  # equal pair under a strict framing
            continue
          gold = "yes" if want else "no"
          q = tmpl.format(a=f"{a:,}", b=f"{b:,}")
          items.append(_item("gen-compare", "compare", "comparison", frame, i, q,
                             _yesno(gold, ("cmpx", digits, gap, frame, i)), gold, "text",
                             {"digits": digits, "gap": gap, "frame": frame},
                             {"a": a, "b": b}))
  return items


# -- arith, extended from v3 -----------------------------------------------------------

def arith_ext(n_per_cell: int = 40) -> list[Item]:
  """Inventory problems with 1-5 steps; options shown for half.

  Knobs: digits (1-5) of the starting stock and steps (1-5). Each step is one of
  receive, sell, pack into boxes, or split equally, applied in order.
  """
  items = []
  for digits in (1, 2, 3, 4, 5):
    for steps in (1, 2, 3, 4, 5):
      for i in range(n_per_cell):
        rng = _rng("arithx", digits, steps, i)
        x = rng.randint(max(12, 10 ** (digits - 1)), max(40, 10 ** digits - 1))
        text = [f"A warehouse starts with {x} parts."]
        ops = []
        for _ in range(steps):
          op = rng.choice(["receive", "sell", "double", "split"])
          if op == "receive":
            k = rng.randint(2, max(9, x // 3))
            x += k
            text.append(f"It receives {k} more {'part' if k == 1 else 'parts'}.")
          elif op == "sell" and x > 2:
            k = rng.randint(1, x - 1)
            x -= k
            text.append(f"It sends out {k} {'part' if k == 1 else 'parts'}.")
          elif op == "double" and x < 10 ** 6:
            x *= 2
            text.append("Then the stock doubles.")
          else:
            divs = [d for d in (2, 3, 4, 5) if x % d == 0]
            if not divs:
              k = rng.randint(2, 9)
              x += k
              text.append(f"It receives {k} more parts.")
              op = "receive"
            else:
              d = rng.choice(divs)
              x //= d
              text.append(f"It splits the parts equally among {d} stores and keeps one share.")
          ops.append(op)
        text.append("How many parts does the warehouse have now?")
        shown = i % 2 == 0
        opts = _num_options(rng, x, ("arithx", digits, steps, i)) if shown else []
        items.append(_item("gen-arith", "arith", "multi-step-arithmetic" if steps > 1 else
                           "arithmetic", f"arith-{steps}step", i, " ".join(text), opts, x,
                           "number", {"digits": digits, "steps": steps, "options_shown": shown},
                           {"ops": ops}))
  return items


GENERATORS = {
    "gen-date": dates, "gen-count": counting, "gen-sort": sorting, "gen-units": units,
    "gen-multicompare": multicompare, "gen-logicgrid": logic_grids,
    "gen-tracking": tracking, "gen-compare": compare_ext, "gen-arith": arith_ext,
}


def all_generators(n_per_cell: int = 40) -> list[Item]:
  out = []
  for fn in GENERATORS.values():
    out += fn(n_per_cell)
  return out

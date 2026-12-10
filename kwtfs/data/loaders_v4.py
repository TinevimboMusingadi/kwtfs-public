"""Load the v4 sources (docs/data/SOURCES.md) into `schema.Item` rows.

Train loaders return pool candidates (source_split="train"). `eval_items`
returns the held-out splits and the evaluation-only sets in the same schema,
for the contamination check only; they never enter the pool.

Conventions, as in v3 (kwtfs/data/sources.py):
- when options are shown, gold is the option text, and options are shuffled
  with a seed per item so the gold letter is uniform;
- yes/no questions become the options ["yes", "no"] (shuffled);
- prompts must stay short: passages over MAX_PASSAGE_CHARS are skipped.
"""

from __future__ import annotations

import ast
import collections
import json
import re

import numpy as np

from kwtfs.data import register, schema
from kwtfs.data.schema import Item
from kwtfs.data.sources import _rng, _shuffle_options  # pylint: disable=protected-access

MAX_PASSAGE_CHARS = 1200  # same budget as v3's bev states (~400 tokens)


def _read(name: str, rel: str):
  import pandas as pd  # pylint: disable=g-import-not-at-top
  path = register.local(name, rel)
  if path.suffix == ".jsonl":
    return pd.read_json(path, lines=True, dtype=False)
  if path.suffix == ".csv":
    return pd.read_csv(path)
  return pd.read_parquet(path)


def _licence(name: str) -> str:
  s = register.SOURCES[name]
  return s.licence if s.licence not in ("none", "unknown") else s.card_terms.split(";")[0]


def _mk(name, idx, genre, skill, domain, question, options, gold, answer_type, split,
        difficulty=None, meta=None, upstream_id=None):
  opts = list(options)
  if opts and len({o.strip().lower() for o in opts}) == len(opts):
    opts = _shuffle_options(opts, gold, (name, split, idx))
  uid = upstream_id if upstream_id is not None else idx
  return Item(id=f"{name}-{split}-{uid}", source=name, licence=_licence(name), genre=genre,
              domain=domain, question=question.strip(), options=opts, gold=str(gold),
              answer_type=answer_type, difficulty=difficulty or {},
              meta={"upstream_id": str(uid), **(meta or {})}, skill=skill, lang="en",
              source_split=split)


def _yn(v) -> str:
  return "yes" if str(v).strip().lower() in ("true", "1", "yes") else "no"


def _num(x) -> str:
  f = float(str(x).replace(",", ""))
  return str(int(f)) if f.is_integer() else f"{f:.6f}".rstrip("0").rstrip(".")


def _seq(v):
  """Lists stored as numpy arrays or as their printed form."""
  if isinstance(v, np.ndarray):
    return [str(x) for x in v.tolist()]
  if isinstance(v, (list, tuple)):
    return [str(x) for x in v]
  s = str(v).strip()
  try:
    return [str(x) for x in ast.literal_eval(s)]
  except (ValueError, SyntaxError):
    return re.findall(r"'((?:[^'\\]|\\.)*)'", s)


# -- arithmetic word problems ---------------------------------------------------

def svamp(split="train"):
  rel = {"train": register.SOURCES["svamp"].train_files[0],
         "test": register.SOURCES["svamp"].eval_files[0]}[split]
  out = []
  for idx, r in enumerate(_read("svamp", rel).itertuples()):
    ops = len(re.findall(r"[-+*/]", str(r.Equation)))
    out.append(_mk("svamp", idx, "wordproblem", "arithmetic" if ops <= 1 else
                   "multi-step-arithmetic", f"svamp-{r.Type}", r.question_concat, [],
                   _num(r.Answer), "number", split, {"steps": ops},
                   {"equation": r.Equation}, upstream_id=r.ID))
  return out


def mawps(split="train"):
  s = register.SOURCES["mawps"]
  files = s.train_files if split == "train" else s.eval_files
  out = []
  for rel in files:
    for idx, r in enumerate(_read("mawps", rel).itertuples()):
      ops = len(re.findall(r"[-+*/]", str(r.expression)))
      out.append(_mk("mawps", idx, "wordproblem", "arithmetic" if ops <= 1 else
                     "multi-step-arithmetic", "mawps", r.question, [], _num(r.result_float),
                     "number", split, {"steps": ops}, {"expression": r.expression},
                     upstream_id=r.id))
  return out


_BOXED = re.compile(r"\\boxed\s*{")


def math_boxed(solution: str) -> str | None:
  """The content of the last \\boxed{...}, with nested braces."""
  starts = [m.end() for m in _BOXED.finditer(solution)]
  if not starts:
    return None
  i, depth = starts[-1], 1
  j = i
  while j < len(solution) and depth:
    depth += {"{": 1, "}": -1}.get(solution[j], 0)
    j += 1
  return solution[i:j - 1] if depth == 0 else None


def math_numeric(ans: str | None) -> str | None:
  """A plain integer or decimal answer, or None (fractions, roots, sets, ...)."""
  if ans is None:
    return None
  a = ans.strip().strip("$")
  a = re.sub(r"\\text\{\s*\}|\\!|\\,|\{,\}", "", a)
  a = a.replace("\\$", "").replace("^\\circ", "").replace("^{\\circ}", "").replace("\\%", "")
  a = re.sub(r"\\text\{[^}]*\}", "", a).strip()
  a = a.replace(",", "") if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", a) else a
  return a if re.fullmatch(r"-?\d+(\.\d+)?", a) else None


def math(split="train"):
  s = register.SOURCES["math"]
  files = s.train_files if split == "train" else s.eval_files
  out = []
  for rel in files:
    sub = rel.split("/")[0]
    for idx, r in enumerate(_read("math", rel).itertuples()):
      gold = math_numeric(math_boxed(r.solution))
      if gold is None:
        continue
      level = int(re.sub(r"\D", "", str(r.level)) or 0)
      out.append(_mk("math", f"{sub}-{idx}", "math", "competition-math", sub, r.problem, [],
                     _num(gold), "number", split, {"level": level}, {"type": r.type},
                     upstream_id=f"{sub}-{idx}"))
  return out


# -- yes/no with hidden steps; passages -------------------------------------------

def strategyqa(split="train"):
  s = register.SOURCES["strategyqa"]
  rel = s.train_files[0] if split == "train" else s.eval_files[0]
  out = []
  for idx, r in enumerate(_read("strategyqa", rel).itertuples()):
    gold = _yn(r.answer)
    out.append(_mk("strategyqa", idx, "multihop", "multi-hop", "strategyqa", r.question,
                   ["yes", "no"], gold, "text", split,
                   {"facts": len([f for f in str(getattr(r, "facts", "")).split(".") if f.strip()])},
                   upstream_id=r.qid))
  return out


def boolq(split="train"):
  s = register.SOURCES["boolq"]
  rel = s.train_files[0] if split == "train" else s.eval_files[0]
  out = []
  for idx, r in enumerate(_read("boolq", rel).itertuples()):
    if len(r.passage) > MAX_PASSAGE_CHARS:
      continue
    q = r.question.strip()
    q = q[0].upper() + q[1:] + ("" if q.endswith("?") else "?")
    out.append(_mk("boolq", idx, "reading", "lookup", "boolq",
                   f"{r.passage.strip()}\n\nQuestion: {q}", ["yes", "no"], _yn(r.answer),
                   "text", split, {"passage_chars": len(r.passage)}))
  return out


# -- commonsense anchors ------------------------------------------------------------

def piqa(split="train"):
  s = register.SOURCES["piqa"]
  rel = s.train_files[0] if split == "train" else s.eval_files[0]
  out = []
  for idx, r in enumerate(_read("piqa", rel).itertuples()):
    sols = [str(r.sol1).strip(), str(r.sol2).strip()]
    lab = str(r.label).strip()
    if lab not in ("0", "1") or not all(sols):
      continue
    out.append(_mk("piqa", idx, "commonsense", "commonsense", "physical",
                   f"Goal: {str(r.goal).strip()}\nWhich solution achieves the goal?", sols,
                   sols[int(lab)], "text", split))
  return out


def siqa(split="train"):
  s = register.SOURCES["siqa"]
  rel = s.train_files[0] if split == "train" else s.eval_files[0]
  out = []
  for idx, r in enumerate(_read("siqa", rel).itertuples()):
    opts = [str(r.answerA).strip(), str(r.answerB).strip(), str(r.answerC).strip()]
    lab = str(r.label).strip()
    if lab not in ("1", "2", "3"):
      continue
    out.append(_mk("siqa", idx, "commonsense", "commonsense", "social",
                   f"{str(r.context).strip()} {str(r.question).strip()}", opts,
                   opts[int(lab) - 1], "text", split))
  return out


def winogrande(split="train"):
  s = register.SOURCES["winogrande"]
  rel = s.train_files[0] if split == "train" else s.eval_files[0]
  out = []
  for idx, r in enumerate(_read("winogrande", rel).itertuples()):
    opts = [str(r.option1).strip(), str(r.option2).strip()]
    lab = str(r.answer).strip()
    if lab not in ("1", "2"):
      continue
    out.append(_mk("winogrande", idx, "commonsense", "coreference", "winogrande",
                   f"{str(r.sentence).strip()}\nWhich option fills the blank (_)?", opts,
                   opts[int(lab) - 1], "text", split))
  return out


def hellaswag(split="train"):
  s = register.SOURCES["hellaswag"]
  rel = s.train_files[0] if split == "train" else s.eval_files[0]
  out = []
  for idx, r in enumerate(_read("hellaswag", rel).itertuples()):
    ends = [re.sub(r"\s+", " ", e).strip() for e in _seq(r.endings)]
    lab = str(r.label).strip()
    if len(ends) != 4 or not lab.isdigit():
      continue
    ctx = re.sub(r"\[[a-z]+\]", " ", str(r.ctx))
    ctx = re.sub(r"\s+", " ", ctx).strip()
    out.append(_mk("hellaswag", idx, "commonsense", "commonsense",
                   str(r.source_id).split("~")[0],
                   f"{r.activity_label}: {ctx} ...\nWhich ending is most likely?", ends,
                   ends[int(lab)], "text", split, meta={"ind": str(r.ind)}))
  return out


def quartz(split="train"):
  s = register.SOURCES["quartz"]
  rel = s.train_files[0] if split == "train" else s.eval_files[0]
  out = []
  for idx, r in enumerate(_read("quartz", rel).itertuples()):
    texts, labels = [str(t) for t in r.choices["text"]], [str(l) for l in r.choices["label"]]
    key = str(r.answerKey).strip()
    if key not in labels:
      continue
    out.append(_mk("quartz", idx, "compare", "qualitative-relations", "quartz",
                   f"{str(r.para).strip()}\n{str(r.question).strip()}", texts,
                   texts[labels.index(key)], "text", split, upstream_id=r.id))
  return out


# -- logic and deduction ------------------------------------------------------------

def logiqa(split="train"):
  s = register.SOURCES["logiqa"]
  files = s.train_files if split == "train" else s.eval_files
  out = []
  for rel in files:
    for idx, r in enumerate(_read("logiqa", rel).itertuples()):
      opts = [o.strip() for o in _seq(r.options)]
      k = int(r.correct_option)
      if len(opts) != 4 or len(r.context) > MAX_PASSAGE_CHARS:
        continue
      out.append(_mk("logiqa", f"{rel.split('/')[1]}-{idx}", "logic", "deduction", "logiqa",
                     f"{str(r.context).strip()}\n{str(r.query).strip()}", opts, opts[k], "text",
                     split, {"context_chars": len(r.context)},
                     upstream_id=f"{rel.split('/')[1]}-{idx}"))
  return out


def proofwriter(split="train", sample: bool = True):
  """One question per theory (as bev takes one per state), picked uniformly among
  that theory's questions, so a theory is never repeated; QDep (proof depth) is
  the difficulty knob. With sample=False every row is kept (eval side)."""
  s = register.SOURCES["proofwriter"]
  rel = s.train_files[0] if split == "train" else s.eval_files[0]
  df = _read("proofwriter", rel)
  df = df[df.theory.str.len() <= MAX_PASSAGE_CHARS]
  rows = []
  for _, grp in df.groupby("theory", sort=False):  # pick uniformly among a theory's questions
    rows.append(grp.iloc[_rng("pw", grp.id.iloc[0], split).randrange(len(grp))])
    if not sample:  # the eval side keeps every question, so no test theory is missed
      rows[-1:] = [g for _, g in grp.iterrows()]
  out = []
  for r in rows:
    owa = "OWA" in r.id
    opts = ["True", "False", "Unknown"] if owa else ["True", "False"]
    if r.answer not in opts:
      continue
    out.append(_mk("proofwriter", r.id, "logic", "rule-application" if int(r.QDep) <= 1 else
                   "deduction", f"proofwriter-{'owa' if owa else 'cwa'}",
                   f"{r.theory.strip()}\nBased only on these statements, is the following "
                   f"true, false{', or unknown' if owa else ''}? {r.question.strip()}",
                   opts, r.answer, "text", split,
                   {"qdep": int(r.QDep), "maxd": int(r.maxD), "facts": int(r.NFact),
                    "rules": int(r.NRule)}, {"config": r.config}, upstream_id=r.id))
  return out


def folio(split="train"):
  s = register.SOURCES["folio"]
  rel = s.train_files[0] if split == "train" else s.eval_files[0]
  out = []
  for idx, r in enumerate(_read("folio", rel).itertuples()):
    lab = {"True": "True", "False": "False", "Uncertain": "Unknown"}.get(str(r.label))
    if lab is None:
      continue
    out.append(_mk("folio", idx, "logic", "deduction", "folio",
                   f"{str(r.premises).strip()}\nBased only on these premises, is the following "
                   f"true, false, or unknown? {str(r.conclusion).strip()}",
                   ["True", "False", "Unknown"], lab, "text", split,
                   {"premises": str(r.premises).count("\n") + 1},
                   {"story_id": str(r.story_id)}, upstream_id=r.example_id))
  return out


# -- science and quantitative sense (data plan 4.2) -----------------------------------

def sciq(split="train"):
  """Question only: the support paragraph is left out (it usually states the answer)."""
  s = register.SOURCES["sciq"]
  rel = s.train_files[0] if split == "train" else s.eval_files[0]
  out = []
  for idx, r in enumerate(_read("sciq", rel).itertuples()):
    opts = [str(x).strip() for x in (r.correct_answer, r.distractor1, r.distractor2,
                                     r.distractor3)]
    out.append(_mk("sciq", idx, "knowledge", "recall", "sciq", str(r.question), opts,
                   opts[0], "text", split))
  return out


def numglue(split="train"):
  s = register.SOURCES["numglue"]
  files = s.train_files if split == "train" else [f for f in s.eval_files if "test" in f]
  out = []
  for rel in files:
    t = int(rel.split("/")[1].split("_")[1])
    for idx, r in enumerate(_read("numglue", rel).itertuples()):
      q = re.sub(r"\s+", " ", str(r.question)).strip()
      if t == 3:
        opts = [str(r.option1).strip(), str(r.option2).strip()]
        m = re.match(r"Option (\d)", str(r.answer))
        if not m or not all(opts):
          continue
        out.append(_mk("numglue", f"t{t}-{idx}", "compare", "qualitative-relations",
                       f"numglue-type{t}", q.rstrip("?").rstrip() + "?", opts,
                       opts[int(m.group(1)) - 1], "text", split, {"type": t},
                       upstream_id=f"{r.id}"))
      else:
        try:
          gold = _num(r.answer)
        except ValueError:
          continue
        out.append(_mk("numglue", f"t{t}-{idx}", "wordproblem", "arithmetic",
                       f"numglue-type{t}", q, [], gold, "number", split, {"type": t},
                       upstream_id=f"{r.id}"))
  return out


TRAIN_LOADERS = {
    "svamp": svamp, "mawps": mawps, "math": math, "strategyqa": strategyqa, "boolq": boolq,
    "piqa": piqa, "siqa": siqa, "winogrande": winogrande, "hellaswag": hellaswag,
    "quartz": quartz, "logiqa": logiqa, "proofwriter": proofwriter, "folio": folio,
    "sciq": sciq, "numglue": numglue,
}


# -- evaluation-side text, for the contamination check only ----------------------

def _eval_rows(name):
  """(id, question text, gold) for every eval file of a source."""
  s = register.SOURCES[name]
  if name in TRAIN_LOADERS:
    items = TRAIN_LOADERS[name]("test")  # proofwriter: one row per theory; the theory
    # text carries nearly all of an item's 5-grams, so a copied theory is still caught
    return [(it.id, it.question, it.gold, it.options) for it in items]
  rows = []
  for rel in s.eval_files:
    path = register.local(name, rel)
    if not path.exists():
      continue
    df = _read(name, rel)
    tag = rel.split("/")[0]
    if name == "mmlu_pro":
      for r in df.itertuples():
        opts = _seq(r.options)
        rows.append((f"mmlu_pro-{r.question_id}", r.question, opts[int(r.answer_index)], opts))
    elif name == "bbh":
      for i, r in enumerate(df.itertuples()):
        rows.append((f"bbh-{tag}-{i}", r.input, str(r.target), []))  # options are in the input
    elif name == "gsm8k":
      for i, r in enumerate(df.itertuples()):
        rows.append((f"gsm8k-test-{i}", r.question, r.answer.split("####")[-1].strip(), []))
    elif name in ("arc", "openbookqa", "commonsenseqa"):
      qcol = "question_stem" if name == "openbookqa" else "question"
      for i, r in enumerate(df.itertuples()):
        texts = [str(t) for t in r.choices["text"]]
        labels = list(r.choices["label"])
        key = str(r.answerKey).strip()
        gold = texts[labels.index(key)] if key in labels else ""
        rows.append((f"{name}-{tag}-{getattr(r, 'id', i)}", getattr(r, qcol), gold, texts))
    elif name == "aqua_rat":
      for i, r in enumerate(df.itertuples()):
        opts = [re.sub(r"^[A-E]\)\s*", "", o).strip() for o in r.options]
        rows.append((f"aqua-{tag}-{i}", r.question, str(r.correct), opts))
  return rows


EVAL_SOURCES = ("gsm8k", "aqua_rat", "arc", "openbookqa", "commonsenseqa", "svamp", "mawps",
                "math", "strategyqa", "boolq", "piqa", "siqa", "winogrande", "hellaswag",
                "quartz", "logiqa", "proofwriter", "folio", "sciq", "numglue", "mmlu_pro", "bbh")


def dedup_text(it: Item) -> str:
  """What the dedup compares: the question plus its options (sorted, so the
  shuffle does not matter). Options matter: PIQA goals ("Goal: shovel") and bev
  headline tests repeat the same stem with different options."""
  if not it.options:
    return it.question
  return it.question + "\nOptions: " + " | ".join(sorted(it.options))


def eval_items() -> list[Item]:
  """Every evaluation-side row as an Item (split "test"), for the dedup index."""
  out = []
  for name in EVAL_SOURCES:
    for k, (uid, text, gold, opts) in enumerate(_eval_rows(name)):
      out.append(Item(id=f"EVAL:{uid}#{k}", source=f"eval:{name}", licence="", genre="knowledge",
                      domain=name, question=str(text), options=list(opts), gold=str(gold),
                      answer_type="text", split="test", source_split="test"))
  return out


def load_train(names=None) -> dict[str, list[Item]]:
  out = {}
  for name, fn in TRAIN_LOADERS.items():
    if names and name not in names:
      continue
    out[name] = fn("train")
  return out


if __name__ == "__main__":
  for name, items in load_train().items():
    bad = collections.Counter(p.split(" ")[0] for it in items for p in schema.problems_v4(it))
    print(f"{name:12s} {len(items):7d} bad={dict(bad)}")
    if items:
      print("   ", json.dumps(items[0].question[:160]), "->", items[0].gold, items[0].options)

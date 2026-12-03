"""v4 source register: what each Hugging Face source is, how it may be used, and fetching.

    python -m kwtfs.data.register --fetch            # download every file, write the register
    python -m kwtfs.data.register --fetch --only svamp boolq

Files are fetched from the default branch (or ``refs/convert/parquet`` for
script-only repos) and saved under ``data/kwtfs/raw/<name>/<path>``
(gitignored). ``revision`` records the Hub commit seen when the source was
checked (2026-12-03); the sha256 of every file is what pins the data, so a
later upstream change shows up as a hash mismatch. Set HF_HUB_DISABLE_XET=1
where the Xet transfer hosts are not reachable. The hashes and the
download date are written to ``data/kwtfs/raw/REGISTER.json`` and copied into
``docs/data/SOURCES.md``.

Roles:
- ``train``: the train split enters the v4 pool (test splits are only used for
  the contamination check);
- ``eval``: never trained on; loaded only so the dedup can drop pool items
  that are near-copies of an evaluation item;
- ``rejected``: kept here so the decision and its reason are on record.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "kwtfs" / "raw"
TOKEN_ENV = ("hf_general_read", "HF_TOKEN")  # read-only token; never printed


@dataclasses.dataclass(frozen=True)
class Source:
  name: str
  hf_id: str
  role: str  # train | eval | rejected
  config: str
  revision: str  # Hub commit checked on 2026-12-03
  licence: str  # Hub tag, or "none" when the card has no tag
  card_terms: str  # what the card text says
  redistribution: str  # "text" | "ids-only" | "no"
  train_files: tuple[str, ...] = ()
  eval_files: tuple[str, ...] = ()  # held-out splits, for the contamination check only
  file_revision: str = ""  # e.g. refs/convert/parquet when the repo is script-only
  stresses: str = ""  # mode(s) the source should stress
  reason: str = ""
  raw_dir: str = ""  # folder under RAW, when it differs from name (v3 layout)

  @property
  def dir(self) -> str:
    return self.raw_dir or self.name


_PQ = "refs/convert/parquet"

SOURCES: dict[str, Source] = {s.name: s for s in [
    # -- kept from v3 (same loaders as kwtfs.data.sources) -------------------
    Source("bev-decision", "avbiswas/bev-decision", "train", "default", "11ed9b5b87",
           "unknown", "no licence asserted; mixed upstream sources", "ids-only",
           ("data/train.parquet",), stresses="jev",
           reason="v3 continuity; JEV-native decisions over 18 domains"),
    Source("gsm8k", "openai/gsm8k", "train", "main", "740312add8", "mit", "MIT", "text",
           ("main/train-00000-of-00001.parquet",), ("main/test-00000-of-00001.parquet",),
           stresses="cot", reason="v3 continuity; multi-step arithmetic where cot wins"),
    Source("aqua_rat", "deepmind/aqua_rat", "train", "raw", "33301c6a05", "apache-2.0",
           "Apache-2.0", "text", ("raw/train-00000-of-00001.parquet",),
           ("raw/test-00000-of-00001.parquet", "raw/validation-00000-of-00001.parquet"),
           stresses="cot vs jev", reason="v3 continuity; algebra with 5 options"),
    Source("arc", "allenai/ai2_arc", "train", "ARC-Easy,ARC-Challenge", "210d026faf",
           "cc-by-sa-4.0", "CC-BY-SA-4.0; AI2 page asks not to redistribute outside AI2",
           "ids-only", ("ARC-Easy/train-00000-of-00001.parquet",
                        "ARC-Challenge/train-00000-of-00001.parquet"),
           ("ARC-Easy/test-00000-of-00001.parquet", "ARC-Challenge/test-00000-of-00001.parquet"),
           stresses="jev", reason="v3 continuity; science recall", raw_dir="ai2_arc"),
    Source("openbookqa", "allenai/openbookqa", "train", "main", "388097ea77", "unknown",
           "no terms on the card", "ids-only", ("main/train-00000-of-00001.parquet",),
           ("main/test-00000-of-00001.parquet",), stresses="jev",
           reason="v3 continuity; science recall with one hidden fact"),
    Source("commonsenseqa", "tau/commonsense_qa", "train", "default", "94630fe30d", "mit",
           "MIT", "text", ("data/train-00000-of-00001.parquet",),
           ("data/validation-00000-of-00001.parquet",), stresses="jev",
           reason="v3 continuity; the test split has no labels, so validation is the eval side",
           raw_dir="commonsense_qa"),
    # -- new in v4 -----------------------------------------------------------
    Source("svamp", "ChilleD/SVAMP", "train", "default", "5e0bf1e5e7", "mit", "MIT", "text",
           ("data/train-00000-of-00001.parquet",), ("data/test-00000-of-00001.parquet",),
           stresses="direct vs cot",
           reason="one- and two-step word problems with distractor facts; small models "
                  "need cot, large ones answer directly, so labels flip across sizes"),
    Source("mawps", "MU-NLPC/Calc-mawps", "train", "default", "38c10053ef", "mit",
           "MIT, consistent with the original source", "text",
           ("data/train-00000-of-00001-4bb1451333aad61c.parquet",),
           ("data/test-00000-of-00001-5a59f3fc4b0d9c98.parquet",
            "data/validation-00000-of-00001-2ce28573971ca59f.parquet"),
           stresses="direct vs cot",
           reason="elementary word problems, mostly 1-2 operations; the default config is "
                  "already cleaned of overlap with the other Calc-X test sets"),
    Source("math", "EleutherAI/hendrycks_math", "train",
           "algebra,counting_and_probability,geometry,intermediate_algebra,number_theory,"
           "prealgebra,precalculus", "21a5633873", "mit", "MIT", "text",
           tuple(f"{c}/train-00000-of-00001.parquet" for c in (
               "algebra", "counting_and_probability", "geometry", "intermediate_algebra",
               "number_theory", "prealgebra", "precalculus")),
           tuple(f"{c}/test-00000-of-00001.parquet" for c in (
               "algebra", "counting_and_probability", "geometry", "intermediate_algebra",
               "number_theory", "prealgebra", "precalculus")),
           stresses="cot",
           reason="competition maths; numeric-answer subset only, so grading stays exact; "
                  "levels 1-5 give a difficulty knob; cot should win even at 8B on levels 3-5"),
    Source("strategyqa", "ChilleD/StrategyQA", "train", "default", "705562638f", "mit",
           "MIT", "text", ("data/train-00000-of-00001-506370352f622815.parquet",),
           ("data/test-00000-of-00001-bae602f3ee37f4ca.parquet",), stresses="jev vs cot",
           reason="yes/no questions that hide 2-4 reasoning steps (trap items); "
                  "held out whole as v4 OOD"),
    Source("boolq", "google/boolq", "train", "default", "35b264d036", "cc-by-sa-3.0",
           "CC-BY-SA-3.0", "text", ("data/train-00000-of-00001.parquet",),
           ("data/validation-00000-of-00001.parquet",), stresses="jev / direct",
           reason="yes/no lookup in a short passage; the answer is usually stated, so a "
                  "fast mode should win; some items need inference"),
    Source("piqa", "ybisk/piqa", "train", "plain_text", "2e8ac2dffd", "unknown",
           "Unknown on the card", "ids-only", ("plain_text/train/0000.parquet",),
           ("plain_text/validation/0000.parquet",), file_revision=_PQ, stresses="jev",
           reason="physical common sense, two options; a fast-mode anchor"),
    Source("siqa", "allenai/social_i_qa", "train", "default", "8835ceb914", "none",
           "CC-BY-4.0 in the card text (no Hub tag)", "ids-only",
           ("default/train/0000.parquet",), ("default/validation/0000.parquet",),
           file_revision=_PQ, stresses="jev",
           reason="social common sense, three options; a fast-mode anchor"),
    Source("winogrande", "allenai/winogrande", "train", "winogrande_xl", "01e74176c6", "none",
           "no licence on the card", "ids-only",
           ("winogrande_xl/train-00000-of-00001.parquet",),
           ("winogrande_xl/validation-00000-of-00001.parquet",), stresses="jev",
           reason="pronoun / blank resolution, two options; adversarially filtered, so "
                  "small models sit near chance while 8B does not: a size-boundary source"),
    Source("hellaswag", "Rowan/hellaswag", "train", "default", "218ec52e09", "none",
           "MIT (card text links the upstream licence)", "text",
           ("data/train-00000-of-00001.parquet",), ("data/validation-00000-of-00001.parquet",),
           stresses="jev", reason="sentence completion, four options; a fast-mode anchor"),
    Source("logiqa", "lucasmccabe/logiqa", "train", "default", "3c19b0488d", "none",
           "no licence on the card", "ids-only", ("default/train/0000.parquet",),
           ("default/test/0000.parquet", "default/validation/0000.parquet"),
           file_revision=_PQ, stresses="cot vs jev",
           reason="civil-service logic questions, four options; the answer is an option "
                  "but reaching it takes reasoning"),
    Source("proofwriter", "tasksource/proofwriter", "train", "default", "ee4d22d49b", "none",
           "no tag; upstream AllenAI release is CC-BY-4.0", "ids-only",
           ("data/train-00000-of-00002-6176cf3d78f48858.parquet",),
           ("data/test-00000-of-00001-3e27b013c60e12d8.parquet",), stresses="jev vs cot",
           reason="rule-based deduction with a proof-depth knob (0-5): depth 0 is a "
                  "lookup, depth 3-5 needs chaining"),
    Source("folio", "tasksource/folio", "train", "default", "04c740613c", "cc",
           "\"cc\" tag; upstream FOLIO is CC-BY-SA-4.0", "ids-only",
           ("folio_v2_train.jsonl",), ("folio_v2_validation.jsonl",), stresses="cot",
           reason="expert-written first-order logic stories; hard for every size"),
    Source("quartz", "allenai/quartz", "train", "default", "28c1dbb56c", "cc-by-4.0",
           "CC-BY-4.0", "text", ("data/train-00000-of-00001.parquet",),
           ("data/test-00000-of-00001.parquet", "data/validation-00000-of-00001.parquet"),
           stresses="jev vs cot",
           reason="qualitative relations (more X means more Y), two options; a "
                  "comparison genre that is not 99% jev"),
    Source("sciq", "allenai/sciq", "train", "default", "2c94ad3e1a", "cc-by-nc-3.0",
           "CC-BY-NC-3.0 (non-commercial; research use allowed)", "ids-only",
           ("data/train-00000-of-00001.parquet",),
           ("data/test-00000-of-00001.parquet", "data/validation-00000-of-00001.parquet"),
           stresses="jev / direct",
           reason="science questions beyond ARC (data plan 4.2); non-commercial, so ids and "
                  "scripts only, and it must be dropped if the release needs commercial terms"),
    Source("numglue", "tasksource/num-glue", "train", "type_1,type_3,type_4", "6620bbec2b",
           "apache-2.0", "Apache-2.0 tag; NumGLUE pools several upstream sets", "ids-only",
           tuple(f"data/type_{t}/train.parquet" for t in (1, 3, 4)),
           tuple(f"data/type_{t}/{s}.parquet" for t in (1, 3, 4) for s in ("test", "validation")),
           stresses="direct vs cot",
           reason="short quantitative questions (data plan 4.2): type 1 commonsense "
                  "arithmetic, type 3 quantitative comparison with options, type 4 fill in "
                  "the blank. Types 2 and 5-8 are left out: 5-6 are long DROP passages, 7 is "
                  "NLI, 8 repeats MAWPS/ASDiv. Ids only: the tag is Apache-2.0 but the "
                  "upstream parts carry their own licences"),
    # -- evaluation only: never trained on ----------------------------------
    Source("mmlu_pro", "TIGER-Lab/MMLU-Pro", "eval", "default", "b189ec765a", "mit", "MIT",
           "text", (), ("data/test-00000-of-00001.parquet",), stresses="(eval)",
           reason="no train split; evaluation only"),
    Source("bbh", "lukaemon/bbh", "eval", "27 tasks", "982bb89fd7", "none",
           "no licence on the card (BIG-bench is Apache-2.0)", "ids-only", (),
           tuple(f"{t}/test-00000-of-00001.parquet" for t in (
               "boolean_expressions", "causal_judgement", "date_understanding",
               "disambiguation_qa", "dyck_languages", "formal_fallacies", "geometric_shapes",
               "hyperbaton", "logical_deduction_five_objects",
               "logical_deduction_seven_objects", "logical_deduction_three_objects",
               "movie_recommendation", "multistep_arithmetic_two", "navigate",
               "object_counting", "penguins_in_a_table", "reasoning_about_colored_objects",
               "ruin_names", "salient_translation_error_detection", "snarks",
               "sports_understanding", "temporal_sequences",
               "tracking_shuffled_objects_five_objects",
               "tracking_shuffled_objects_seven_objects",
               "tracking_shuffled_objects_three_objects", "web_of_lies", "word_sorting")),
           stresses="(eval)",
           reason="no train split; evaluation only. Its date, counting, sorting and "
                  "deduction tasks are the nearest neighbours of our new generators"),
    Source("gpqa", "Idavidrein/gpqa", "eval", "gpqa_main", "83022cefff", "cc-by-4.0",
           "CC-BY-4.0; gated, the card asks that examples not be revealed online", "no",
           (), ("gpqa_main.csv",), stresses="(eval)",
           reason="gated; evaluation only, never redistributed. The read token has not been "
                  "granted access, so GPQA is not yet in the contamination check"),
    # -- considered and rejected --------------------------------------------
    Source("asdiv", "EleutherAI/asdiv", "rejected", "asdiv", "8f95807222", "cc-by-nc-4.0",
           "CC-BY-NC-4.0", "no", stresses="direct vs cot",
           reason="no train split (validation only) and a non-commercial licence; SVAMP "
                  "and MAWPS cover the genre"),
    Source("race", "ehovy/race", "rejected", "all", "2fec9fd81f", "other",
           "non-commercial research only; forbids reproducing any part of the contexts",
           "no", stresses="direct / jev",
           reason="restrictive terms, and most passages are far over the 448-token prompt "
                  "budget; BoolQ covers short-passage lookup"),
    Source("strategyqa-wics", "wics/strategy-qa", "rejected", "strategyQA", "f4d03d5ee3",
           "other", "script-only", "no", reason="test split only; ChilleD/StrategyQA has train"),
    Source("math-nlile", "nlile/hendrycks-MATH-benchmark", "rejected", "default",
           "465bcdb36f", "none", "no licence", "no",
           reason="untagged mirror; EleutherAI/hendrycks_math is tagged MIT"),
    Source("folio-yale", "yale-nlp/FOLIO", "rejected", "default", "4c1f14bf39", "mit",
           "gated (auto-accept)", "no",
           reason="gated copy; the ungated tasksource mirror holds the same v2 files"),
    Source("ruletaker", "tasksource/ruletaker", "rejected", "default", "a3e0880bae",
           "apache-2.0", "Apache-2.0", "text", stresses="jev vs cot",
           reason="same family as ProofWriter, which supersedes it and has the depth knob"),
    Source("math_dataset", "deepmind/math_dataset", "rejected", "many", "3ed8be297f", "none",
           "no tag (Apache-2.0 upstream); loading script", "no",
           reason="script-based and untagged; our generators cover the same skills with "
                  "exact, controllable difficulty"),
    Source("bigbench", "tasksource/bigbench", "rejected", "many", "b8ee346935", "apache-2.0",
           "Apache-2.0", "text",
           reason="BBH is drawn from BIG-bench; training on it would contaminate BBH"),
    Source("theoremqa", "TIGER-Lab/TheoremQA", "rejected", "default", "a340b17829", "mit",
           "MIT", "text", reason="test split only"),
    Source("prontoqa", "renma/ProntoQA", "rejected", "default", "6f3e03863c", "mit", "MIT",
           "text", reason="dev file only (500 items); ProofWriter covers the skill"),
]}


def _token() -> str | None:
  for name in TOKEN_ENV:
    if os.environ.get(name):
      return os.environ[name]
  return None


def sha256_file(path: pathlib.Path) -> str:
  h = hashlib.sha256()
  with open(path, "rb") as fh:
    for chunk in iter(lambda: fh.read(1 << 20), b""):
      h.update(chunk)
  return h.hexdigest()


def local(name: str, rel: str) -> pathlib.Path:
  return RAW / SOURCES[name].dir / rel


def fetch(names=None, include_eval: bool = True) -> dict:
  """Download pinned files and return {name: {file: sha256}} plus the date."""
  from huggingface_hub import hf_hub_download  # pylint: disable=g-import-not-at-top
  reg_path = RAW / "REGISTER.json"
  reg = json.loads(reg_path.read_text()) if reg_path.exists() else {}
  today = datetime.date.today().isoformat()
  for s in SOURCES.values():
    if s.role == "rejected" or (names and s.name not in names):
      continue
    files = list(s.train_files) + (list(s.eval_files) if include_eval else [])
    entry = reg.setdefault(s.name, {"hf_id": s.hf_id, "files": {}})
    for rel in files:
      dest = local(s.name, rel)
      if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
          got = hf_hub_download(s.hf_id, rel, repo_type="dataset",
                                revision=s.file_revision or None, token=_token(),
                                local_dir=str(RAW / s.dir))
        except Exception as e:  # pylint: disable=broad-except
          print(f"{s.name}: could not fetch {rel}: {type(e).__name__}")
          continue
        if pathlib.Path(got) != dest:
          pathlib.Path(got).replace(dest)
        entry["files"][rel] = {"sha256": sha256_file(dest), "date": today}
      elif rel not in entry["files"]:
        entry["files"][rel] = {"sha256": sha256_file(dest), "date": today}
    print(f"{s.name:14s} {len(entry['files'])} files")
  reg_path.parent.mkdir(parents=True, exist_ok=True)
  reg_path.write_text(json.dumps(reg, indent=1, sort_keys=True))
  return reg


def content_hash(name: str, reg: dict) -> str:
  """One hash per source: sha256 over its sorted (file, file-sha256) pairs."""
  files = reg.get(name, {}).get("files", {})
  key = json.dumps(sorted((k, v["sha256"]) for k, v in files.items()))
  return hashlib.sha256(key.encode()).hexdigest()[:16]


def markdown_table(reg: dict) -> str:
  """The v4 register table for docs/data/SOURCES.md, generated from SOURCES + REGISTER.json."""
  rows = ["| role | name | HF id | config | split(s) used | licence (Hub tag) | card terms | "
          "redistribution | downloaded | content hash | stresses | decision and reason |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
  for s in SOURCES.values():
    files = reg.get(s.name, {}).get("files", {})
    dates = sorted({v["date"] for v in files.values()})
    split = ("train" if s.train_files else "") + (
        (" (+ held-out splits for the contamination check)" if s.train_files else
         "evaluation splits only") if s.eval_files else "")
    rows.append("| " + " | ".join([
        s.role, s.name, f"`{s.hf_id}`", s.config.replace(",", ", "), split or "-",
        s.licence, s.card_terms, s.redistribution, ", ".join(dates) or "-",
        f"`{content_hash(s.name, reg)}`" if files else "-", s.stresses or "-",
        s.reason]) + " |")
  return "\n".join(rows)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--fetch", action="store_true")
  ap.add_argument("--table", action="store_true", help="print the SOURCES.md register table")
  ap.add_argument("--only", nargs="*")
  args = ap.parse_args()
  if args.table:
    reg_path = RAW / "REGISTER.json"
    print(markdown_table(json.loads(reg_path.read_text()) if reg_path.exists() else {}))
    return
  if args.fetch:
    reg = fetch(args.only)
    for name in reg:
      print(f"{name:14s} {content_hash(name, reg)}")
  else:
    for s in SOURCES.values():
      print(f"{s.role:8s} {s.name:16s} {s.hf_id:32s} {s.licence:14s} {s.redistribution}")


if __name__ == "__main__":
  main()

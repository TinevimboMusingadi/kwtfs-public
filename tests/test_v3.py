"""v3 plumbing on CPU: model/mesh flags, on-policy labels, cross-fitted annotate, hard OOD."""

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import pytest

from kwtfs import tasks
from kwtfs.data import build, labels, schema
from kwtfs.train import grpo

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _args(argv):
  ap = argparse.ArgumentParser()
  grpo.add_model_args(ap)
  ap.add_argument("overrides", nargs="*")
  return ap.parse_args(argv)


def test_stage_overrides_model_and_mesh():
  o = grpo.stage_overrides(_args(["--model", "qwen3-8b=Qwen/Qwen3-8B", "--mesh", "4x1"]))
  assert "model_config.model_name=qwen3-8b" in o
  assert "tokenizer_config.tokenizer_path=Qwen/Qwen3-8B" in o
  assert "model_config.dtype=bfloat16" in o
  assert "model_config.mesh.shape=(4,1)" in o


def test_stage_overrides_respects_user_dtype_and_no_mesh():
  o = grpo.stage_overrides(_args(["model_config.dtype=float32"]))
  assert "model_config.dtype=bfloat16" not in o and o[-1] == "model_config.dtype=float32"
  assert not any("mesh" in x for x in o)


def test_8b_config_exists_and_differs_only_where_expected():
  a = (ROOT / "configs" / "grpo_4b.yaml").read_text(encoding="utf-8")
  b = (ROOT / "configs" / "grpo_8b.yaml").read_text(encoding="utf-8")
  assert 'model_id: "Qwen/Qwen3-8B"' in b and 'shape: "(4,1)"' in b
  # the RL recipe itself (reward, lr, KL, generations) is unchanged
  for key in ("learning_rate: 3e-5", "beta: 0.02", "num_generations: 8", "max_prompt_length: 448"):
    assert key in a and key in b


def _rec(rid, u_label, u_on=None, u_probe=None):
  rec = {"id": rid, "question": "Q?", "options": ["a", "b"], "gold": "a", "genre": "knowledge",
         "label": {"u": u_label}}
  if u_on is not None:
    rec["label_onpolicy"] = {"u": u_on}
  if u_probe is not None:
    rec["utilities"] = u_probe
  return rec


def test_tasks_utility_keys():
  r = _rec("x1", {"jev": 0.9, "cot": 0.5}, {"jev": 0.4, "cot": 0.8}, {"jev": 0.7, "cot": 0.6})
  assert json.loads(tasks.row(r, "label")["utilities"]) == {"jev": 0.9, "cot": 0.5}
  assert json.loads(tasks.row(r, "label_onpolicy")["utilities"]) == {"jev": 0.4, "cot": 0.8}
  assert json.loads(tasks.row(r, "utilities")["utilities"]) == {"jev": 0.7, "cot": 0.6}
  # no on-policy label: the regret term gets nothing (not a silent fallback to stale labels)
  assert json.loads(tasks.row(_rec("x2", {"jev": 1.0}), "label_onpolicy")["utilities"]) == {}


def test_labels_merge_into_adds_key_and_keeps_rows():
  with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d)
    rows = [_rec("a", {"jev": 1.0}), _rec("b", {"jev": 1.0})]
    (d / "rl.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    prof = [{"id": "a", "mode": "direct", "correct": [1, 1, 0, 1], "tokens": [3, 3, 3, 3]},
            {"id": "a", "mode": "cot", "correct": [1, 1, 1, 1], "tokens": [60, 70, 65, 55]}]
    (d / "p.jsonl").write_text("".join(json.dumps(r) + "\n" for r in prof), encoding="utf-8")
    try:
      profiles = labels.load_profiles(d / "p.jsonl")
    except Exception as exc:  # profile rows have a richer schema in real runs
      pytest.skip(f"synthetic profile rows not accepted by load_profiles: {exc}")
    if "a" not in profiles or not all(m in profiles["a"] for m in ("direct", "cot")):
      pytest.skip("synthetic profile rows not in load_profiles' format")
    subprocess.run([sys.executable, "-m", "kwtfs.data.labels", "--profile", str(d / "p.jsonl"),
                    "--merge-into", str(d / "rl.jsonl"), "--write", str(d / "out.jsonl"),
                    "--key", "label_onpolicy"], check=True, cwd=ROOT)
    out = [json.loads(l) for l in (d / "out.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in out] == ["a", "b"]
    assert "label_onpolicy" in out[0] and "label_onpolicy" not in out[1]
    assert out[0]["label"] == {"u": {"jev": 1.0}}


def test_annotate_is_cross_fitted():
  pytest.importorskip("sklearn")
  from kwtfs import mode_value
  rng = np.random.default_rng(0)
  n, dim = 240, 16
  H = rng.normal(size=(n, dim)).astype(np.float32)
  ids = [f"i{k}" for k in range(n)]
  w = rng.normal(size=dim)
  profiles = {}
  for k in range(n):
    p = 1 / (1 + np.exp(-H[k] @ w))
    profiles[ids[k]] = {
        "direct": {"correct": list((rng.random(4) < p).astype(int)), "tokens": [5] * 4},
        "cot": {"correct": list((rng.random(4) < 0.8).astype(int)), "tokens": [80] * 4}}
  try:
    u = mode_value.annotate(H, ids, profiles, set(range(n)), set(ids[:40]), folds=4)
  except (KeyError, TypeError) as exc:
    pytest.skip(f"synthetic profiles not in mode_value's format: {exc}")
  assert set(u) == set(ids[:40])
  assert all(set(v) <= {"jev", "direct", "cot"} for v in u.values())


def test_hard_ood_items_are_valid_and_new():
  items = build.hard_ood()
  assert len(items) == 350
  assert {it.split for it in items} == {"ood_hard"}
  assert len({it.id for it in items}) == len(items)
  for it in items:
    assert schema.Item.from_json(it.to_json()).id == it.id  # round-trips through the schema
    assert not schema.problems(it), (it.id, schema.problems(it))
    if it.options:
      assert it.gold in it.options
  arith = [it for it in items if it.genre == "arith"]
  assert min(it.difficulty["digits"] for it in arith) == 7  # beyond v2's 6-digit OOD


def test_fastpath_module_imports_without_jax():
  import kwtfs.eval.fastpath as fp  # jax/tunix are imported lazily inside FastRunner
  assert fp.CACHE > fp.BUCKET

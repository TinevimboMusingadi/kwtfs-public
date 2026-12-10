"""Semantic (paraphrase) dedup on sentence embeddings.

MinHash catches copies that share wording; this pass catches the same problem
reworded. Following the data plan (B6), a pair whose cosine is at or above
THRESHOLD is a duplicate when the review rule agrees (see duplicate_rule). Embeddings come from sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0),
run with onnxruntime on CPU (no torch needed): mean-pooled, L2-normalised.

Templated text is exempt (our generators, the v3 procedural genres, bev states
and ProofWriter theories): their items share a template by design, and differ in
the numbers, names or facts that decide the answer, which embeddings blur.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re

import numpy as np

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EXEMPT_PREFIXES = ("gen-", "proc-", "bev-decision", "proofwriter")
# Exempt inside the pool only (still checked against eval): FOLIO stories carry
# several conclusions over one premise set by design, and FOLIO is held out whole.
POOL_EXEMPT = ("folio",)
THRESHOLD = 0.85  # cosine at or above which a pair is reviewed by the rule; set on the
# 200 hand-checked pairs (docs/data/semantic_handcheck.json)
PAIR_FLOOR = 0.85  # pairs above this are kept for calibration
MAX_TOKENS = 256


def exempt(source: str) -> bool:
  return source.startswith(EXEMPT_PREFIXES)


class Embedder:

  def __init__(self, cache_dir: str | os.PathLike | None = None):
    import onnxruntime as ort  # pylint: disable=g-import-not-at-top
    from huggingface_hub import hf_hub_download  # pylint: disable=g-import-not-at-top
    from tokenizers import Tokenizer  # pylint: disable=g-import-not-at-top
    kw = dict(revision=MODEL_REV, cache_dir=cache_dir)
    self.tok = Tokenizer.from_file(hf_hub_download(MODEL, "tokenizer.json", **kw))
    self.tok.enable_truncation(MAX_TOKENS)
    self.tok.enable_padding()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = os.cpu_count() or 1
    self.sess = ort.InferenceSession(hf_hub_download(MODEL, "onnx/model.onnx", **kw), opts,
                                     providers=["CPUExecutionProvider"])
    self.inputs = {i.name for i in self.sess.get_inputs()}

  def __call__(self, texts, batch: int = 64) -> np.ndarray:
    out = []
    order = np.argsort([len(t) for t in texts])  # length-sorted batches pad less
    for s in range(0, len(texts), batch):
      idx = order[s:s + batch]
      enc = self.tok.encode_batch([texts[i] for i in idx])
      ids = np.array([e.ids for e in enc], dtype=np.int64)
      mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
      feed = {"input_ids": ids, "attention_mask": mask}
      if "token_type_ids" in self.inputs:
        feed["token_type_ids"] = np.zeros_like(ids)
      hidden = self.sess.run(None, feed)[0]
      m = mask[..., None].astype(np.float32)
      vec = (hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
      vec /= np.linalg.norm(vec, axis=1, keepdims=True)
      out.append((idx, vec.astype(np.float32)))
    res = np.zeros((len(texts), out[0][1].shape[1] if out else 384), dtype=np.float32)
    for idx, vec in out:
      res[idx] = vec
    return res


def nearest(a: np.ndarray, b: np.ndarray, same: bool = False, block: int = 2048):
  """For each row of a, the best cosine in b and its index (excluding j <= i when same)."""
  best = np.full(len(a), -1.0, dtype=np.float32)
  arg = np.full(len(a), -1, dtype=np.int64)
  for s in range(0, len(a), block):
    sims = a[s:s + block] @ b.T
    if same:  # only compare with earlier rows, so the first copy is kept
      rows = np.arange(s, min(s + block, len(a)))[:, None]
      sims = np.where(np.arange(len(b))[None, :] < rows, sims, -1.0)
    arg[s:s + block] = sims.argmax(1)
    best[s:s + block] = sims.max(1)
  return best, arg


_NUM = re.compile(r"\d+(?:[.,]\d+)*")


def numbers(text: str) -> list[str]:
  return sorted(n.replace(",", "") for n in _NUM.findall(text))


def _question_line(it) -> str:
  """The asking part of a passage item (BoolQ, QuaRTz, LogiQA, FOLIO): its last line."""
  return it.question.strip().split("\n")[-1]


def _words(text: str) -> set[str]:
  return set(re.findall(r"\w+", text.lower()))


def duplicate_rule(a, b, text=None) -> bool:
  """The data plan's review rule (B6), refined on the 200 hand-checked pairs: a pair
  above the cosine threshold is a duplicate when the gold is the same and the
  numbers are the same. For passage items, the numbers and the wording are
  compared on the question line, which must share at least 30% of its words:
  one passage often carries several different questions. The option sets need
  not match (the same science question appears with other distractors)."""
  del text
  if str(a.gold).strip().lower() != str(b.gold).strip().lower():
    return False
  if "\n" in a.question.strip() or "\n" in b.question.strip():
    qa, qb = _question_line(a), _question_line(b)
    wa, wb = _words(qa), _words(qb)
    return numbers(qa) == numbers(qb) and len(wa & wb) / max(1, len(wa | wb)) >= 0.3
  return numbers(a.question) == numbers(b.question)


class CachedEmbedder:
  """Wraps an embedder with an on-disk cache keyed by the sha1 of the text."""

  def __init__(self, embed, path: pathlib.Path):
    self.embed, self.path = embed, pathlib.Path(path)
    self.cache = {}
    if self.path.exists():
      z = np.load(self.path)
      self.cache = dict(zip(z["keys"].tolist(), z["vecs"]))

  def __call__(self, texts):
    keys = [hashlib.sha1(t.encode()).hexdigest() for t in texts]
    todo = sorted({k: t for k, t in zip(keys, texts) if k not in self.cache}.items())
    if todo:
      vecs = self.embed([t for _, t in todo])
      self.cache.update({k: v for (k, _), v in zip(todo, vecs)})
      self.path.parent.mkdir(parents=True, exist_ok=True)
      np.savez(self.path, keys=np.array(list(self.cache)), vecs=np.stack(list(self.cache.values())))
    return np.stack([self.cache[k] for k in keys]) if keys else np.zeros((0, 384), np.float32)


def paraphrase_drops(pool, reference, embed, text=lambda it: it.question,
                     threshold: float = THRESHOLD, rule=duplicate_rule,
                     pair_floor: float = PAIR_FLOOR):
  """Returns (drops, pairs, stats).

  drops: {pool id: (other id, cosine, kind)}, kind "eval" or "pool", for pairs
  with cosine >= threshold that the rule calls duplicates. pairs: every
  nearest-neighbour pair with cosine >= pair_floor (for calibration), as dicts.
  The pool is ordered by priority; an item is compared with earlier pool items
  only, so v3 items, listed first, are kept."""
  cand = [it for it in pool if not exempt(it.source)]
  ref = [it for it in reference if not exempt(it.source.replace("eval:", ""))]
  ea = embed([text(it) for it in cand])
  eb = embed([text(it) for it in ref]) if ref else np.zeros((0, ea.shape[1]), np.float32)
  drops, pairs = {}, []
  for kind, others, (best, arg) in (("eval", ref, nearest(ea, eb) if len(ref) else (None, None)),
                                    ("pool", cand, nearest(ea, ea, same=True))):
    if best is None:
      continue
    for i, it in enumerate(cand):
      j = arg[i]
      if j < 0 or best[i] < pair_floor:
        continue
      other = others[j]
      dup = rule(it, other, text)
      pairs.append({"kind": kind, "a": it.id, "b": other.id, "cosine": round(float(best[i]), 4),
                    "rule_duplicate": dup})
      if kind == "pool" and (it.source.startswith(POOL_EXEMPT)
                             or other.source.startswith(POOL_EXEMPT)):
        dup = False
        pairs[-1]["rule_duplicate"] = False
        pairs[-1]["pool_exempt"] = True
      if (best[i] >= threshold and dup and it.id not in drops
          and not (kind == "pool" and other.id in drops)):
        drops[it.id] = (other.id, float(best[i]), kind)
  return drops, pairs, {"embedded_pool": len(cand), "embedded_eval": len(ref)}


def calibration_sample(pairs, n: int = 200, seed: int = 0,
                       bands=((0.85, 0.90), (0.90, 0.93), (0.93, 0.95), (0.95, 0.97),
                              (0.97, 1.01))):
  """n pairs spread evenly over cosine bands, and the rule-positive share per band."""
  import random  # pylint: disable=g-import-not-at-top
  rng = random.Random(seed)
  per = n // len(bands)
  sample, table = [], []
  for lo, hi in bands:
    inband = [p for p in pairs if lo <= p["cosine"] < hi]
    pick = rng.sample(inband, min(per, len(inband)))
    sample += [{**p, "band": f"{lo:.2f}-{min(hi, 1.0):.2f}"} for p in pick]
    table.append({"band": f"{lo:.2f}-{min(hi, 1.0):.2f}", "pairs_in_band": len(inband),
                  "sampled": len(pick),
                  "rule_duplicate_share": round(sum(p["rule_duplicate"] for p in pick)
                                                / max(1, len(pick)), 3)})
  return sample, table

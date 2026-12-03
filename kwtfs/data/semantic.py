"""Semantic (paraphrase) dedup on sentence embeddings.

MinHash catches copies that share wording; this pass catches the same problem
reworded. Embeddings come from sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0),
run with onnxruntime on CPU (no torch needed): mean-pooled, L2-normalised.

Templated text is exempt (our generators, the v3 procedural genres, bev states
and ProofWriter theories): their items share a template by design, and differ in
the numbers, names or facts that decide the answer, which embeddings blur.
"""

from __future__ import annotations

import os
import pathlib

import numpy as np

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EXEMPT_PREFIXES = ("gen-", "proc-", "bev-decision", "proofwriter")
POOL_THRESHOLD = 0.95  # within the pool: cosine >= this and the same gold
EVAL_THRESHOLD = 0.93  # pool vs eval: cosine >= this and the same gold ...
EVAL_ANY_GOLD = 0.97  # ... or cosine >= this whatever the gold (reworded and renumbered)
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


def paraphrase_drops(pool, reference, embed, gold=lambda it: str(it.gold).strip().lower(),
                     text=lambda it: it.question, pool_threshold: float = POOL_THRESHOLD,
                     eval_threshold: float = EVAL_THRESHOLD, cache: pathlib.Path | None = None):
  """Returns ({pool id: (other id, cosine, kind)}, stats). kind is "eval" or "pool".

  The pool is assumed ordered by priority: an item is dropped for a match with
  an earlier pool item only (so v3 items, listed first, are kept)."""
  cand = [it for it in pool if not exempt(it.source)]
  ref = [it for it in reference if not exempt(it.source.replace("eval:", ""))]
  ea = embed([text(it) for it in cand])
  eb = embed([text(it) for it in ref]) if ref else np.zeros((0, ea.shape[1]), np.float32)
  drops = {}
  if len(ref):
    best, arg = nearest(ea, eb)
    for i, it in enumerate(cand):
      same = gold(ref[arg[i]]) == gold(it)
      if best[i] >= EVAL_ANY_GOLD or (same and best[i] >= eval_threshold):
        drops[it.id] = (ref[arg[i]].id, float(best[i]), "eval")
  best, arg = nearest(ea, ea, same=True)
  for i, it in enumerate(cand):
    j = arg[i]
    if it.id in drops or j < 0 or best[i] < pool_threshold:
      continue
    if cand[j].id in drops:  # its match was itself dropped; keep this one
      continue
    if gold(cand[j]) == gold(it):
      drops[it.id] = (cand[j].id, float(best[i]), "pool")
  if cache is not None:
    np.save(cache, ea)
  return drops, {"embedded_pool": len(cand), "embedded_eval": len(ref)}

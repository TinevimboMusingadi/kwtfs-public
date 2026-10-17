"""Serving-style fast path: one prefill, one KV cache, every mode continues in place.

`kwtfs.eval.evaluate.Runner` is built for batched scoring: it decodes a 16-token
header, then re-encodes prompt + tag as a *new* prompt for the chosen mode, so a
one-step decision pays a header generate call plus a second full prefill. Here,
at batch 1 (the latency setting):

  prefill(prompt)                          one forward pass, cache filled
  greedy steps until the mode tag closes   ~6-10 tokens, same cache
  jev     feed "\\n", read the option-letter logits from that step: done
  direct  keep decoding to 48 tokens       (same cache)
  cot     keep decoding to 256 tokens; a "<mode:jev>" hand-off reads the letter
          logits in place, as above

Greedy decoding, so outputs should match `Runner` except where the two
tokenisations of the tag boundary differ (checked by `parity`).
"""

from __future__ import annotations

import functools
import re
import time

import numpy as np

from kwtfs import format as fmt
from kwtfs.eval.evaluate import COT_STEPS, DIRECT_STEPS, HEAD_STEPS, _HEAD

BUCKET = 128
CACHE = 768 + COT_STEPS + 64


class FastRunner:

  def __init__(self, model, tokenizer, cache_size: int = CACHE):
    import jax  # pylint: disable=g-import-not-at-top
    import jax.numpy as jnp  # pylint: disable=g-import-not-at-top
    from flax import nnx  # pylint: disable=g-import-not-at-top
    from tunix.generate import tokenizer_adapter  # pylint: disable=g-import-not-at-top
    from tunix.generate import utils as gen_utils  # pylint: disable=g-import-not-at-top

    from kwtfs import runtime  # pylint: disable=g-import-not-at-top

    self.model, self.C = model, cache_size
    # Same adapter the Tunix sampler wraps its tokenizer in (encode/decode/eos_id/pad_id).
    self.enc = (tokenizer if isinstance(tokenizer, tokenizer_adapter.TokenizerAdapter)
                else tokenizer_adapter.TokenizerAdapter(tokenizer))
    self.letter_ids = runtime.letter_ids(self.enc)
    self.eos = self.enc.eos_id()
    self.newline = self.enc.encode("\n")
    self.jnp = jnp
    self.dtype = getattr(model.config, "dtype", None) or jnp.bfloat16

    # Split once and jit a pure function of the weights (as the Tunix sampler
    # does): nnx.jit re-walks the whole module graph on every call, which cost
    # ~100 ms per decode step on 8B in the first smoke run. The cache is donated
    # so each call updates it in place instead of holding two copies.
    graphdef, self.state = nnx.split(model)

    @functools.partial(jax.jit, donate_argnums=(3,))
    def prefill(state, tokens, mask, cache):
      m = nnx.merge(graphdef, state)
      attn = gen_utils.make_causal_attn_mask(mask, cache_size)
      pos = gen_utils.build_positions_from_mask(mask)
      logits, cache = m(tokens, pos, cache, attn)
      return logits[:, -1, :].astype(jnp.float32), cache

    @functools.partial(jax.jit, donate_argnums=(5,))
    def step(state, token, pos, slot, valid, cache):
      # valid: [1, C] bool, the slots holding real tokens (pads excluded), up to `slot`.
      m = nnx.merge(graphdef, state)
      attn = (valid & (jnp.arange(cache_size)[None, :] <= slot))[:, None, :]
      logits, cache = m(token, pos, cache, attn)
      return logits[:, -1, :].astype(jnp.float32), cache

    self._prefill, self._step = prefill, step

  def _text(self, ids):
    return self.enc.decode(ids)

  def _letters(self, logits, n):
    scores = logits[self.letter_ids[:n]]
    p = np.exp(scores - scores.max())
    p /= p.sum()
    return {fmt.LETTERS[i]: float(v) for i, v in enumerate(p)}

  def run_one(self, row: dict, control: str) -> dict:
    jnp = self.jnp
    prompt = fmt.chat_prompt(fmt.render_question(row["question"], row["options"]), control)
    ids = self.enc.encode(prompt)
    length = -(-len(ids) // BUCKET) * BUCKET
    pad = length - len(ids)
    tokens = jnp.asarray([[self.enc.pad_id()] * pad + ids], jnp.int32)
    mask = jnp.asarray([[False] * pad + [True] * len(ids)], jnp.bool_)
    cache = self.model.init_cache(1, self.C, self.dtype)
    logits, cache = self._prefill(self.state, tokens, mask, cache)
    valid = np.zeros((1, self.C), bool)
    valid[0, pad:length] = True
    state = {"slot": length, "pos": len(ids), "cache": cache, "logits": logits, "valid": valid}

    def feed(token_id):
      v = state["valid"]
      v[0, state["slot"]] = True
      lg, c = self._step(self.state, jnp.asarray([[token_id]], jnp.int32),
                         jnp.asarray([[state["pos"]]], jnp.int32), state["slot"],
                         jnp.asarray(v), state["cache"])
      state.update(slot=state["slot"] + 1, pos=state["pos"] + 1, cache=c, logits=lg)

    def greedy(max_steps, stop):
      out = []
      for _ in range(max_steps):
        nxt = int(np.argmax(np.asarray(state["logits"][0])))
        if nxt == self.eos:
          break
        out.append(nxt)
        feed(nxt)
        if stop(out):
          break
      return out

    head_ids = greedy(HEAD_STEPS, lambda o: bool(_HEAD.match(self._text(o))))
    head = self._text(head_ids)
    m = _HEAD.match(head)
    if not m:
      return {"completion": head, "tokens": len(head_ids)}
    mode = m.group(2)
    tag = head[:m.end()].lstrip()
    n = len(head_ids)
    if not head[m.end():].startswith("\n"):
      for t in self.newline:
        feed(t)
    if mode == "jev":
      if not row["options"]:
        return {"completion": tag + "\nA", "tokens": n + 1}
      pr = self._letters(np.asarray(state["logits"][0]), len(row["options"]))
      return {"completion": tag + "\n" + max(pr, key=pr.get), "tokens": n + 1, "jev_probs": pr}
    cap = DIRECT_STEPS if mode == "direct" else COT_STEPS
    body_ids = greedy(cap, lambda o: mode == "cot" and "<mode:jev>" in self._text(o))
    body = self._text(body_ids)
    if mode == "cot" and "<mode:jev>" in body and row["options"]:
      body = body[:body.index("<mode:jev>")]
      text = self._text(body_ids)
      if not text.endswith("\n"):
        for t in self.newline:
          feed(t)
      pr = self._letters(np.asarray(state["logits"][0]), len(row["options"]))
      return {"completion": tag + "\n" + body + fmt.JEV_PREFIX + max(pr, key=pr.get),
              "tokens": n + len(body_ids) + 1, "jev_probs": pr}
    return {"completion": tag + "\n" + body, "tokens": n + len(body_ids)}


def latency(model, tok, rows: list[dict], controls=("auto", "cot")) -> dict:
  """Batch-1 wall clock with the fast path, after an untimed warm-up pass."""
  import statistics  # pylint: disable=g-import-not-at-top

  fr = FastRunner(model, tok)
  report = {}
  for control in controls:
    for r in rows:
      fr.run_one(r, control)
    times, tokens, modes = [], [], []
    for r in rows:
      t0 = time.perf_counter()
      res = fr.run_one(r, control)
      times.append(time.perf_counter() - t0)
      tokens.append(res["tokens"])
      mm = _HEAD.match(res["completion"])
      modes.append(mm.group(2) if mm else "none")
    report[control] = {
        "n": len(rows), "mean_s": round(statistics.mean(times), 3),
        "median_s": round(statistics.median(times), 3),
        "p90_s": round(sorted(times)[int(0.9 * len(times))], 3),
        "mean_tokens": round(statistics.mean(tokens), 1),
        "per_mode_mean_s": {m: round(statistics.mean([t for t, x in zip(times, modes) if x == m]), 3)
                            for m in set(modes)},
    }
  return report


def parity(model, tok, rows: list[dict], control: str = "auto", batch: int = 4) -> dict:
  """Agreement between the batched Runner and the fast path on the same rows.
  The Runner (and its sampler KV cache) is freed before the fast path runs."""
  import gc  # pylint: disable=g-import-not-at-top

  from kwtfs.eval.evaluate import Runner  # pylint: disable=g-import-not-at-top

  runner = Runner(model, tok, batch)
  ref = runner.run(rows, control)
  del runner
  gc.collect()
  fast = FastRunner(model, tok)
  new = [fast.run_one(r, control) for r in rows]
  same_text = sum(a["completion"] == b["completion"] for a, b in zip(ref, new))
  mode = lambda c: (_HEAD.match(c) or [None, None, None])[2]
  same_mode = sum(mode(a["completion"]) == mode(b["completion"]) for a, b in zip(ref, new))
  pick = lambda c: re.findall(r"[A-F]$", c.strip())
  same_pick = sum(pick(a["completion"]) == pick(b["completion"]) for a, b in zip(ref, new))
  return {"n": len(rows), "same_completion": same_text / len(rows),
          "same_mode": same_mode / len(rows), "same_final_letter": same_pick / len(rows)}

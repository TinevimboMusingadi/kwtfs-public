"""Export one Tunix GRPO checkpoint step as lora.npz (the format of grpo.save_lora).

    # copy the step locally first (orbax reads it from disk), then:
    python scripts/ckpt_to_lora.py ckpt/actor/50 out/lora_step50.npz
    # check against the end-of-run file (step 150 == out/lora.npz):
    python scripts/ckpt_to_lora.py ckpt/actor/150 /tmp/x.npz --compare out/lora.npz

Needs only numpy, jax (CPU is fine) and orbax-checkpoint: the actor's
`model_params` item holds just the LoRA tensors, so no base model is loaded.
Keys are rewritten from the orbax tree ['layers']['0'][...]['value'] to the
nnx keystr that save_lora writes (['layers'][0][...].value), and values are
cast to float32 like save_lora does.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

import numpy as np


def restore(step_dir: pathlib.Path) -> dict[str, np.ndarray]:
  import jax  # pylint: disable=g-import-not-at-top
  import orbax.checkpoint as ocp  # pylint: disable=g-import-not-at-top

  if not (step_dir / "commit_success.txt").exists():
    raise SystemExit(f"{step_dir}: no commit_success.txt (incomplete checkpoint)")
  item = (step_dir / "model_params").resolve()
  ckptr = ocp.PyTreeCheckpointer()
  meta = ckptr.metadata(item)
  meta = getattr(meta, "item_metadata", meta)
  meta = getattr(meta, "tree", meta)
  args = jax.tree_util.tree_map(lambda _: ocp.RestoreArgs(restore_type=np.ndarray), meta)
  tree = ckptr.restore(item, args=ocp.args.PyTreeRestore(restore_args=args))
  out = {}
  for path, value in jax.tree_util.tree_flatten_with_path(tree)[0]:
    parts = [str(getattr(k, "key", getattr(k, "idx", k))) for k in path]
    if parts[-1] != "value":
      raise ValueError(f"unexpected leaf {parts}")
    key = "".join(f"[{p}]" if re.fullmatch(r"\d+", p) else f"['{p}']" for p in parts[:-1])
    key += ".value"
    if "lora" in key.lower():
      out[key] = np.asarray(value, np.float32)
  return out


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("step_dir", help="local copy of ckpt/actor/<step>")
  ap.add_argument("out", help="lora.npz to write")
  ap.add_argument("--compare", help="reference lora.npz that must match (allclose)")
  args = ap.parse_args()
  arrays = restore(pathlib.Path(args.step_dir))
  np.savez(args.out, **arrays)
  print(f"wrote {len(arrays)} LoRA tensors to {args.out}")
  if args.compare:
    ref = np.load(args.compare)
    if set(ref.files) != set(arrays):
      sys.exit(f"key mismatch: {len(set(ref.files) ^ set(arrays))} keys differ")
    bad = [k for k in ref.files if not np.allclose(ref[k], arrays[k])]
    exact = all(np.array_equal(ref[k], arrays[k]) for k in ref.files)
    if bad:
      sys.exit(f"{len(bad)} tensors differ, e.g. {bad[0]}")
    print(f"matches {args.compare}: {len(ref.files)} tensors, allclose, exact={exact}")


if __name__ == "__main__":
  main()

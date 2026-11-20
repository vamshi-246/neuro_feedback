#!/usr/bin/env python3
"""One row per admitted trial of the locked split's train and validation subjects (test never loaded):
dataset, subject, split, epoch number (recording order), raw rating, 3-class label, severe label, and
the 16 deployed features (zero-phase, hw_common.float_features, i.e. exactly what the hardware computes).

Shared by learning_curve.py and multi_event.py.
    .venv/bin/python scripts/analysis/trial_table.py      # ~1 min, needs data_cache/
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts", "hardware"))
sys.path.insert(0, os.path.join(REPO, "scripts", "preprocessing"))
TABLE = os.path.join(REPO, "outputs", "analysis", "trial_table.npz")


def _subject(job):
    import hw_common as hc
    from feature_extraction import bin_rating
    ds, sub, split = job
    data, onset, epochs, ratings = hc.load_subject(ds, sub, with_ratings=True)
    n = data.shape[2]
    if n == 0:
        return None
    return dict(X=hc.float_features(data, onset), rating=ratings.astype(np.float64),
                label=np.array([bin_rating(r) for r in ratings], np.int8),
                severe=(ratings >= 7).astype(np.int8), epoch=epochs.astype(np.int32),
                dataset=np.array([ds] * n), subject=np.array([sub] * n), split=np.array([split] * n))


def build(workers=5):
    from reference_mismatch import split_subjects
    tr, va = split_subjects()
    jobs = [(d, s, "train") for d, s in tr] + [(d, s, "val") for d, s in va]
    t0 = time.time()
    with Pool(workers) as pool:
        parts = [p for p in pool.map(_subject, jobs) if p is not None]
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    va_rows = out["split"] == "val"
    n_val_subj = len(set(zip(out["dataset"][va_rows], out["subject"][va_rows])))
    assert va_rows.sum() == 5722 and n_val_subj == 136, (va_rows.sum(), n_val_subj)
    os.makedirs(os.path.dirname(TABLE), exist_ok=True)
    np.savez_compressed(TABLE, **out)
    print(f"{len(out['label'])} trials ({va_rows.sum()} validation, {n_val_subj} subjects) -> {TABLE} "
          f"({time.time() - t0:.0f}s)")


def load():
    if not os.path.exists(TABLE):
        build()
    return dict(np.load(TABLE))


def deployed():
    """Shipped W_eff, b_eff, 8-bit bounds."""
    import hw_common as hc
    m = hc.load_model()
    return (np.array(m["folded_form"]["W_eff"]), np.array(m["folded_form"]["b_eff"]),
            np.array([c["quantizer_low"] for c in m["columns"]]),
            np.array([c["quantizer_high"] for c in m["columns"]]))


def logits(X, W_eff, b_eff, lo, hi):
    """Hardware-path logits (8-bit codes, Wq/bq), float, before argmax."""
    from rich_feature_extraction import apply_uint8_bounds
    q = apply_uint8_bounds(X, lo, hi).astype(np.float64)
    Wq, bq = W_eff * (hi - lo) / 255.0, b_eff + W_eff @ lo
    return q @ Wq.T + bq


if __name__ == "__main__":
    build()

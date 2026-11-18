"""The validation subjects and trials, rebuilt without the gitignored archives.

The locked split normally comes from outputs/all9_full/all9_pain_lstm_final_seed20260726.pt
plus the feature archives, none of which are committed (they stayed on the Windows PC
when work moved to Ubuntu). That checkpoint's split was drawn by
train_lstm.subject_split(seed=20260725) over the subjects of all9_features.npz, whose
subject list is committed in outputs/all9_full/all9_qc.json (successful_subject_keys,
678 subjects, build 6c4866ad...). Re-running that draw here reproduces the subject split.

The subject count alone cannot prove it (every seed gives 406/136/136); the proof is the
outcome: 5,722 validation trials and dataset-macro 0.4384028364271686 to the last digit
in evaluate_golden.py --split-from-seed. Anything else means this is NOT the locked split.

Trials are admitted with hw_common.load_subject, which applies the same rules as
build_rich_pilot.process_subject_rich (the archive builder); labels use bin_rating.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import hw_common as hc   # noqa: E402

QC_PATH = os.path.join(hc.REPO, "outputs", "all9_full", "all9_qc.json")
SPLIT_SEED = 20260725
SPLIT_SOURCE = ("reconstructed: train_lstm.subject_split(seed=20260725) over "
                "outputs/all9_full/all9_qc.json successful_subject_keys (678); "
                "trials via hw_common.load_subject, labels via bin_rating")


def validation_subjects():
    """Sorted (dataset_id, subject_id) pairs of the validation split."""

    from train_lstm import subject_split

    with open(QC_PATH, encoding="utf-8") as handle:
        keys = json.load(handle)["successful_subject_keys"]
    ds = np.array([k[0] for k in keys])
    ss = np.array([k[1] for k in keys])
    _, val, _ = subject_split(ds, ss, seed=SPLIT_SEED)
    return sorted(val)


def load_validation_subject(ds, sub):
    """(data[3, samples, trials] uV, onset, epoch_index, labels) for one subject."""

    from feature_extraction import bin_rating

    data, onset, epochs, ratings = hc.load_subject(ds, sub, with_ratings=True)
    labels = np.array([bin_rating(r) for r in ratings], dtype=np.int64)
    return data, onset, epochs, labels


def hw_window(data, onset):
    """The 3,000 samples the RTL buffers: 1 s before the trigger, 2 s after.

    Returns the cropped array; the trigger then sits at sample 1000.
    """

    if onset < 1000 or data.shape[1] < onset + 2000:
        raise ValueError(f"epoch of {data.shape[1]} samples cannot hold a 3 s window "
                         f"around onset {onset}")
    return data[:, onset - 1000:onset + 2000]

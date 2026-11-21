#!/usr/bin/env python3
"""Download OpenNeuro ds008349 (CC0) runs into data_cache/ds008349/ (gitignored). Resumable: files whose size
already matches the server are skipped. Not added to dataset_registry (separate study, separate analysis).

    .venv/bin/python scripts/continuous/download_ds008349.py --tasks thermalactive --workers 6
"""
import argparse
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "data_cache", "ds008349")
S3 = "https://s3.amazonaws.com/openneuro.org/ds008349"
SUFFIXES = ["channels.tsv", "eeg.json", "eeg.vhdr", "eeg.vmrk", "events.tsv", "stim.json", "stim.tsv.gz", "eeg.eeg"]
TOP = ["participants.tsv", "participants.json", "dataset_description.json", "README.md", "channels.json"]


def subjects():
    req = urllib.request.Request("https://api.github.com/repos/OpenNeuroDatasets/ds008349/contents/",
                                 headers={"User-Agent": "dataset-downloader"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return sorted(x["name"] for x in json.load(r) if x["name"].startswith("sub-"))


def fetch(rel):
    url, dst = f"{S3}/{rel}", os.path.join(OUT, rel)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            size = int(r.headers.get("Content-Length", -1))
    except urllib.error.HTTPError as e:
        return rel, f"missing ({e.code})"
    if os.path.exists(dst) and os.path.getsize(dst) == size:
        return rel, "cached"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    urllib.request.urlretrieve(url, tmp)
    if os.path.getsize(tmp) != size:
        return rel, "size mismatch"
    os.replace(tmp, dst)
    return rel, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["thermalactive"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    subs = subjects()
    rels = TOP + [f"{s}/eeg/{s}_task-{t}_{suf}" for s in subs for t in a.tasks for suf in SUFFIXES]
    stats = {}
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (rel, st) in enumerate(ex.map(fetch, rels)):
            stats[st] = stats.get(st, 0) + 1
            if st not in ("ok", "cached") or (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(rels)} {rel}: {st}", flush=True)
    print(f"{len(subs)} subjects, tasks {a.tasks}: {stats}")
    sys.exit(0 if not any(k.startswith("size") for k in stats) else 1)


if __name__ == "__main__":
    main()

"""One-shot single-process preparation (run BEFORE launching parallel GPU jobs, so caches are never raced):
decoded uint8 image caches, 88-D astro descriptors for train & test, and pinned training-only teacher downloads."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from config import DEFAULT_CACHE_DIR, DEFAULT_DATA_DIR
from v5.common import load_test_bundle, load_train_bundle


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--teachers", default="", help="BANNED in the final submission; kept only for the v5 record (comma list nano,base or empty)")
    a = p.parse_args()
    t0 = time.perf_counter()
    tr = load_train_bundle(a.data_dir, a.cache_dir)
    print(f"[prepare] train: {tr['images'].shape} | split tr={len(tr['tr_idx'])} va={len(tr['va_idx'])} | "
          f"labels={tr['df']['label'].value_counts().to_dict()}", flush=True)
    te = load_test_bundle(a.data_dir, a.cache_dir)
    print(f"[prepare] test: {te['images'].shape}", flush=True)
    for n in [s.strip() for s in a.teachers.split(",") if s.strip()]:
        from v5.teachers import download_teacher  # lazy: the final path never imports teacher code
        print(f"[prepare] teacher {n} -> {download_teacher(n)}", flush=True)
    print(f"[prepare] done in {time.perf_counter()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

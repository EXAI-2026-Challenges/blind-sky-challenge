"""One-shot v7 preparation (run BEFORE launching parallel 2xT4 jobs):
  1. Auto-discovers Kaggle competition data (or uses --data-dir)
  2. Decodes 256x256 uint8 caches + pre-resizes bit-exact cv2.INTER_CUBIC 224x224 uint8 caches
  3. Computes 88-D SDSS astro descriptors for train & test
  4. Downloads & pins base/zoobot_efficientnet_b0 + training-only teachers (nano, base, maxvit)
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

from config import DEFAULT_CACHE_DIR
from v7.common_v7 import load_test_bundle_v7, load_train_bundle_v7
from v7.teachers_v7 import download_base_zoobot_e0, download_teacher_v7


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="auto")
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--teachers", default="nano,base,maxvit", help="comma list from nano,base,maxvit")
    p.add_argument("--skip-download", action="store_true")
    a = p.parse_args()

    t0 = time.perf_counter()
    tr = load_train_bundle_v7(a.data_dir, a.cache_dir)
    print(
        f"[prepare_v7] data={tr['data_dir']} | train={tr['images'].shape} 224={tr['images_224'].shape} "
        f"| tr={len(tr['tr_idx'])} es={len(tr['es_idx'])} cal={len(tr['cal_idx'])}",
        flush=True,
    )
    te = load_test_bundle_v7(tr["data_dir"], a.cache_dir)
    print(f"[prepare_v7] test={te['images'].shape} 224={te['images_224'].shape}", flush=True)

    if not a.skip_download:
        print(f"[prepare_v7] base -> {download_base_zoobot_e0()}", flush=True)
        for name in [s.strip() for s in a.teachers.split(",") if s.strip()]:
            try:
                print(f"[prepare_v7] teacher {name} -> {download_teacher_v7(name)}", flush=True)
            except Exception as e:
                print(f"[prepare_v7] WARN: teacher {name} download failed ({e}); dependent jobs will skip cleanly", flush=True)
    print(f"[prepare_v7] done in {time.perf_counter()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

"""Generate frozen features locally. Discard original captions and images from outputs."""

import hashlib
import os
import re
from concurrent.futures import ThreadPoolExecutor
import pyarrow.parquet as pq
import numpy as np

from .encode import CACHE, Encoders, decode


def extract():
    enc = Encoders(1)

    def one(row):
        text = (row["text_corrected"] or row["text_ocr"] or "").strip()[:600]
        raw = row["image"]["bytes"]
        if not text or not raw:
            return None
        norm = re.sub(r"\W+", "", text.casefold())
        x = enc.features(text, decode(raw, True))
        return (
            x,
            ["negative", "neutral", "positive"].index(
                row["sentiment"].replace("very_", "")
            ),
            int(row["sarcasm"] != "not_sarcastic"),
            hashlib.sha256(raw).hexdigest(),
            hashlib.sha256((norm or text).encode()).hexdigest(),
        )

    with ThreadPoolExecutor(max_workers=int(os.getenv("PRISM_WORKERS", "5"))) as pool:
        for split in ("test", "validation", "train"):
            for path in sorted(CACHE.glob(split + "-*.parquet")):
                dst = path.with_suffix(".npz")
                if dst.exists():
                    continue
                records = []
                for i, b in enumerate(pq.ParquetFile(path).iter_batches(batch_size=64)):
                    records.extend(r for r in pool.map(one, b.to_pylist()) if r)
                    if i % 4 == 0:
                        print(path.name, len(records), flush=True)
                np.savez_compressed(
                    dst,
                    **dict(
                        zip(
                            ("x", "y", "sar", "image", "caption"),
                            map(np.asarray, zip(*records)),
                        )
                    ),
                )
                print("Saved", dst, len(records), flush=True)


if __name__ == "__main__":
    extract()

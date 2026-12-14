"""Fetch only public files recorded in the manifest. Never execute downloaded code."""

from pathlib import Path
from urllib.request import urlopen, Request
import hashlib, json, shutil, sys, time

ROOT = Path(__file__).resolve().parents[1]


def verify(path, spec):
    if not path.exists() or path.stat().st_size != spec["bytes"]:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == spec["sha256"]


def fetch(data=False):
    for name, spec in json.loads((ROOT / "prism/sources.json").read_text()).items():
        if not data and name.endswith(".parquet"):
            continue
        dst = ROOT / "cache" / name
        if verify(dst, spec):
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_suffix(".part")
        print(f"Fetching {name} ({spec['bytes'] / 1e6:.1f} MB)", flush=True)
        for attempt in range(3):
            try:
                with (
                    urlopen(
                        Request(spec["url"], headers={"User-Agent": "Prism/1.0"}),
                        timeout=180,
                    ) as src,
                    part.open("wb") as out,
                ):
                    shutil.copyfileobj(src, out)
                if not verify(part, spec):
                    raise ValueError(
                        f"Checksum mismatch for {name}. Check the file revision."
                    )
                part.replace(dst)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
            finally:
                part.unlink(missing_ok=True)


if __name__ == "__main__":
    fetch("--data" in sys.argv)

#!/usr/bin/env python3
"""Restore the study graphs and verify their exact weighted edge order."""

import argparse
from array import array
import gzip
import hashlib
import json
import lzma
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
GRAPHS = json.loads((HERE / "graphs.json").read_text(encoding="utf-8"))
DEFAULT_OUT = HERE.parent / "work" / "graphs"
DEFAULT_RAW = HERE.parent / "work" / "raw"
CHUNK = 1024 * 1024


def verify(path, info, prefix=""):
    expected = info[prefix + "bytes"]
    if path.stat().st_size != expected:
        raise ValueError(f"{path} has {path.stat().st_size} bytes, expected {expected}")
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(CHUNK), b""):
            digest.update(block)
    if digest.hexdigest() != info[prefix + "sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path}")


def raw_graph(info, cache, offline):
    """Reuse a verified SNAP gzip file or download it into a temporary location."""
    url = info["download_url"]
    path = cache / url.rsplit("/", 1)[-1]
    if path.exists():
        verify(path, info, "raw_")
        return path
    if offline:
        raise FileNotFoundError(f"Place {url} at {path}")
    cache.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}", flush=True)
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        tmp = Path(temp) / path.name
        with urlopen(url, timeout=120) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out, CHUNK)
        verify(tmp, info, "raw_")
        tmp.replace(path)
    return path


def edges(name, path):
    """Retain first-seen node IDs and input order, with dataset-specific rules."""
    if name == "PK":
        # Pokec already has consecutive IDs. The source is a headerless edge list.
        with gzip.open(path, "rb") as source:
            for line in source:
                first, second = line.split()
                u, v = int(first) - 1, int(second) - 1
                if u != v:
                    yield u, v
        return
    ids = {}
    seen = set()
    with gzip.open(path, "rb") as source:
        for line in source:
            if line.startswith(b"#") or not line.strip():
                continue
            first, second = line.split()[:2]
            u = ids.setdefault(first, len(ids))
            v = ids.setdefault(second, len(ids))
            if u == v:
                continue
            if name == "EP":
                seen.add((u, v))
                continue
            if name == "TW":
                key = (u << 32) | v
                if key in seen:
                    continue
                seen.add(key)
            yield u, v
            if name in ("FB", "YT"):
                yield v, u
    if name == "EP":
        yield from sorted(seen)


def build_graph(name, path, target):
    """Two passes avoid retaining the full edge list for the largest graph."""
    info = GRAPHS[name]
    n, m = info["nodes"], info["edges"]
    degree = array("I", [0]) * n
    print(f"{name} counting incoming edges", flush=True)
    for _, v in edges(name, path):
        degree[v] += 1
    if sum(degree) != m:
        raise ValueError(f"Unexpected edge count for {name}")
    # Reproduce the original decimal representations and line endings exactly.
    fmt = ".12f" if name == "EP" else ".17g"
    nl = b"\r\n" if name == "PK" else b"\n"
    weights = {d: format(1.0 / d, fmt).encode("ascii") + nl for d in set(degree) if d}
    print(f"{name} writing LT weights", flush=True)
    with target.open("wb", buffering=CHUNK) as out:
        out.write(b"%d %d" % (n, m) + nl)
        for u, v in edges(name, path):
            out.write(b"%d %d " % (u, v) + weights[degree[v]])


def prepare(name, out_dir=DEFAULT_OUT, raw=DEFAULT_RAW, offline=False, from_raw=False):
    info = GRAPHS[name]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{name}.txt"
    if dest.exists():
        verify(dest, info)
    else:
        with tempfile.TemporaryDirectory(dir=out_dir) as staging:
            tmp = Path(staging) / dest.name
            packed = HERE / f"{name}.01.xz"
            if info["parts"] and packed.is_file() and not from_raw:
                with lzma.open(packed, "rb") as src, tmp.open("wb") as out:
                    shutil.copyfileobj(src, out, CHUNK)
            else:
                build_graph(name, raw_graph(info, Path(raw), offline), tmp)
            verify(tmp, info)
            tmp.replace(dest)
    print(f"{name} verified   n={info['nodes']:,}   m={info['edges']:,}   {dest}", flush=True)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("networks", nargs="*", type=str.upper, metavar="ID",
                        help="one or more of " + ", ".join(GRAPHS) + " (default all)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="output directory (default work/graphs)")
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW,
                        help="SNAP gzip cache (default work/raw)")
    parser.add_argument("--offline", action="store_true", help="never download data")
    parser.add_argument("--from-raw", action="store_true",
                        help="use SNAP files even for bundled inputs (existing outputs are verified)")
    args = parser.parse_args()
    for name in args.networks:
        if name not in GRAPHS:
            parser.error(f"Unknown dataset {name}")
    try:
        for name in args.networks or GRAPHS:
            prepare(name, args.out, args.raw, args.offline, args.from_raw)
    except (ValueError, OSError, lzma.LZMAError, EOFError) as exc:
        parser.exit(1, f"Data preparation failed. {exc}\n")


if __name__ == "__main__":
    main()

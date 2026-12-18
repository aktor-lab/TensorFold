"""Draft-only W4A16 shortlist. Lasse (Maxrio9) and Niklas Lenz (Nipale-ai)."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

VOCAB = 248320
SIZES = (32768, 49152, 65536)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"Unexpected digest of {path.name}")
    return data


def order(split, tok):
    counts = Counter()
    seen = set()
    for line in split.splitlines():
        obj = json.loads(line)
        if obj["split"] != "calibration":
            continue
        if obj["source_id"] in seen:
            raise ValueError("Duplicate calibration source")
        seen.add(obj["source_id"])
        counts.update(tok.encode(obj["prompt_text"], add_special_tokens=False).ids)
    if len(seen) != 240 or sum(counts.values()) != 130599 or len(counts) != 22806:
        raise ValueError("Unexpected calibration split or tokenizer")
    valid = set(tok.get_vocab().values())
    if not valid.issuperset(counts) or min(valid) < 0 or max(valid) >= VOCAB:
        raise ValueError("Invalid token domain")
    return sorted(valid, key=lambda x: (-counts[x], x))


def select(raw, rows):
    """Preserve the eight-column interleave of each INT4 group and scale tile."""
    if len(raw) != VOCAB * 1056 or len(rows) not in SIZES:
        raise ValueError("Bad shape")
    if min(rows) < 0 or max(rows) >= VOCAB or any(x >= y for x, y in zip(rows, rows[1:])):
        raise ValueError("IDs must increase strictly")
    ids = np.asarray(rows, dtype="<u4")
    out = bytearray()
    for offset, width in [(0, 64), (VOCAB * 1024, 2)]:
        data = np.frombuffer(raw, "u1", count=VOCAB * 16 * width, offset=offset)
        tiles = data.reshape(VOCAB // 8, 16, 8, width)
        groups = tiles[ids // 8, :, ids % 8, :]
        out.extend(groups.reshape(-1, 8, 16, width).transpose(0, 2, 1, 3).tobytes())
    out.extend(ids.tobytes())
    return out


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["split", "tokenizer", "head", "dest"]:
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    split = checked(args.split, "8cb6295ab40f209ab2b60eb6621f4cf86d82c3be1f844831f522fd6cd15dc08d")
    tok = checked(args.tokenizer, "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e")
    head = checked(args.head, "0e6365494f7ac9f00f017e4c6218aa779de3ed2e667d16607d33276598c9a031")
    rank = order(split, Tokenizer.from_buffer(tok))
    args.dest.mkdir(mode=0o700)
    for n in SIZES:
        data = select(head, sorted(rank[:n]))
        if len(data) != n * 1060:
            raise ValueError("Short packed data")
        path = args.dest / f"head-{n}.bin"
        with path.open("xb") as f:
            f.write(data)
        path.chmod(0o400)
        print(digest(data), " ", path.name)


if __name__ == "__main__":
    main()

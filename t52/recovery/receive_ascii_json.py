"""Receive one bounded ASCII JSON string over raw stdin, without echo or eval.

Host transfer helper only: no network or training. The string can contain a
connector-returned ciphertext log. Full shard hashes are checked by the assembler.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import termios
import tty


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bytes", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-sha256")
    args = parser.parse_args()
    if not 1 <= args.bytes <= 8_000_000:
        raise ValueError("bounded payload length required")
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    pieces, remaining = [], args.bytes
    try:
        tty.setraw(fd)
        print("READY", flush=True)
        while remaining:
            piece = os.read(fd, min(1048576, remaining))
            if not piece:
                raise EOFError("input ended before declared length")
            pieces.append(piece)
            remaining -= len(piece)
    finally:
        termios.tcsetattr(fd, termios.TCSANOW, old)
    value = json.loads(b"".join(pieces).decode("ascii", errors="strict"))
    if not isinstance(value, str):
        raise ValueError("one JSON string required")
    raw = value.encode("utf-8", errors="strict")
    digest = hashlib.sha256(raw).hexdigest()
    if args.expected_sha256 is not None and digest != args.expected_sha256:
        raise ValueError("received text digest mismatch")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        if args.output.read_bytes() != raw:
            raise ValueError("refusing to overwrite a different file")
    else:
        args.output.write_bytes(raw)
    print(json.dumps({"file": args.output.name, "utf8_bytes": len(raw), "sha256": digest}), flush=True)


if __name__ == "__main__":
    main()

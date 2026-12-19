"""Reproduce the ranking from the extracted Bootcamp dataset"""

import hashlib
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

HASHES = {
    "model.safetensors": "92ef89061050e29f478b5037430789109fece437a938fe1c4ab686828441d107",
    "tokenizer.json": "139995a730139fb2158226e69c5879159c020a71c33c87d65124914663f618ad",
}


def encoder():
    path = Path("encoder")
    path.mkdir(exist_ok=True)
    for name, digest in HASHES.items():
        dest = path / name
        if not dest.exists():
            url = (
                "https://huggingface.co/sergeyzh/rubert-tiny-turbo/resolve/93769a3baad2b037e5c2e4312fccf6bcfe082bf1/"
                + name
            )
            tmp = dest.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=120) as src, tmp.open("wb") as f:
                shutil.copyfileobj(src, f)
            tmp.replace(dest)
        with dest.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise RuntimeError(f"Check model file {dest}")


def execute(*args):
    print("Running", *args, flush=True)
    subprocess.run([sys.executable, "-u", *map(str, args)], check=True)


if __name__ == "__main__":
    encoder()

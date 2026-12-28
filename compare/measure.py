"""Time the Blood binary on a split model, from memory and from disk, and compare its scores with the original's.
Usage: measure.py BINARY MODEL SHARDS IDS_FILE [REFERENCE_LOGITS]"""
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

binary, model, shards, ids = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]).read_text().strip()


def evict(d):
    for p in d.iterdir():
        fd = os.open(p, os.O_RDONLY)
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)


def once(comp, *more):
    r = subprocess.run([binary, "generate", model, "--shards-dir", shards, "--ids", ids, "-n", "9", "--print-ids", "--ignore-eos",
                        "--profile", *comp, *more], capture_output=True, text=True, check=True)
    first, rest = map(float, re.search(r"tokens in ([\d.]+) s, then \d+ tokens in ([\d.]+) s", r.stderr).groups())
    return first, rest / 8, int(re.search(r"peak memory\s+(\d+)", r.stderr)[1]), r.stdout.strip()


for tag in ("full", "4bit", "8bit"):
    comp = [] if tag == "full" else ["--compression", tag]
    once(comp)
    warm = sorted(once(comp) for _ in range(3))
    print(f"{tag} warm: first {[w[0] for w in warm]} s, per token {[round(w[1], 3) for w in warm]} s, peak {warm[1][2]} MB, ids {warm[0][3]}", flush=True)
    # Turn about, because a virtual machine's host may keep a copy that this cannot evict.
    cold = {"read-ahead": [], "no read-ahead": []}
    for name in ("read-ahead", "no read-ahead", "no read-ahead", "read-ahead", "read-ahead", "no read-ahead"):
        evict(shards / ("splitted_model" + ("" if tag == "full" else "." + tag)))
        cold[name].append(once(comp, *([] if name == "read-ahead" else ["--no-prefetch"]))[0])
    print(f"{tag} from disk, first token: {cold}", flush=True)
if len(sys.argv) > 5:
    want = np.fromfile(sys.argv[5], "<f4")
    subprocess.run([binary, "logits", model, "--shards-dir", shards, "--ids", ids, "-o", "/tmp/airllm-logits.f32"], check=True)
    got = np.fromfile("/tmp/airllm-logits.f32", "<f4")
    n = len(ids.split(","))
    a, b = want.reshape(n, -1), got.reshape(n, -1)
    print(f"logits {a.shape}: largest difference {np.abs(a - b).max():.2e}, mean {np.abs(a - b).mean():.2e}, largest logit {np.abs(a).max():.1f}, "
          f"best token agrees at {(a.argmax(1) == b.argmax(1)).sum()}/{n} positions")

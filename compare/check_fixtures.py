"""Hold the Blood binary to what the original AirLLM recorded. Usage: check_fixtures.py BINARY FIXTURES OUT_DIR"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

binary, fixtures, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
bad = 0


def run(*args):
    r = subprocess.run([binary, *map(str, args)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{args}: exit {r.returncode}: {r.stderr}")
    return r.stdout


def report(ok, what):
    global bad
    bad += not ok
    print("ok  " if ok else "FAIL", what)


def ties_only(theirs, mine, plain):
    """Whether two 8-bit files differ only in codes for values halfway between two steps, and how many do.

    AirLLM compresses on the GPU, whose division is not exactly rounded, so such a value can go either way.
    """
    a, b, raw = load_file(theirs), load_file(mine), load_file(plain)
    changed = total = 0
    for k in a:
        if a[k].equal(b[k]):
            total += a[k].numel() if k in raw else 0
            continue
        if k + ".8bit.code" not in a:
            return False, 0, 0
        code, x = a[k + ".8bit.code"].double(), raw[k].double().reshape(-1)
        n = x / a[k + ".8bit.absmax"].double().repeat_interleave(2048)[:len(x)]
        p, q = a[k].reshape(-1).long(), b[k].reshape(-1).long()
        if (((n - code[p]).abs() - (n - code[q]).abs()).abs() > 2e-7).any():
            return False, 0, 0
        changed, total = changed + int((p != q).sum()), total + len(p)
    return True, changed, total


for d in sorted(p for p in fixtures.iterdir() if (p / "ref").is_dir()):
    ref, work = d / "ref", out / d.name
    work.mkdir(parents=True, exist_ok=True)
    rows = [r for r in json.loads((ref / "texts.json").read_text()) if "\0" not in r["text"]]
    wrong = [r["text"] for r in rows if run("tokenize", d, r["text"]).strip() != ",".join(map(str, r["ids"]))]
    report(not wrong, f"{d.name}: token ids of {len(rows)} texts {wrong or ''}")
    ids = (ref / "ids.txt").read_text()
    for tag in ("full", "4bit", "8bit"):
        comp = [] if tag == "full" else ["--compression", tag]
        # The port's own split first, then the files AirLLM wrote, which it reads as they are.
        for whose, shards, limit in (("own", work, 0.15 if tag == "8bit" else 1e-4), ("AirLLM's", ref / "shards", 1e-4)):
            run("logits", d, "--ids", ids, "-o", work / f"{tag}.f32", "--shards-dir", shards, *comp)
            want, got = (np.fromfile(p, "<f4") for p in (ref / f"logits.{tag}.f32", work / f"{tag}.f32"))
            err = float(np.abs(want - got).max()) if want.shape == got.shape else float("inf")
            report(err < limit, f"{d.name} {tag}, {whose} files: largest logit difference {err:.1e} (largest logit {np.abs(want).max():.1f})")
            greedy = run("generate", d, "--ids", ids, "-n", 24, "--print-ids", "--ignore-eos", "--shards-dir", shards, *comp).strip()
            report(greedy == (ref / f"greedy.{tag}.txt").read_text(), f"{d.name} {tag}, {whose} files: 24 greedy tokens")
        leaf = "splitted_model" + ("" if tag == "full" else "." + tag)
        theirs, mine = ref / "shards" / leaf, work / leaf
        names = sorted(p.name for p in theirs.iterdir())
        differ = [n for n in names if not (mine / n).exists() or (mine / n).read_bytes() != (theirs / n).read_bytes()]
        if tag == "8bit" and differ:
            found = [ties_only(theirs / n, mine / n, ref / "shards/splitted_model" / n) for n in differ]
            report(all(f[0] for f in found), f"{d.name} 8bit: split files equal but for {sum(f[1] for f in found)} of {sum(f[2] for f in found)} codes, all exact ties")
        else:
            report(not differ, f"{d.name} {tag}: {len(names)} split files byte-identical to AirLLM's {differ[:3] or ''}")
sys.exit(bad > 0)

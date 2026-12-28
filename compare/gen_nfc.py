"""Write nfc_data.blood: canonical decompositions, compositions and combining classes from Python's Unicode data."""
import sys
import unicodedata as u

decomp, comp, ccc = [], [], []
for cp in range(0x110000):
    c = chr(cp)
    if 0xAC00 <= cp <= 0xD7A3 or 0xD800 <= cp <= 0xDFFF:
        continue
    d = u.decomposition(c)
    if d and not d.startswith("<"):
        p = [int(x, 16) for x in d.split()]
        decomp.append((cp, p[0], p[1] if len(p) == 2 else 0))
        if len(p) == 2 and u.normalize("NFC", chr(p[0]) + chr(p[1])) == c:
            comp.append((p[0], p[1], cp))
    k = u.combining(c)
    if k:
        if ccc and ccc[-1][1] == cp - 1 and ccc[-1][2] == k:
            ccc[-1][1] = cp
        else:
            ccc.append([cp, cp, k])
comp.sort()


def table(name, doc, rows):
    flat = [v for r in rows for v in r]
    lines = [", ".join(map(str, flat[i:i + 15])) for i in range(0, len(flat), 15)]
    return f"/// {doc}\npub const {name}: [u32; {len(flat)}] = [\n    " + ",\n    ".join(lines) + ",\n]\n"


out = f"/// Canonical normalization tables from Unicode {u.unidata_version}, written by `compare/gen_nfc.py`.\nnamespace airllm\n\n"
out += table("NFC_DECOMP", "`(scalar, first, second)`, sorted by scalar; `second` is 0 for a one-scalar decomposition.", decomp) + "\n"
out += table("NFC_COMP", "`(first, second, composed)`, sorted by the pair.", comp) + "\n"
out += table("NFC_CLASS", "`(first, last, combining class)` ranges, sorted; every other scalar has class 0.", ccc)
open(sys.argv[1], "w", encoding="utf-8", newline="\n").write(out)
print(u.unidata_version, len(decomp), len(comp), len(ccc))

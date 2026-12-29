"""Build lexicon.txt (no official lexicon was provided, so this is a PROXY).

Names come from the training labels and, optionally, an external brand list such as
medicine.csv from the CC0 Kaggle dataset "Assorted Medicine Dataset of Bangladesh".

Usage: python src/build_lexicon.py Train_Label.csv [--external medicine.csv] [--out lexicon.txt]
"""
import argparse
import collections
import csv
import re

from rx_common import GENERIC, Lexicon, key


def label_names(texts):
    """One spelling per name: the most frequent, then the capitalised one."""
    seen = collections.defaultdict(collections.Counter)
    for t in texts:
        seen[key(t)][" ".join(t.split())] += 1
    return [max(c, key=lambda s: (c[s], s[:1].isupper(), s)) for k, c in sorted(seen.items()) if k not in GENERIC]


def external_names(path):
    """Brand names, plus 'brand 500' style variants where a strength is listed."""
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
        rows = list(csv.DictReader(f))
    cols = {c.strip().lower(): c for c in rows[0]}
    brand, strength = cols.get("brand name") or cols.get("brand"), cols.get("strength")
    if not brand:
        raise SystemExit(f"no brand-name column in {path}: {list(cols)}")
    for r in rows:
        yield r[brand]
        m = re.match(r"\s*(\d+(?:\.\d+)?)", r.get(strength) or "") if strength else None
        if m:
            yield f"{r[brand]} {m.group(1)}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("labels")
    ap.add_argument("--external")
    ap.add_argument("--out", default="lexicon.txt")
    args = ap.parse_args()
    with open(args.labels, encoding="utf-8-sig", newline="") as f:
        names = label_names(r["Text"] for r in csv.DictReader(f))
    n_labels = len(names)
    if args.external:
        names += list(external_names(args.external))
    lex = Lexicon(names)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lex.names[k] for k in lex.keys) + "\n")
    print(f"{args.out}: {len(lex)} names ({n_labels} from training labels, external: {args.external or 'none'})")


if __name__ == "__main__":
    main()

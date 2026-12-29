"""Step 0: check the data. CPU only, runs locally or on Kaggle.

Test_Label_500.csv is deliberately never opened.

Usage: python src/step0_data_check.py [DATA_DIR]
"""
import collections
import csv
import hashlib
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path("step0_outputs")


def find_data_dir():
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    for root in (Path("data"), Path("Dataset"), Path("/kaggle/input")):
        hits = sorted(root.rglob("Train_Label.csv")) if root.exists() else []
        if hits:
            return hits[0].parent
    sys.exit("Train_Label.csv not found; pass the data folder as an argument.")


def norm(text):
    return re.sub(r"\s+", " ", text.strip().lower())


def base_name(text):
    """Name without a trailing strength such as '500' or '10mg'."""
    return re.sub(r"[\s\-]*\d+(\.\d+)?\s*(mg|ml|mcg|g)?$", "", norm(text)).strip() or norm(text)


def edit_distance(a, b):
    """Damerau-Levenshtein (optimal string alignment)."""
    prev2, prev = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        prev2, prev = prev, cur
    return prev[-1]


def image_stats(path):
    raw = path.read_bytes()
    with Image.open(path) as im:
        im.load()
        mode, (w, h) = im.mode, im.size
        grey = im.convert("L")
    g = np.asarray(grey, dtype=np.float32)
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]) if min(g.shape) > 2 else g
    small = np.asarray(grey.resize((17, 16), Image.BILINEAR), dtype=np.int16)
    dhash = np.packbits(small[:, 1:] > small[:, :-1])  # 256 bits
    thumb = np.asarray(grey.resize((64, 32), Image.BILINEAR), dtype=np.float32).ravel()
    thumb = (thumb - thumb.mean()) / (thumb.std() + 1e-6)
    return dict(md5=hashlib.md5(raw).hexdigest(), mode=mode, w=w, h=h, sharp=float(lap.var()),
                contrast=float(g.std()), dhash=dhash, thumb=thumb)


def main():
    data = find_data_dir()
    OUT.mkdir(exist_ok=True)
    report = []

    def log(line=""):
        print(line)
        report.append(str(line))

    with open(data / "Train_Label.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    labels = {r["Images"]: r["Text"] for r in rows}
    train_files = {p.name: p for p in (data / "Train_Set").iterdir()}
    test_files = {p.name: p for p in (data / "Test_Set_500").iterdir()}

    log("== Integrity ==")
    log(f"label rows {len(rows)}, unique filenames {len(labels)}, train images {len(train_files)}, test images {len(test_files)}")
    log(f"labelled but missing image: {len(set(labels) - set(train_files))}; image without label: {len(set(train_files) - set(labels))}")
    log(f"empty labels: {sum(not t.strip() for t in labels.values())}; same filename in train and test: {len(set(train_files) & set(test_files))}")

    stats, bad = {}, []
    for split, files in (("train", train_files), ("test", test_files)):
        for name, path in sorted(files.items()):
            try:
                stats[(split, name)] = image_stats(path)
            except Exception as exc:  # report unreadable files rather than stop
                bad.append((split, name, repr(exc)))
    log(f"unreadable images: {len(bad)} {bad[:5]}")

    log("\n== Image quality (p1 / p50 / p99) ==")
    for split in ("train", "test"):
        s = [v for k, v in stats.items() if k[0] == split]
        for key in ("w", "h", "sharp", "contrast"):
            q = np.percentile([v[key] for v in s], [1, 50, 99])
            log(f"{split:5s} {key:8s} {q[0]:9.1f} {q[1]:9.1f} {q[2]:9.1f}")
        log(f"{split:5s} modes {dict(collections.Counter(v['mode'] for v in s))}")

    log("\n== Labels ==")
    raw = list(labels.values())
    counts = collections.Counter(norm(t) for t in raw)
    bases = collections.Counter(base_name(t) for t in raw)
    log(f"unique raw {len(set(raw))}, unique after case/space folding {len(counts)}, unique without strength {len(bases)}")
    freq = collections.Counter(min(c, 20) for c in counts.values())
    log("names by number of examples (20 = 20 or more): " + str(dict(sorted(freq.items()))))
    log(f"rows with a digit {sum(bool(re.search(r'[0-9]', t)) for t in raw)}; leading/trailing/double space {sum(t != ' '.join(t.split()) for t in raw)}; non-ASCII {sum(not t.isascii() for t in raw)}")
    variants = collections.defaultdict(set)
    for t in raw:
        variants[re.sub(r"[^a-z0-9]", "", t.lower())].add(t)
    multi = [sorted(v) for v in variants.values() if len(v) > 1]
    log(f"names written more than one way (case, space, hyphen): {len(multi)} e.g. {multi[:8]}")
    log(f"most common: {counts.most_common(8)}")

    log("\n== Look-alike names (distance between names without strength) ==")
    names = sorted(bases)
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if abs(len(a) - len(b)) <= 2:
                d = edit_distance(a, b)
                if d <= 2:
                    pairs.append((d, a, b, bases[a], bases[b]))
    for d in (1, 2):
        sel = [p for p in pairs if p[0] == d]
        log(f"distance {d}: {len(sel)} pairs")
    log(f"names with a neighbour within 1: {len({n for p in pairs if p[0] == 1 for n in p[1:3]})} of {len(names)}")
    log("examples: " + str([(a, b) for d, a, b, *_ in pairs if d == 1][:15]))
    with open(OUT / "lookalike_pairs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["distance", "name_a", "name_b", "count_a", "count_b"])
        w.writerows(sorted(pairs))

    log("\n== Duplicate images ==")
    keys = sorted(stats)
    hashes = np.stack([np.unpackbits(stats[k]["dhash"]) for k in keys]).astype(np.float32)
    thumbs = np.stack([stats[k]["thumb"] for k in keys])
    ham = hashes.sum(1)[:, None] + hashes.sum(1)[None, :] - 2 * hashes @ hashes.T
    corr = thumbs @ thumbs.T / thumbs.shape[1]
    ii, jj = np.nonzero(np.triu((ham <= 20) & (corr >= 0.95), k=1))
    dup = [(keys[i], keys[j], stats[keys[i]]["md5"] == stats[keys[j]]["md5"]) for i, j in zip(ii, jj)]
    for a, b in (("train", "train"), ("test", "test"), ("test", "train")):
        sel = [d for d in dup if {d[0][0], d[1][0]} == {a, b}]
        log(f"{a}-{b}: {len(sel)} near-duplicate pairs, {sum(d[2] for d in sel)} byte-identical")
    conflicts = [(x[1], labels[x[1]], y[1], labels[y[1]], exact) for x, y, exact in dup
                 if x[0] == y[0] == "train" and norm(labels[x[1]]) != norm(labels[y[1]])]
    log(f"train near-duplicates with different labels: {len(conflicts)} {conflicts[:6]}")
    with open(OUT / "duplicate_pairs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split_a", "file_a", "split_b", "file_b", "byte_identical"])
        w.writerows([(x[0], x[1], y[0], y[1], e) for x, y, e in dup])

    log("\n== Filename order ==")
    ids = lambda files: sorted(int(re.sub(r"\D", "", Path(n).stem)) for n in files)
    tr, te = ids(train_files), ids(test_files)
    log(f"train ids {tr[0]}..{tr[-1]}, test ids {te[0]}..{te[-1]}, unused ids inside the test range {te[-1] - te[0] + 1 - len(te)}")
    ordered = sorted(labels, key=lambda n: int(re.sub(r"\D", "", Path(n).stem)))
    same = np.mean([norm(labels[a]) == norm(labels[b]) for a, b in zip(ordered, ordered[1:])])
    chance = sum((c / len(raw)) ** 2 for c in counts.values())
    log(f"neighbouring ids share a label: {same:.1%} (chance {chance:.1%})")

    (OUT / "report.txt").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()

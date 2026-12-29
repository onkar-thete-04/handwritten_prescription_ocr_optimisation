"""Build the validation split. Run step0_data_check.py first.

split  = train | val_seen (name also in train) | val_unseen (name never in train)
half   = tune (pick thresholds) | report (quote numbers); empty for train
Near-duplicate images always stay on the same side.

Usage: python src/make_split.py [DATA_DIR]
"""
import collections
import csv
import random
import re
import sys
from pathlib import Path

data = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
N_UNSEEN, N_SEEN, SEED = 300, 400, 42
NOT_MEDICINES = {"tablet", "injection", "diet"}  # never held out as "unseen medicines"


def key(text):
    """Name used for grouping: case, spaces, hyphens and dots ignored; digits kept."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def base_key(text):
    """Grouping key without strength, so 'Dexter' and 'Dexter 60' move together."""
    return re.sub(r"\d+(mg|ml|mcg|g)?$", "", key(text)) or key(text)


with open(data / "Train_Label.csv", encoding="utf-8-sig", newline="") as f:
    labels = {r["Images"]: r["Text"] for r in csv.DictReader(f)}

# union-find over near-duplicate pairs
parent = {n: n for n in labels}


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


with open("step0_outputs/duplicate_pairs.csv", encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f):
        if r["split_a"] == r["split_b"] == "train":
            parent[find(r["file_a"])] = find(r["file_b"])
groups = collections.defaultdict(list)
for n in sorted(labels):
    groups[find(n)].append(n)

by_name = collections.defaultdict(list)  # base name -> duplicate groups
for members in groups.values():
    by_name[base_key(labels[members[0]])].append(members)

rng = random.Random(SEED)
split = {n: "train" for n in labels}

names = sorted(by_name)
rng.shuffle(names)
unseen, taken = set(), 0
for name in names:
    size = sum(map(len, by_name[name]))
    if taken >= N_UNSEEN:
        break
    if name in NOT_MEDICINES or size > 20:
        continue
    unseen.add(name)
    taken += size
    for members in by_name[name]:
        split.update(dict.fromkeys(members, "val_unseen"))

# seen split: random groups, always leaving the same exact name in train
left = collections.Counter(key(labels[n]) for n in labels if split[n] == "train")
candidates = [g for name, gs in sorted(by_name.items()) if name not in unseen for g in gs]
rng.shuffle(candidates)
taken = 0
for members in candidates:
    if taken >= N_SEEN:
        break
    need = collections.Counter(key(labels[n]) for n in members)
    if all(left[k] > v for k, v in need.items()):
        left.subtract(need)
        split.update(dict.fromkeys(members, "val_seen"))
        taken += len(members)

# tune/report halves: unseen split by name, seen split by duplicate group
half = {n: "" for n in labels}
for part, unit in (("val_unseen", lambda n: base_key(labels[n])), ("val_seen", find)):
    units = sorted({unit(n) for n in labels if split[n] == part})
    rng.shuffle(units)
    tune = set(units[: len(units) // 2])
    for n in labels:
        if split[n] == part:
            half[n] = "tune" if unit(n) in tune else "report"

with open("split.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["filename", "label", "split", "half"])
    w.writerows([(n, labels[n], split[n], half[n]) for n in sorted(labels)])

# checks
train = [n for n in labels if split[n] == "train"]
train_exact = {key(labels[n]) for n in train}
train_base = {base_key(labels[n]) for n in train}
assert all(base_key(labels[n]) not in train_base for n in labels if split[n] == "val_unseen")
assert all(key(labels[n]) in train_exact for n in labels if split[n] == "val_seen")
assert all(len({split[n] for n in g}) == 1 for g in groups.values())
print(sorted(collections.Counter((split[n], half[n]) for n in labels).items()))
print("checks passed: unseen names absent from train, seen names present, duplicates not split")

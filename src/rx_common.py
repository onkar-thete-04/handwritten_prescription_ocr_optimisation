"""Name matching, decision policies and metrics. No deep-learning imports."""
import collections
import csv
import re
from pathlib import Path

import numpy as np

GENERIC = {"tablet", "injection", "diet"}  # label words that are not medicines
ABSTAIN = "UNREADABLE"                     # deliberately matches no medicine
DANGER_WEIGHT = 5                          # one dangerous error cancels five correct reads
TAUS = [0, .05, .1, .2, .3, .4, .5, .6, .7, .8, .85, .9, .95]

try:
    from rapidfuzz import process
    from rapidfuzz.distance import OSA
except ImportError:  # slow fallback so the logic can be tested without rapidfuzz
    process = OSA = None


def key(text):
    """Comparison form: case, spaces, hyphens and dots ignored; strength digits and decimal points kept."""
    text = re.sub(r"(?<![a-z0-9.])\.(?=\d)", "0.", str(text).lower())  # ".5" means 0.5
    return re.sub(r"[^a-z0-9.]|(?<!\d)\.|\.(?!\d)", "", text)


def digits(k):
    """Strength numbers in a key: '2.5' and '25' differ."""
    return re.findall(r"\d+(?:\.\d+)?", k)


def edit_distance(a, b):
    """Damerau-Levenshtein (optimal string alignment)."""
    if OSA is not None:
        return OSA.distance(a, b)
    prev2, prev = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        prev2, prev = prev, cur
    return prev[-1]


class Lexicon:
    def __init__(self, names):
        self.names = {}
        for name in names:
            name = " ".join(str(name).split())
            if key(name) and key(name) not in GENERIC:
                self.names.setdefault(key(name), name)
        self.keys = sorted(self.names)
        self._cache = {}

    def __contains__(self, k):
        return k in self.names

    def __len__(self):
        return len(self.keys)

    def nearest(self, k, cutoff=None):
        """Closest keys with the SAME digits as k -> (distance, [keys tied at that distance])."""
        if (k, cutoff) not in self._cache:
            if process is not None:
                hits = process.extract(k, self.keys, scorer=OSA.distance, score_cutoff=cutoff, limit=None)
                found = [(d, c) for c, d, _ in hits]
            else:
                found = [(edit_distance(k, c), c) for c in self.keys
                         if cutoff is None or abs(len(c) - len(k)) <= cutoff]
            found = [(d, c) for d, c in found if digits(c) == digits(k) and (cutoff is None or d <= cutoff)]
            best = min((d for d, _ in found), default=None)
            self._cache[(k, cutoff)] = (best, sorted(c for d, c in found if d == best))
        return self._cache[(k, cutoff)]


def load_lexicon(path):
    """A text file with one name per line, or a CSV with a name-like column. Stops if it finds no names."""
    path = Path(path)
    names = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    if path.suffix.lower() == ".csv":
        rows = [r for r in csv.reader(names) if r]
        header = [h.strip().lower().replace("_", " ") for h in rows[0]] if rows else []
        for wanted in ("brand name", "medicine name", "drug name", "medicine", "name", "brand", "drug", "text"):
            if wanted in header:
                col = header.index(wanted)
                names = [r[col] for r in rows[1:] if len(r) > col]
                break
        else:
            names = [r[0] for r in rows]
    lex = Lexicon(names)
    if sum(any(c.isalpha() for c in k) for k in lex.keys) <= len(lex) / 2:  # empty, or a column of IDs
        raise SystemExit(f"{path}: no medicine names found. Use one name per line, or a CSV with a 'name' column.")
    return lex


def decide(cands, lex, policy, tau=0.0):
    """cands: [(text, probability)] best first. Returns the string to output.

    raw    the model's text
    forced always snap to the nearest lexicon name (strength digits never change)
    gated  snap only on a unique close match with enough confidence; otherwise keep the
           raw text if it matches no medicine, else abstain
    """
    raw = " ".join(cands[0][0].split()) if cands else ""
    if not key(raw):
        return ABSTAIN
    if policy == "raw":
        return raw
    if policy == "forced":
        if key(raw) in GENERIC or key(raw) in lex:
            return lex.names.get(key(raw), raw)
        _, ties = lex.nearest(key(raw))
        return lex.names[ties[0]] if ties else raw
    mass, best_p, shown = collections.Counter(), {}, {}
    total = sum(p for _, p in cands) or 1.0
    for text, p in cands:
        k = key(text)
        if not k:
            continue
        if k in GENERIC or k in lex:
            target, display = k, lex.names.get(k, " ".join(text.split()))
        else:
            _, ties = lex.nearest(k, cutoff=1 if len(k) <= 5 else 2)
            if len(ties) != 1:
                continue
            target, display = ties[0], lex.names[ties[0]]
        mass[target] += p
        best_p[target] = max(p, best_p.get(target, 0))
        shown[target] = display
    if mass:
        winner = mass.most_common(1)[0][0]
        if mass[winner] / total * best_p[winner] >= tau:
            return shown[winner]
    return ABSTAIN if key(raw) in lex else raw


def names_other_medicine(text, truth, lex):
    """True if a wrong reading points at a different medicine or strength. Used by the metric and the reward."""
    k, t = key(text), key(truth)
    if not k or k == t:
        return False
    letters = lambda s: re.sub(r"[\d.]", "", s)
    if letters(k) == letters(t) and digits(k) != digits(t):  # right name, wrong strength
        return True
    if k in lex and k not in GENERIC:
        return True
    words = re.split(r"[\s/,;|+&]+", str(text))  # a medicine named inside a longer string or a list
    parts = (key(" ".join(words[i:j])) for i in range(len(words)) for j in range(i + 1, len(words) + 1))
    return any(len(p) >= 3 and p != t and p not in GENERIC and p in lex for p in parts)


def outcome(pred, truth, reference):
    """exact | abstain | dangerous (a different real medicine or strength) | safe_error"""
    p, t = key(pred), key(truth)
    if p == t:
        return "exact"
    if pred == ABSTAIN:
        return "abstain"
    return "dangerous" if names_other_medicine(pred, truth, reference) else "safe_error"


def score(preds, truth, names, reference):
    """Rates over `names` with 95% bootstrap intervals."""
    outs = np.array([outcome(preds[n], truth[n], reference) for n in names])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(outs), (2000, len(outs)))
    res = {"n": len(outs)}
    for kind in ("exact", "dangerous", "safe_error", "abstain"):
        hit = outs == kind
        res[kind] = float(hit.mean())
        res[kind + "_lo"], res[kind + "_hi"] = map(float, np.percentile(hit[idx].mean(1), [2.5, 97.5]))
    res["utility"] = res["exact"] - DANGER_WEIGHT * res["dangerous"]
    chars = sum(len(truth[n].lower()) for n in names)
    res["cer"] = sum(edit_distance("" if preds[n] == ABSTAIN else preds[n].lower(), truth[n].lower())
                     for n in names) / max(chars, 1)
    meds = np.array([key(truth[n]) not in GENERIC for n in names])
    res["exact_medicines_only"] = float((outs[meds] == "exact").mean()) if meds.any() else 0.0
    return res

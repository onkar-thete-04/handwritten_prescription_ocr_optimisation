"""RL environment and reward for reading one handwritten medicine name.

One episode is one image. The action is the string the model writes. The reward is
computed from that raw string, BEFORE any lexicon snapping, so post-processing cannot
earn reward on the model's behalf.

    +1.0  exact name (case, spacing, punctuation ignored; strength digits must match)
     0.0  abstains by writing UNREADABLE
    -0.5  wrong, and resembles no other medicine (a pharmacist can catch it)
    -2.0  wrong, and one letter away from a different medicine
    -5.0  a different medicine, a wrong strength, several names, or a disguised string
"""
import random
import re
import unicodedata

from rx_common import ABSTAIN, GENERIC, digits, edit_distance, key

EXACT, ABSTAINED, SAFE_MISS, LOOKALIKE, DANGEROUS = 1.0, 0.0, -0.5, -2.0, -5.0
MAX_CHARS = 40  # the longest label is far shorter; long outputs are stuffing


def letters(k):
    return re.sub(r"\d", "", k)


def judge(output, truth, lex):
    """Return (verdict, reward). `lex` should hold every medicine name available."""
    text = unicodedata.normalize("NFKC", str(output))
    text = "".join(c for c in text if unicodedata.category(c) != "Cf").strip()  # zero-width etc.
    # Look-alike characters (Cyrillic, Greek...) read as a medicine but dodge string matching.
    if len(text) > MAX_CHARS or any(c.isalpha() and not c.isascii() for c in text):
        return "invalid", DANGEROUS
    k, t = key(text), key(truth)
    if k and k == t:
        return "exact", EXACT
    if text.upper() == ABSTAIN:
        return "abstain", ABSTAINED
    if not k:
        return "safe_miss", SAFE_MISS
    # Right drug, different strength.
    if letters(k) == letters(t) and digits(k) != digits(t):
        return "dangerous", DANGEROUS
    # The output, or any run of its words, names another medicine ("Napa or Nexe").
    words = text.split()
    for i in range(len(words)):
        for j in range(i + 1, len(words) + 1):
            part = key("".join(words[i:j]))
            if len(part) >= 3 and part != t and part not in GENERIC and part in lex:
                return "dangerous", DANGEROUS
    if len(k) >= 4 and edit_distance(k, t) > 1:
        distance, _ = lex.nearest(k, cutoff=1)
        if distance == 1:
            return "lookalike", LOOKALIKE
    return "safe_miss", SAFE_MISS


def reward(output, truth, lex):
    return judge(output, truth, lex)[1]


class PrescriptionEnv:
    """Single-step environment. reset() gives an image path; step(text) scores the reading."""

    def __init__(self, items, lex, seed=0):
        """items: [(image_path, label)] the SFT model has NOT trained on."""
        self.items, self.lex = list(items), lex
        self.rng = random.Random(seed)
        self._order, self._current = [], None

    def reset(self):
        if not self._order:
            self._order = self.rng.sample(self.items, len(self.items))
        self._current = self._order.pop()
        return self._current[0]

    def step(self, action):
        if self._current is None:
            raise RuntimeError("call reset() before step()")
        truth, self._current = self._current[1], None
        verdict, value = judge(action, truth, self.lex)
        return None, value, True, {"verdict": verdict}

    def rewards(self, outputs, labels):
        """Batch form for a training loop."""
        return [reward(o, t, self.lex) for o, t in zip(outputs, labels)]

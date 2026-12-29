"""Checks for the matching and scoring logic. Run: python tests/test_rx.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from rx_common import ABSTAIN, Lexicon, decide, outcome, score

lex = Lexicon(["Napa", "Nexe", "Amdocal", "Amdoral", "Dexter", "Dexter 60", "Tablet"])

assert "tablet" not in lex, "non-medicines stay out of the lexicon"
assert decide([("Napaa", .9)], lex, "raw") == "Napaa"
assert decide([("Napaa", .9)], lex, "forced") == "Napa"
assert decide([("Tablet", .9)], lex, "forced") == "Tablet", "generic words are never snapped"
assert decide([("Dexter 6", .9)], lex, "forced") == "Dexter 6", "strength digits never change"
assert decide([("Amdogal", .9)], lex, "gated") == "Amdogal", "ambiguous look-alikes are not guessed"
assert decide([("Napaa", .9)], lex, "gated", .5) == "Napa"
assert decide([("Napa", .2)], lex, "gated", .5) == ABSTAIN, "unsure real medicine -> abstain"
assert decide([("Zzzzzz", .9)], lex, "gated", .5) == "Zzzzzz"
assert decide([("", .9)], lex, "raw") == ABSTAIN

assert outcome("napa", "Napa", lex) == "exact"
assert outcome("Nexe", "Napa", lex) == "dangerous"
assert outcome("Napx", "Napa", lex) == "safe_error"
assert outcome(ABSTAIN, "Napa", lex) == "abstain"
assert outcome("Dexter", "Dexter 60", lex) == "dangerous", "dropping a strength is dangerous"
assert outcome("Tablet", "Napa", lex) == "safe_error"

s = score({"a": "Napa", "b": "Nexe"}, {"a": "Napa", "b": "Napa"}, ["a", "b"], lex)
assert (s["exact"], s["dangerous"], s["utility"]) == (.5, .5, -2.0)
print("all checks passed")

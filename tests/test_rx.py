"""Checks for the matching and scoring logic. Run: python tests/test_rx.py"""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import compare_models
import predict
from rx_common import ABSTAIN, Lexicon, decide, key, load_lexicon, outcome, score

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

# the metric and the reward share one rule for "dangerous"
assert outcome("Dexter 30", "Dexter 60", lex) == "dangerous", "wrong strength"
assert outcome("Tab. Nexe", "Tab. Napa", lex) == "dangerous", "another medicine inside the string"

# 2.5 is not 25
d = Lexicon(["Nitrin 2.5", "Nitrin 25"])
assert len(d) == 2
assert decide([("Nitrin 25", .9)], d, "gated", .3) == "Nitrin 25"
assert outcome("Nitrin 2.5", "Nitrin 25", d) == "dangerous"
assert key("Nitrin .5") == key("Nitrin 0.5") != key("Nitrin 5")
assert key("Dexter.60") == key("Dexter 60"), "a dot between a name and a number is a separator"


def stops(call, *args):
    try:
        call(*args)
    except SystemExit:
        return True
    return False


with tempfile.TemporaryDirectory() as tmp:
    def lexicon_file(name, content):
        path = Path(tmp) / name
        path.write_text(content, encoding="utf-8")
        return path

    assert "napa" in load_lexicon(lexicon_file("a.csv", "id,Medicine Name\n1,Napa\n2,Nexe\n"))
    assert "nexe" in load_lexicon(lexicon_file("b.csv", "Napa\nNexe\n"))
    assert stops(load_lexicon, lexicon_file("c.csv", "id,label\n1,Napa\n2,Nexe\n")), "a column of IDs"
    assert stops(load_lexicon, lexicon_file("d.csv", ""))
    assert stops(load_lexicon, lexicon_file("e.txt", "\n"))
    assert stops(predict.model_dir, str(Path(tmp) / "modle")), "a mistyped --model must not be ignored"

    here = os.getcwd()
    os.chdir(tmp)  # ./model must survive when the winner's trained weights are gone
    try:
        Path("model").mkdir()
        best = [dict(model="m", lexicon="full", tune_utility=1, policy="gated", tau=.3)]
        gone = [dict(name="m", kind="trocr", fine_tuned=True, run={})]
        assert stops(compare_models.export_winner, best, gone) and Path("model").is_dir()
    finally:
        os.chdir(here)

s = score({"a": "Napa", "b": "Nexe"}, {"a": "Napa", "b": "Napa"}, ["a", "b"], lex)
assert (s["exact"], s["dangerous"], s["utility"]) == (.5, .5, -2.0)
print("all checks passed")

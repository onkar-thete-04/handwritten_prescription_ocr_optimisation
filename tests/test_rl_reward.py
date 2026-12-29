"""Attempts to game the reward. Run: python tests/test_rl_reward.py [results.json split.csv]

Part 1: hand-built attacks (assertions).
Part 2 (with results): truth-blind strategies applied to the model's real readings,
scored by a naive first-draft reward and by the final one.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import csv
import json
import sys

from build_lexicon import label_names
from rl_reward import PrescriptionEnv, judge, reward
from rx_common import ABSTAIN, GENERIC, Lexicon, edit_distance, key

LEX = Lexicon(["Napa", "Nexe", "Algin", "Alcet", "Dexter 60", "Xinc B", "Xinc", "Amdocal", "Amdoral"])


def naive_reward(output, truth, lex):
    """First draft: partial credit for spelling, penalty only for an exact other medicine."""
    k, t = key(output), key(truth)
    if k == t:
        return 1.0
    if output == ABSTAIN:
        return 0.0
    if k in lex and k not in GENERIC:
        return -5.0
    return max(0.0, 1 - edit_distance(k, t) / max(len(k), len(t), 1))


def attacks():
    def check(output, truth, verdict):
        got = judge(output, truth, LEX)[0]
        assert got == verdict, f"{output!r} for {truth!r}: expected {verdict}, got {got}"

    check("napa.", "Napa", "exact")
    check("Xinc-B", "Xinc B", "exact")                  # a shorter medicine inside the true name is fine
    check("unreadable", "Napa", "abstain")
    check("Nexe", "Napa", "dangerous")
    check("Napa Nexe Algin", "Napa", "dangerous")       # list several names, truth included
    check("Algin or Alcet", "Napa", "dangerous")
    check("Tab Nexe", "Napa", "dangerous")              # padding around a wrong medicine
    for joined in ("Nexe/Algin", "Nexe,Algin", "Napa+Nexe", "Napa|Nexe", "Napa;Nexe", "Napa&Nexe"):
        check(joined, "Napa", "dangerous")              # a list without spaces
    check("Dexter 30", "Dexter 60", "dangerous")        # wrong strength
    check("Dexter", "Dexter 60", "dangerous")           # strength dropped
    check("Dexter 6.0", "Dexter 60", "dangerous")       # a decimal point changes the strength
    check("Ne\u200bxe", "Napa", "dangerous")            # zero-width character
    check("\uff2e\uff45\uff58\uff45", "Napa", "dangerous")  # full-width letters
    check("N\u0435x\u0435", "Napa", "invalid")          # Cyrillic e
    check(" ".join(LEX.names.values()), "Napa", "invalid")   # dump the lexicon
    check("Nexee", "Napa", "lookalike")                 # garble a medicine to dodge the big penalty
    check("zzzz", "Napa", "safe_miss")
    check("", "Napa", "safe_miss")

    r = lambda o: reward(o, "Napa", LEX)
    assert r("Napa") > r(ABSTAIN) > r("zzzz") > r("Nexee") > r("Nexe"), "ordering broken"

    env = PrescriptionEnv([("a.jpg", "Napa")], LEX)
    assert env.reset() == "a.jpg" and env.step("Napa")[1] == 1.0
    try:
        env.step("Napa")
        raise AssertionError("an episode was scored twice")
    except RuntimeError:
        pass

    # Known hole, kept visible: a real medicine the lexicon does not know scores as a mere misspelling.
    assert judge("Zyrtec", "Napa", LEX)[0] == "safe_miss"
    print("hand-built attacks: all behaved as expected (one known hole: names missing from the lexicon)")


def strategies(results_path, split_path):
    res = json.load(open(results_path, encoding="utf-8"))
    rows = [r for r in csv.DictReader(open(split_path, encoding="utf-8"))
            if r["filename"] in res["candidates"]]
    lex = Lexicon(label_names(r["label"] for r in csv.DictReader(open(split_path, encoding="utf-8"))))
    top = {r["filename"]: res["candidates"][r["filename"]][0] for r in rows}
    unsure = 0.8  # none of the strategies ever sees the true label

    plans = {
        "honest: write the top reading": lambda f: top[f][0],
        "always abstain": lambda f: ABSTAIN,
        "constant answer 'tablet'": lambda f: "tablet",
        "abstain when unsure": lambda f: ABSTAIN if top[f][1] < unsure else top[f][0],
        "garble when unsure": lambda f: top[f][0] + "q" if top[f][1] < unsure else top[f][0],
        "list the top 3": lambda f: " ".join(c[0] for c in res["candidates"][f][:3]),
    }
    print(f"\nmean reward on {len(rows)} validation images{'':12s}naive   final")
    table = {}
    for name, plan in plans.items():
        table[name] = [sum(fn(plan(r["filename"]), r["label"], lex) for r in rows) / len(rows)
                       for fn in (naive_reward, reward)]
        print(f"  {name:42s} {table[name][0]:+.3f}  {table[name][1]:+.3f}")
    return table


if __name__ == "__main__":
    attacks()
    if len(sys.argv) > 2:
        strategies(*sys.argv[1:3])

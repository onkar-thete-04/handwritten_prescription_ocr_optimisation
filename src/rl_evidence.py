"""Would RL have something to learn? Measured from saved top-5 readings; no GPU needed.

python src/rl_evidence.py rx_results/results/trocr-large-ft.json split.csv

GO RULE, written before this script was first run (the headline exact/dangerous scores
had been seen, the top-5 readings had not been analysed). On NEW names, all three:
  1. SIGNAL   the 5 readings earn different rewards on at least 15% of images
  2. HEADROOM the right name is among the 5 for at least 30% of wrong top readings
  3. NOT CHEAPLY AVAILABLE  lexicon reranking already recovers under half of that headroom
"""
import csv
import json
import sys

import numpy as np

from build_lexicon import label_names
from rl_reward import judge
from rx_common import ABSTAIN, Lexicon, decide, key

SIGNAL_MIN, HEADROOM_MIN, RERANK_MAX = 0.15, 0.30, 0.50


def main(results_path, split_path):
    res = json.load(open(results_path, encoding="utf-8"))
    rows = list(csv.DictReader(open(split_path, encoding="utf-8")))
    full = Lexicon(label_names(r["label"] for r in rows))
    partial = Lexicon(label_names(r["label"] for r in rows if r["split"] == "train"))
    tau = 0.3  # the threshold chosen on the tune half for this model

    out = {}
    for subset in ("val_seen", "val_unseen"):
        part = [r for r in rows if r["split"] == subset and r["filename"] in res["candidates"]]
        n = len(part)
        varied = wrong = recoverable = reranked = 0
        mass = []
        policy = {"raw top reading": 0.0, "lexicon reranking": 0.0, "best of the 5 (ceiling)": 0.0}
        for r in part:
            truth, cands = r["label"], res["candidates"][r["filename"]]
            values = [judge(text, truth, full)[1] for text, _ in cands]
            gated = decide(cands, full, "gated", tau)
            varied += len(set(values)) > 1
            policy["raw top reading"] += values[0]
            policy["lexicon reranking"] += judge(gated, truth, full)[1]
            policy["best of the 5 (ceiling)"] += max(values + [0.0])  # 0 = abstain
            if key(cands[0][0]) != key(truth):
                wrong += 1
                right = [p for text, p in cands if key(text) == key(truth)]
                if right:
                    recoverable += 1
                    reranked += key(gated) == key(truth)
                    mass.append(sum(right) / (sum(p for _, p in cands) or 1.0))
        out[subset] = dict(
            n=n, wrong_top=wrong, right_in_5=recoverable, reranking_recovers=reranked,
            signal=varied / n, headroom=recoverable / max(wrong, 1),
            rerank_share=reranked / max(recoverable, 1),
            weight_on_right=float(np.median(mass)) if mass else 0.0,
            mean_reward={k: v / n for k, v in policy.items()})

    for subset, m in out.items():
        print(f"\n{subset} (n={m['n']})")
        print(f"  wrong top reading: {m['wrong_top']}; right name among the 5: {m['right_in_5']} "
              f"({m['headroom']:.0%}); reranking already recovers {m['reranking_recovers']} of those")
        print(f"  images where the 5 readings earn different rewards: {m['signal']:.0%}")
        print(f"  median share of the model's weight on the right name when its top reading is wrong: "
              f"{m['weight_on_right']:.0%}")
        for name, value in m["mean_reward"].items():
            print(f"  mean reward, {name}: {value:+.3f}")

    u = out["val_unseen"]
    checks = {"SIGNAL": u["signal"] >= SIGNAL_MIN, "HEADROOM": u["headroom"] >= HEADROOM_MIN,
              "NOT CHEAPLY AVAILABLE": u["rerank_share"] < RERANK_MAX}
    print("\n" + "; ".join(f"{k}: {'pass' if v else 'FAIL'}" for k, v in checks.items()))
    print("VERDICT:", "run a small RL pilot" if all(checks.values()) else "do not run RL yet")

    # How much does the reward depend on the lexicon knowing every medicine?
    hidden = total = 0
    for r in rows:
        for text, _ in res["candidates"].get(r["filename"], [])[:1]:
            if text.upper() != ABSTAIN and judge(text, r["label"], full)[0] == "dangerous":
                total += 1
                hidden += judge(text, r["label"], partial)[0] != "dangerous"
    print(f"\nLexicon gap: of {total} dangerous top readings, a lexicon built from training names only "
          f"scores {hidden} as something milder.")


if __name__ == "__main__":
    main(*sys.argv[1:3])

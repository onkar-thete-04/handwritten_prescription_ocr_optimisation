"""Compare candidate models on the validation split and save the chosen one.

Selection rule, fixed before any result was seen:
  utility = exact rate - 5 x dangerous rate, averaged over seen and unseen names.
  Pick the (model, policy, threshold) with the highest utility on the TUNE half.
  Quote numbers from the REPORT half only.

Usage: python compare_models.py --data DIR [--external medicine.csv] [--only a,b] [--limit N]
"""
import argparse
import csv
import hashlib
import json
import shutil
import time
import traceback
from pathlib import Path

from build_lexicon import external_names, label_names
from rx_common import TAUS, Lexicon, decide, score

# name, model kind, Hugging Face id, fine-tuning settings (None = zero-shot). Cheapest useful first.
STAGES = [
    ("trocr-base-ft", "trocr", "microsoft/trocr-base-handwritten", dict(epochs=8, batch=16, lr=4e-5)),
    ("trocr-base-zero", "trocr", "microsoft/trocr-base-handwritten", None),
    ("qwen3vl-2b-zero", "qwen", "Qwen/Qwen3-VL-2B-Instruct", None),
    ("florence2-zero", "florence", "florence-community/Florence-2-large-ft", None),
    ("trocr-large-ft", "trocr", "microsoft/trocr-large-handwritten", dict(epochs=6, batch=8, lr=2e-5)),
    ("qwen3vl-2b-lora", "qwen", "Qwen/Qwen3-VL-2B-Instruct", dict(epochs=2, batch=4, lr=1e-4, accum=2)),
]
INFER_BATCH = {"trocr": 16, "qwen": 4, "florence": 8}
OUT = Path("results")


def read_split():
    with open("split.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def stamp(run):
    """Settings a saved result or model was made with, as one comparable string."""
    return json.dumps(run, sort_keys=True)


def run_stage(name, kind, source, ft, rows, img_dir, run):
    import torch
    import rx_models
    limit = run["limit"]
    pick = lambda s, h=None: [r for r in rows if r["split"] in s and (h is None or r["half"] == h)]
    train_rows, val_rows = pick(["train"]), pick(["val_seen", "val_unseen"])
    tune_rows = pick(["val_seen", "val_unseen"], "tune")
    if limit:
        train_rows, val_rows, tune_rows = train_rows[:limit], val_rows[:limit], tune_rows[:limit]
    items = lambda rs: [(str(img_dir / r["filename"]), r["label"]) for r in rs]
    meta = {"name": name, "kind": kind, "base": source, "fine_tuned": bool(ft), "settings": ft}
    adapter, model_source = None, source
    if ft:
        save = Path("models") / name
        start = time.time()
        done = save / "DONE"
        if not (done.exists() and done.read_text() == stamp(run)):
            done.unlink(missing_ok=True)
            rx_models.train(kind, source, items(train_rows), items(tune_rows), save, **ft)
            done.write_text(stamp(run))
        meta["train_minutes"] = (time.time() - start) / 60
        if kind == "qwen":
            adapter = str(save)
        else:
            model_source = str(save)
    model, proc = rx_models.load(kind, model_source, adapter)
    meta["params_millions"] = sum(p.numel() for p in model.parameters()) / 1e6
    paths = [p for p, _ in items(val_rows)]
    start = time.time()
    cands = rx_models.generate(kind, model, proc, paths, batch=INFER_BATCH[kind])
    meta["seconds_per_image"] = (time.time() - start) / len(paths)
    meta["candidates"] = {r["filename"]: c for r, c in zip(val_rows, cands)}
    for r, c in list(zip(val_rows, cands))[:6]:
        print(f"  sample {r['filename']}: truth={r['label']!r} read={c[0][0]!r} p={c[0][1]:.2f}")
    del model
    torch.cuda.empty_cache()
    return meta


def evaluate(results, rows, lexicons):
    """Tune thresholds on the tune half, score every option on the report half."""
    truth = {r["filename"]: r["label"] for r in rows}
    reference = lexicons["full"]
    table = []
    for res in results:
        cands = res["candidates"]
        part = {(s, h): [r["filename"] for r in rows if r["split"] == s and r["half"] == h and r["filename"] in cands]
                for s in ("val_seen", "val_unseen") for h in ("tune", "report")}
        if not all(part.values()):
            continue
        for lex_name, lex in lexicons.items():
            for policy in ("raw", "forced", "gated"):
                def utility(tau):
                    preds = {n: decide(c, lex, policy, tau) for n, c in cands.items()}
                    u = [score(preds, truth, part[(s, "tune")], reference)["utility"] for s in ("val_seen", "val_unseen")]
                    return sum(u) / 2, preds
                tau = max(TAUS, key=lambda t: utility(t)[0]) if policy == "gated" else 0.0
                tune_u, preds = utility(tau)
                for s in ("val_seen", "val_unseen"):
                    table.append(dict(model=res["name"], lexicon=lex_name, policy=policy, tau=tau, subset=s,
                                      tune_utility=tune_u, **score(preds, truth, part[(s, "report")], reference)))
    return table


def show(table):
    fmt = lambda r, k: f"{r[k]:.3f} [{r[k + '_lo']:.3f}-{r[k + '_hi']:.3f}]"
    lines = ["REPORT half. exact and dangerous with 95% bootstrap intervals",
             f"{'model':18s} {'lexicon':9s} {'policy':7s} {'tau':>4s} {'subset':10s} {'n':>4s} {'exact':>19s} "
             f"{'dangerous':>19s} {'safe':>5s} {'abst':>5s} {'CER':>5s} {'meds':>5s} {'tuneU':>6s}"]
    for r in table:
        lines.append(f"{r['model']:18s} {r['lexicon']:9s} {r['policy']:7s} {r['tau']:4.2f} {r['subset']:10s} "
                     f"{r['n']:4d} {fmt(r, 'exact'):>19s} {fmt(r, 'dangerous'):>19s} {r['safe_error']:5.3f} "
                     f"{r['abstain']:5.3f} {r['cer']:5.3f} {r['exact_medicines_only']:5.3f} {r['tune_utility']:6.3f}")
    return "\n".join(lines)


def export_winner(table, results):
    """Copy the chosen model to ./model with the settings predict.py needs."""
    best = max((r for r in table if r["lexicon"] == "full"), key=lambda r: r["tune_utility"])
    res = next(r for r in results if r["name"] == best["model"])
    out, weights = Path("model"), Path("models") / res["name"]
    done = weights / "DONE"
    if res["fine_tuned"] and not (done.exists() and done.read_text() == stamp(res["run"])):
        raise SystemExit(f"the trained weights for {res['name']} are not in {weights}; ./model was not touched. "
                         f"Delete {OUT / res['name']}.json to train it again.")
    shutil.rmtree(out, ignore_errors=True)
    cfg = dict(name=res["name"], kind=res["kind"], policy=best["policy"], tau=best["tau"],
               batch=INFER_BATCH[res["kind"]])
    if res["fine_tuned"]:
        shutil.copytree(weights, out, ignore=shutil.ignore_patterns("DONE"))
        if res["kind"] == "qwen":
            cfg.update(base=res["base"], adapter=True)
    else:
        out.mkdir()
        cfg["base"] = res["base"]
    (out / "model_config.json").write_text(json.dumps(cfg, indent=2))
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--external")
    ap.add_argument("--only", help="comma-separated stage names")
    ap.add_argument("--limit", type=int, help="smoke test on the first N rows")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    rows = read_split()
    img_dir = Path(args.data) / "Train_Set"

    external = list(external_names(args.external)) if args.external else []
    lexicons = {
        "full": Lexicon(label_names(r["label"] for r in rows) + external),
        "no_unseen": Lexicon(label_names(r["label"] for r in rows if r["split"] == "train") + external),
    }
    print({k: len(v) for k, v in lexicons.items()}, "external list:", args.external or "NONE")

    wanted = args.only.split(",") if args.only else [s[0] for s in STAGES]
    split_id = hashlib.sha1(Path("split.csv").read_bytes()).hexdigest()
    results, table = [], []
    for name, kind, source, ft in STAGES:
        path = OUT / f"{name}.json"
        run = dict(base=source, settings=ft, limit=args.limit, split=split_id)
        saved = json.loads(path.read_text()) if path.exists() else None
        if saved and saved.get("run") == run:
            print(f"{name}: reusing {path}")
            results.append(saved)
        elif name in wanted:
            print(f"\n=== {name} ===", flush=True)
            try:
                res = run_stage(name, kind, source, ft, rows, img_dir, run)
                res["run"] = run
            except Exception:  # one broken model must not lose the others
                traceback.print_exc()
                (OUT / f"{name}.error.txt").write_text(traceback.format_exc())
                continue
            path.write_text(json.dumps(res))
            results.append(res)
        else:
            continue
        table = evaluate(results, rows, lexicons)
        if table:
            print(show([r for r in table if r["model"] == name and r["lexicon"] == "full"]), flush=True)

    if not table:
        raise SystemExit("no results to score")
    with open(OUT / "leaderboard.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    cfg = export_winner(table, results)
    facts = [f"{r['name']}: {r['params_millions']:.0f}M params, {r['seconds_per_image']:.3f} s/image" for r in results]
    summary = "\n".join([show(table), "", *facts, "", f"CHOSEN: {json.dumps(cfg)}"])
    (OUT / "summary.txt").write_text(summary)
    print("\n" + summary)


if __name__ == "__main__":
    main()

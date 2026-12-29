"""python predict.py --images <DIR> --lexicon <FILE> --out preds.csv"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from rx_common import ABSTAIN, decide, load_lexicon

# Public Hugging Face repo holding the chosen model folder; used when ./model is absent.
DEFAULT_REPO = "OnkarThete/trocr-large-rx"
DEFAULT_REVISION = "f4cc6a720e6a8de4e4bebd8bc07670260a499ef1"  # the evaluated weights
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def model_dir(arg):
    local = Path(arg) if arg else Path(__file__).resolve().parent / "model"
    if (local / "model_config.json").exists():
        return local
    if arg:  # never swap a mistyped folder for the published model
        raise SystemExit(f"no model_config.json in {arg}")
    repo = os.environ.get("RX_MODEL_REPO") or DEFAULT_REPO
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo, revision=DEFAULT_REVISION if repo == DEFAULT_REPO else None))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", required=True)
    ap.add_argument("--lexicon", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", help="model folder (optional)")
    args = ap.parse_args()

    paths = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in IMAGE_TYPES)
    if not paths:
        raise SystemExit(f"No images in {args.images}")
    lex = load_lexicon(args.lexicon)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)  # fail now, not after hours of reading
    folder = model_dir(args.model)
    cfg = json.loads((folder / "model_config.json").read_text(encoding="utf-8"))

    from PIL import Image
    import rx_models
    if cfg["kind"] == "qwen":
        adapter = str(folder) if cfg.get("adapter") else None
        model, proc = rx_models.load("qwen", cfg["base"], adapter)
    else:
        model, proc = rx_models.load(cfg["kind"], cfg.get("base") or str(folder))
    batch = cfg.get("batch", 8)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "prediction"])
        for i in range(0, len(paths), batch):  # written group by group: a crash keeps what was read
            group, readable = paths[i:i + batch], []
            for p in group:
                try:
                    with Image.open(p) as im:
                        im.load()
                    readable.append(p)
                except OSError as exc:
                    print(f"cannot read {p.name}: {exc}")
            cands = rx_models.generate(cfg["kind"], model, proc, readable, batch=batch)
            preds = {p.name: decide(c, lex, cfg["policy"], cfg.get("tau", 0.0)) for p, c in zip(readable, cands)}
            w.writerows((p.name, preds.get(p.name, ABSTAIN)) for p in group)
            f.flush()
            print(f"{i + len(group)}/{len(paths)} images done", flush=True)
    print(f"wrote {len(paths)} rows to {args.out}")


if __name__ == "__main__":
    main()

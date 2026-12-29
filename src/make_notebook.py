"""Pack the scripts into one self-contained Kaggle notebook. Run: python src/make_notebook.py"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["rx_common.py", "rx_models.py", "predict.py", "build_lexicon.py", "compare_models.py",
         "step0_data_check.py", "make_split.py", "requirements.txt"]

SETUP = '''import os, subprocess, sys
ONLY = "trocr-large-ft"  # train just the chosen model; "" repeats the six-model comparison
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
CODE = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
os.chdir(CODE)
os.environ["PYTHONPATH"] = CODE  # lets every script import the others
os.environ["PYTHONUNBUFFERED"] = "1"

def run(cmd, cwd=CODE):
    """Run a shell command, show all its output, and stop the notebook if it fails."""
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, text=True, encoding="utf-8", errors="replace",
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait():
        raise RuntimeError(f"command failed (see output above): {cmd}")'''

INSTALL = '''run('pip install -q "transformers==4.57.6" "peft==0.17.1" "rapidfuzz>=3.9,<4"')
import torch
assert torch.cuda.is_available(), "No GPU: Settings -> Accelerator -> GPU T4, then Run All again"
print(torch.cuda.get_device_name(0))'''

FIND = '''from pathlib import Path
hits = sorted(Path("/kaggle/input").rglob("Train_Label.csv"))
assert hits, "Add the data: Add Input -> upload rx_data.zip as a dataset"
DATA = str(hits[0].parent)
ext = sorted(Path("/kaggle/input").rglob("medicine.csv"))
EXT = f'--external "{ext[0]}"' if ext else ""
print("data:", DATA, "| external brand list:", ext[0] if ext else "NONE (lexicon from training labels only)")'''

RUN = '''run(f'python step0_data_check.py "{DATA}"')
run(f'python make_split.py "{DATA}"')
run(f'python build_lexicon.py "{DATA}/Train_Label.csv" {EXT}')'''

SMOKE = '''# Short check of every model. Skipped when ONLY names a model.
import glob, shutil
if not ONLY:
    shutil.rmtree("smoke", ignore_errors=True)
    os.mkdir("smoke")
    for f in glob.glob("*.py") + ["split.csv"]:
        shutil.copy(f, "smoke")
    run(f'python compare_models.py --data "{DATA}" {EXT} --limit 32', cwd=f"{CODE}/smoke")
    failed = glob.glob("smoke/results/*.error.txt")
    print("MODELS THAT FAILED:", failed or "none")
    shutil.rmtree("smoke/models", ignore_errors=True)
    shutil.rmtree("smoke/model", ignore_errors=True)'''

COMPARE = '''only = f"--only {ONLY}" if ONLY else ""
run(f'python compare_models.py --data "{DATA}" {EXT} {only}')'''

CHECK = '''# The required interface on the test images (no labels involved), then pack the outputs.
run(f'python predict.py --images "{DATA}/Test_Set_500" --lexicon lexicon.txt --out preds.csv')
run("head -15 preds.csv")
run("cat results/summary.txt")
run("zip -qr rx_results.zip results preds.csv lexicon.txt split.csv")  # small: scores and predictions
run("zip -qr -0 rx_outputs.zip results model preds.csv lexicon.txt split.csv")  # includes the weights
import shutil
for folder in ("model", "models"):  # reached only if zipping worked; the weights are in the zip
    shutil.rmtree(folder, ignore_errors=True)
run("ls -lh rx_results.zip rx_outputs.zip preds.csv")'''


def cell(source, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def source_of(name):
    """The notebook writes every file into one flat folder; here they live at the root or in src/."""
    path = ROOT / name
    return (path if path.exists() else ROOT / "src" / name).read_text(encoding="utf-8")


def writer_cell():
    """One cell that creates every script, so none can be skipped."""
    files = ",\n".join(f"    {n!r}: {json.dumps(source_of(n))}" for n in FILES)
    return ("# Writes all project scripts to the working folder.\nFILES = {\n" + files + "\n}\n"
            "for name, text in FILES.items():\n"
            "    with open(os.path.join(CODE, name), 'w', encoding='utf-8') as f:\n"
            "        f.write(text)\n"
            "print('wrote', sorted(FILES))")


cells = [cell("# Task 1: compare models\nGPU T4, Internet on. Add your data, and optionally the "
              "CC0 dataset *Assorted Medicine Dataset of Bangladesh* for a realistic lexicon. "
              "Then Save Version -> Save & Run All. It trains only the chosen model (`ONLY` in the "
              "first code cell) and leaves rx_results.zip and rx_outputs.zip in Output.", "markdown"),
         cell(SETUP), cell(writer_cell()), cell(INSTALL), cell(FIND), cell(RUN), cell(SMOKE),
         cell(COMPARE), cell(CHECK)]
for i, c in enumerate(cells):
    c["id"] = f"cell-{i}"  # required by notebook format 4.5
nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}}
(ROOT / "notebooks" / "compare_models.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"notebooks/compare_models.ipynb: {len(cells)} cells")

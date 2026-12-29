"""Assemble the files of a Hugging Face Space. Run: python demo/build_space.py <OUTPUT_DIR>

Then upload it:  hf upload <user>/<space-name> <OUTPUT_DIR> . --repo-type space
Choose ZeroGPU hardware when creating the Space.
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["demo/app.py", "predict.py", "src/rx_common.py", "src/rx_models.py"]
CARD = """---
title: Handwritten Medicine Name Reader
emoji: 💊
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 5.50.0
python_version: "3.12"
app_file: app.py
---

Research demo. Not for dispensing or any clinical decision.
"""
REQUIREMENTS = "torch>=2.8\ntorchvision\ntransformers==4.57.6\nrapidfuzz>=3.9,<4\npillow>=10\nnumpy>=1.26\n"

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
for name in FILES:
    shutil.copy(ROOT / name, out / Path(name).name)
(out / "README.md").write_text(CARD, encoding="utf-8", newline="\n")
(out / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8", newline="\n")
print(f"wrote {len(FILES) + 2} files to {out}")

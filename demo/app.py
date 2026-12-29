"""Web demo: upload a crop of one handwritten medicine name and read it.

Run locally:  pip install -r demo/requirements.txt
              python demo/app.py
The same file runs on a Hugging Face ZeroGPU Space (see demo/build_space.py).
"""
import os
import sys
from pathlib import Path

try:  # present only on Hugging Face Spaces; must be imported before torch touches a GPU
    import spaces
    on_gpu = spaces.GPU
except ImportError:
    def on_gpu(fn):
        return fn

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "src")]  # repo layout or flat Space layout

import gradio as gr

import rx_models
from predict import model_dir
from rx_common import ABSTAIN, Lexicon, decide

TAU = 0.3  # the matching threshold chosen on validation
model, processor = rx_models.load("trocr", str(model_dir(os.environ.get("RX_MODEL_DIR"))))


@on_gpu
def read(image_path, names):
    if not image_path:
        raise gr.Error("Upload an image first.")
    candidates = rx_models.generate("trocr", model, processor, [image_path])[0]
    lexicon = Lexicon((names or "").splitlines())
    answer = decide(candidates, lexicon, "gated", TAU)
    if answer == ABSTAIN:
        note = "The system declined to name a medicine."
    elif not len(lexicon):
        note = "No name list given: this is the model's own reading, unchecked."
    elif answer.lower() in (name.lower() for name in lexicon.names.values()):
        note = "Matched to a name on your list."
    else:
        note = "Not on your list: this is the model's own reading, so check the spelling."
    return answer, note, [[text, f"{score:.2f}"] for text, score in candidates]


with gr.Blocks(title="Handwritten medicine name reader") as demo:
    gr.Markdown("# Handwritten medicine name reader\n"
                "Upload a tight crop of **one** handwritten medicine name.\n\n"
                "**Research demo. Do not use it for dispensing or any clinical decision:** "
                "it can read one medicine as a different one.")
    with gr.Row():
        with gr.Column():
            image = gr.Image(type="filepath", label="Handwritten name")
            names = gr.Textbox(lines=6, label="Medicine names to match against (optional, one per line)")
            button = gr.Button("Read", variant="primary")
        with gr.Column():
            answer = gr.Textbox(label="Answer")
            note = gr.Markdown()
            table = gr.Dataframe(headers=["Model's top readings", "Score"], interactive=False)
    button.click(read, [image, names], [answer, note, table], api_name="read")

if __name__ == "__main__":
    demo.launch()

# Handwritten Prescription OCR

Reads **one handwritten medicine name** from a cropped prescription image, using a fine-tuned TrOCR model.

**The problem:** not all mistakes are equal. A pharmacist can catch a misspelling, but a name misread as a
**different real medicine** can reach a patient. This project is built and scored around avoiding that second
mistake.

```bash
git clone https://github.com/onkar-thete-04/handwritten_prescription_ocr_optimisation.git
cd handwritten_prescription_ocr_optimisation
pip install -r requirements.txt
python predict.py --images <DIR> --lexicon <FILE> --out preds.csv
```

`--lexicon` is a text file with one medicine name per line, or a CSV with a column headed `name`,
`medicine name` or `brand name` (otherwise the first column is used). The program stops if it finds no names.
The output has columns `filename,prediction`;
`UNREADABLE` means the system declined to name a medicine. The first run downloads the model (2.2 GB) from
[Hugging Face](https://huggingface.co/OnkarThete/trocr-large-rx).

> **Research project. Not for dispensing or any clinical decision.** See [Limitations](#limitations).

## Demo

A small web app: upload an image, optionally paste a list of medicine names, and read the answer.

```bash
pip install -r demo/requirements.txt
python demo/app.py
```

Then open <http://127.0.0.1:7860>. `demo/build_space.py` assembles the same app as a Hugging Face Space.

## Results

On held-out validation images the model never trained on:

![Outcome of each validation image, for names seen and not seen in training](results/outcomes.png)

| Names | Images | Exact match | Different medicine | Character error rate |
|---|---|---|---|---|
| Seen in training | 199 | 93.5% [89.9, 96.5] | 2.5% [0.5, 5.0] | 4.2% |
| Never seen in training | 183 | 78.7% [72.7, 84.2] | 12.0% [7.1, 16.9] | 7.3% |

Brackets are 95% bootstrap intervals. Exact match ignores case, spacing and punctuation; the strength,
including any decimal point, must match. A right name with a wrong strength counts as a different medicine.
These figures assume the list of names contains the correct one.

### Sample outputs

The first examples of each kind in file order, not hand-picked:

| Written | Model read | Output | Result | Name seen in training |
|---|---|---|---|---|
| m-lucas 10 | m-lucas 10 | m-lucas 10 | Correct | yes |
| m-lucas 10 | mj-lucas 10 | m-lucas 10 | Correct | yes |
| Napro A Plus | Nafro A Plus | Napro A Plus | Correct | no |
| Tab. Epitra | Tab. Epetra | Tab. Epitra | Correct | no |
| Norium | Nonum | Nonum | Different medicine | no |
| ostalal Cex | ostocalax | ostocal | Different medicine | no |
| Tab. Neobean | Tab. Serbia | Tab. Serbia | Different medicine | no |
| Allcaron | Alcanon | Alcanon | Misspelled | no |
| Learxir | Leonxit | Leonxit | Misspelled | no |
| lecor | Lelox | UNREADABLE | Unreadable | no |

### Confusion matrix

With over a thousand names, a name-by-name matrix is almost empty, so this one is by letter:

![Which written letters are read as which other letters](results/character_confusions.png)

The most frequent slips are `r` read as `n`, `e` as `a`, `a` and `o` for each other, and `m` as `n`.

## How it works

1. **Read.** TrOCR-large-handwritten, fine-tuned on 3,742 images, returns its five best readings.
2. **Match.** A reading is changed to a name on the list only when one name is clearly closest and the model is
   confident enough. Otherwise the reading is kept, or the answer is `UNREADABLE`.

### Why this model

Six open-weight setups were compared on free Kaggle GPUs, ranked by a rule fixed before any result:
`exact - 5 x different-medicine`. Percentages are exact / different medicine. These six were scored before
wrong strengths counted as a different medicine, and their readings were not kept, so they are not recalculated:

| Setup | Seen names | New names |
|---|---|---|
| **TrOCR-large, fine-tuned** | 82.9 / 1.0 | 54.1 / 2.7 |
| TrOCR-base, fine-tuned | 91.0 / 2.0 | 60.1 / 5.5 |
| Qwen3-VL-2B with LoRA | 69.8 / 1.5 | 39.9 / 1.6 |
| Qwen3-VL-2B, as released | 51.8 / 4.0 | 49.2 / 3.8 |
| TrOCR-base, as released | 38.2 / 4.0 | 39.9 / 0.5 |
| Florence-2-large, as released | 38.2 / 4.5 | 38.8 / 2.2 |

The winner was then retrained with the same settings, and [Results](#results) use the stricter count, so the
figures there differ from this table. The margin over TrOCR-base is small and might not hold under that count.

### Reinforcement learning

An environment and reward were built that punish confusing medicines far more than misspelling them, and then
attacked to find loopholes. The measured verdict is **not to run RL yet**: simple reranking against the name
list already recovers most of what RL could learn. No RL training was run. See
[docs/RL_PLAN.md](docs/RL_PLAN.md).

## Limitations

- **New names are much riskier.** About 1 in 8 is read as a different medicine or strength, against 1 in 40
  for names seen in training.
- **A name missing from the list is the worst case.** For new names left off the list, exact match fell to
  47.0% and different-medicine errors rose to 34.4%.
- **Matching can make an error worse.** For one image written `Nexum Mups`, the model read `Serum Mups` and
  matching changed it to `Seruh Mups`; neither is what was written.
- **The name list is a stand-in.** None was provided, so it was built from the training labels. Some entries
  look like spelling variants of each other, which causes some errors and miscounts others.
- **The numbers are probably optimistic.** The data has no writer information, so one person's handwriting may
  appear in both training and validation.
- **Small samples.** The different-medicine rates rest on 5 and 22 images.
- **Comma decimals are misread.** `2,5` is compared as `25`, so write strengths in the list with a dot (`2.5`).
- **One name at a time.** It does not find names on a full prescription page.
- **Speed.** About 0.5 seconds per image on a Kaggle T4 GPU. CPU use works but is much slower.

## Project structure

```
├── predict.py          Command-line entry point
├── requirements.txt
├── src/                Model, matching, data preparation, comparison, RL and figures
├── notebooks/          Kaggle training notebook
├── data/               Where the dataset goes (not included)
├── demo/               Web demo
├── results/            Score tables, charts and the comparison log
├── tests/              Matching tests and reward attack tests
└── docs/               Write-up and RL plan
```

## Reproduce

The dataset was provided for an assessment and is not redistributed here. Put it in `data/` as described in
[data/README.md](data/README.md). Tested with Python 3.12.

```bash
python tests/test_rx.py
python tests/test_rl_reward.py
python tests/test_targets.py
python src/step0_data_check.py data
python src/make_split.py data
python src/build_lexicon.py data/Train_Label.csv
```

Training runs through `notebooks/compare_models.ipynb` on a Kaggle T4 with the dataset attached. It trains the
chosen model by default; set `ONLY = ""` to repeat the six-model comparison. Unzip its `rx_results.zip` into
`rx_results/` to recompute the RL evidence and the charts:

```bash
python src/rl_evidence.py rx_results/results/trocr-large-ft.json split.csv
python src/make_figures.py rx_results/results/trocr-large-ft.json split.csv
```

More detail on the metrics and how far to trust them: [docs/WRITEUP.md](docs/WRITEUP.md).

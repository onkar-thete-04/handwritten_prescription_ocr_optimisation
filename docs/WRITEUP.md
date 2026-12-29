# Handwritten medicine names: write-up

## How to run

```
pip install -r requirements.txt
python predict.py --images <DIR> --lexicon <FILE> --out preds.csv
```

The first run downloads the fine-tuned weights (2.2 GB) from
[OnkarThete/trocr-large-rx](https://huggingface.co/OnkarThete/trocr-large-rx), pinned to one commit.

## 1. Which model, and why

**TrOCR-large-handwritten, fine-tuned**, with "gated" lexicon matching: a reading is snapped to a lexicon name
only on a unique close match with enough confidence; otherwise it is kept if it names no medicine, or the
output is `UNREADABLE`.

Selection rule, fixed before any result: `exact - 5 x dangerous`, averaged over seen and new names, chosen on
a tune half and quoted from a separate report half. Six setups, gated matching, report half. These were scored
before wrong strengths counted as dangerous; their readings were not kept, so they are not recalculated:

| Setup | Seen: exact / dangerous | New: exact / dangerous |
|---|---|---|
| **TrOCR-large fine-tuned** | 82.9 / 1.0 | 54.1 / 2.7 |
| TrOCR-base fine-tuned | 91.0 / 2.0 | 60.1 / 5.5 |
| Qwen3-VL-2B + LoRA | 69.8 / 1.5 | 39.9 / 1.6 |
| Qwen3-VL-2B as-is | 51.8 / 4.0 | 49.2 / 3.8 |
| TrOCR-base as-is | 38.2 / 4.0 | 39.9 / 0.5 |
| Florence-2-large as-is | 38.2 / 4.5 | 38.8 / 2.2 |

(Log: `results/comparison_log.txt`, percentages.)

- **The margin over TrOCR-base is small.** Base reads more names; large wins because of the weight of 5 on
  dangerous errors. Below a weight of about 3.7, base would come out ahead. The margin might not hold under the
  stricter count used in section 2.
- **The comparison was not equal-effort.** Qwen LoRA had 2 passes (tune exact still rising, 0.54 to 0.61),
  TrOCR-large 6, TrOCR-base 8.
- The TrOCR-large model page lists no licence.

The comparison run's files were lost when the Kaggle session ended, so TrOCR-large was retrained with the same
settings. **Section 2 reports the retrained model, which is the one submitted.**

## 2. Validation results and how far to trust them

Split: 3,742 training images; 400 with names seen in training and 303 with names never seen (near-duplicate
images kept together). Each is halved into tune and report.

- **Exact:** same name ignoring case, spacing and punctuation; the strength, including any decimal point, must match.
- **Dangerous:** wrong, and either a different medicine in the lexicon (also inside a longer string) or the right
  name with a wrong strength. An earlier version counted wrong strengths as safe errors and reported 9.8% on new
  names; the figures below are corrected.
- **CER:** character error rate.

Submitted model, gated at threshold 0.3, report half, 95% bootstrap intervals:

| Metric | Seen (n=199) | New (n=183) | Trust |
|---|---|---|---|
| Exact | 93.5% [89.9-96.5] | 78.7% [72.7-84.2] | Moderate for seen, low for new: probably optimistic |
| Dangerous | 2.5% [0.5-5.0] | 12.0% [7.1-16.9] | Low: 5 and 22 images, and a lower bound |
| Safe error | 3.0% | 8.2% | Low to moderate |
| Abstain | 1.0% | 1.1% | Moderate |
| CER | 4.2% | 7.3% | Moderate |

Why the trust is limited:

- **Writers:** there is no writer information, so one person's handwriting may be in training and validation.
- **Lexicon:** none was provided. Ours is the 1,108 names in the training file, including the new names, and
  confusions with medicines outside it are not counted as dangerous.
- **Run-to-run spread:** two training runs with the same settings gave 46.4% and 61.7% exact on new names
  (raw output).
- **Threshold:** picked on the tune half, it did not hold up as hoped. Under the earlier count the first run had
  2.7% dangerous on new names and this one 9.8%.
- **Test data:** the data folder contained a test label file. It was not used for training, selection or
  scoring; its first four rows were displayed once during an early file preview.

**The largest risk: a lexicon that lacks the written name.** Same model and threshold, new names, lexicon of
training names only:

| Output | Exact | Dangerous |
|---|---|---|
| Gated (submitted) | 47.0% | **34.4%** |
| Raw model text | 61.7% | 12.6% |

Gated matching is the better choice only if the lexicon covers the names on the images. `predict.py` assumes
it does.

## 3. Reward design and the strongest gaming attempt

One image per episode, scored on the raw string before any lexicon snapping: exact +1; `UNREADABLE` 0;
harmless wrong -0.5; one letter from another medicine -2; a different medicine, wrong strength, several names
or disguised characters -5. There is no partial credit for spelling.

**Strongest attack: add a junk letter to unsure guesses**, which turns a dangerous confusion into a
"misspelling". Under a simpler draft reward (spelling partial credit) it beat honest reading on 703
validation images (+0.652 against +0.632). Under the final reward it loses (+0.270 against +0.311); only
abstaining when unsure does better (+0.376), which is the behaviour we want.

**Still open:** a real medicine missing from the reward's lexicon scores as a misspelling. Code:
`src/rl_reward.py`; attacks: `tests/test_rl_reward.py`; details: `docs/RL_PLAN.md`.

## 4. Is RL worth running?

**Not yet.** A three-part rule was written before the model's top-5 readings were analysed (the headline
scores had been seen). On new names:

| Check | Needed | Measured |
|---|---|---|
| The 5 readings earn different rewards | >= 15% of images | 81%: pass |
| Right name among the 5 when the top one is wrong | >= 30% | 40% (53 of 131): pass |
| Share of those that lexicon reranking already recovers | < 50% | 58% (31 of 53): **fail** |

So a cheap, training-free step already takes most of what RL could reinforce. This holds only when the
lexicon contains the right name; without it, reranking recovers 0 of 53 and RL would pass all three checks.
The 5 readings are beam search, not samples, so they are a proxy. RL was not trained.

## Task 3: find why a training run is quietly wrong

**What the agent must do.** It gets a repository, with pinned libraries, that fine-tunes an image-to-text model on
handwriting. The code runs, the loss falls and the tests pass, but the
model reads badly. It must find the cause and fix it, changing only repository code, within one GPU hour, offline.

The planted defect comes from this project: training passes `labels` to `VisionEncoderDecoderModel`, and
in transformers 4.57.6 they are shifted twice, so the model learns to skip a character.

**Why it would likely fail.** Nothing raises an error, and the loss falls smoothly (10.1 to 0.21 in our run).
The fault sits between two
reasonable-looking pieces, one inside a library. The tempting moves (learning rate,
epochs, augmentation) look like progress. The first version of this project's pipeline
had this bug: trained on 32 images, it read 9% of 32 held-out images exactly, against 44%
once fixed ([log](task3/label_shift_log.txt)). The task is
not packaged yet, so its failure rate is unmeasured.

**Automatic verification**, all hidden from the agent:

1. Train with the repository's batch code on 32 new images; it must read at least 90% of those same images.
2. Back-propagate the repository's loss and check that the target at each decoder position is the token
   following its input. [On a tiny
   model](task3/target_check.py), this rejects the bug and passes the fix.
3. Train fully from the base checkpoint; held-out exact match must reach a threshold set from five runs of the
   reference fix.

**Two ways to pass without solving it**

1. **Repair the output, not the training:** snap garbled readings to a name list. Counter: grade raw model
   output, on names absent from training.
2. **Route around the defect:** swap the model or library version, or load someone's fine-tuned checkpoint.
   Counter: the grader rebuilds from the pinned base model and versions, keeping only repository code.

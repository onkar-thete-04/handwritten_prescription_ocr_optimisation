# Task 2: RL environment, reward and fine-tuning plan

Model: TrOCR-large-handwritten after supervised fine-tuning. RL has **not** been run.

## Environment and reward (`src/rl_reward.py`)

One episode is one image. The observation is the image, the action is the string the model writes, and the
episode ends after one step. The reward uses the raw string, before lexicon snapping.

| Output | Reward |
|---|---|
| Exact name (case, spacing, punctuation ignored; strength must match) | +1.0 |
| `UNREADABLE` | 0.0 |
| Wrong, resembles no other medicine | -0.5 |
| Wrong, one letter from a different medicine | -2.0 |
| A different medicine, wrong strength, several names, Cyrillic or other disguised letters, over 40 characters | -5.0 |

No partial credit for spelling: it pays the model for near misses. A guess that could only be right or
dangerous is worth making only above 5/6 confidence. The reward and the Task 1 `dangerous` metric share one rule
for a wrong medicine or strength (`names_other_medicine` in `src/rx_common.py`); the reward also punishes
disguised and over-long strings.

## Trying to break it (`tests/test_rl_reward.py`)

Hand-built attacks (listing names, dumping the lexicon, padding, strength changes, zero-width, full-width and
Cyrillic characters, garbling) are asserted in the script. Truth-blind strategies on the model's real
readings, mean reward over 703 validation images:

| Strategy | Simpler draft reward | Final reward |
|---|---|---|
| Write the top reading | +0.632 | +0.311 |
| Always abstain | 0.000 | 0.000 |
| Always answer "tablet" | +0.161 | -0.468 |
| Abstain when confidence < 0.8 | +0.570 | +0.376 |
| **Add a junk letter when confidence < 0.8** | **+0.652** | +0.270 |
| List the top 3 | +0.330 | -1.563 |

Strongest attack: garbling unsure guesses. Under the draft (partial credit, penalty only for an exact other
medicine) it beat honest reading. Under the final reward only abstaining when unsure beats it, which is wanted.

**Still open:** a real medicine missing from the reward's lexicon scores as a misspelling. With a lexicon of
training names only, 3 of 53 dangerous top readings are scored as milder. Train with the largest medicine
list available.

## Is RL worth running? (`src/rl_evidence.py`)

Rule written before the top-5 readings were analysed (headline scores had been seen). On new names, all three:

| Check | Needed | Measured | Result |
|---|---|---|---|
| Signal: the 5 readings earn different rewards | >= 15% of images | 81% | pass |
| Headroom: right name among the 5 when the top one is wrong | >= 30% | 40% (53 of 131) | pass |
| Not cheaply available: share of that headroom lexicon reranking already recovers | < 50% | 58% (31 of 53) | **fail** |

**Verdict: do not run RL yet.** Other measurements:

- Mean reward on new names: top reading -0.297, lexicon reranking +0.078, best of the 5 +0.743. The last is a
  ceiling that uses the true label, so no method should be expected to reach it.
- The third check depends on the lexicon. If it lacks the right name, reranking recovers 0 of 53 and all
  three checks pass. So the verdict holds only when the lexicon at scoring time covers the names.
- Two supervised runs with the same settings gave 46% and 62% exact on new names (raw output). An RL gain has
  to exceed that run-to-run spread to be believed: compare at least 3 seeds.

Limits: the 5 readings come from beam search, not from sampling, so they are a proxy. Training images were not
measured; the model probably reproduces most of them, leaving RL nothing to learn there.

## Pipeline, if the verdict changes

Hyperparameters are untested starting points.

1. **Cheaper steps first:** a fuller medicine list, and stabler supervised training (fixed seeds, look at which
   epoch is kept, average over seeds). Re-run `rl_evidence.py` after each.
2. **Data:** hold out 15% of the training split (about 560 images, including all images of some names) from
   supervised training. This is the RL pool. Keep choosing on the tune half and report on the report half.
3. **Teach abstention:** the model has never been trained to write `UNREADABLE`, so sampling will not find it.
   Fine-tune briefly on pool-like images the model misreads, labelled `UNREADABLE`, mixed with correct ones.
4. **RL:** for each image sample k=8 readings (temperature 1.0). Advantage = reward minus the group mean.
   Loss = -mean(advantage x log-probability) + beta x KL to the frozen supervised model. Start with lr 2e-6,
   beta 0.1, 8 images per step, 3 epochs. This needs a short custom loop for the encoder-decoder. Reuse
   `trocr_targets` and do not pass `labels` to the model (the label double-shift found in Task 1).
5. **Watch every epoch, on the tune half:** exact, dangerous, abstain and invalid rates, one-letter look-alike
   rate, reward, KL.
6. **Stop** if dangerous exceeds the supervised model's rate, exact falls more than 2 points, abstain passes
   25%, or invalid output exceeds 1%. Keep RL only if dangerous falls across 3 seeds without those failures.

**Compute:** one free Kaggle T4. From 0.46 s per image for 5-beam reading, generation for the pool should take
minutes per epoch; training steps have not been timed.

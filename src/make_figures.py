"""Draw the result charts and the sample-output table from saved readings. No GPU or model needed.

Usage: python src/make_figures.py rx_results/results/trocr-large-ft.json split.csv
Writes results/outcomes.png, results/character_confusions.png and results/sample_outputs.md.
"""
import collections
import csv
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from build_lexicon import label_names
from rx_common import Lexicon, decide, key, outcome

TAU = 0.3  # the threshold chosen on the tune half for the submitted model
OUT = Path("results")
S = 2  # draw at double size so the images stay sharp
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"
# status colours: (outcome, label, fill, text on the fill)
OUTCOMES = [("exact", "Correct", "#0aac23", "#ffffff"),
            ("safe_error", "Misspelled", "#fbb315", "#0b0b0b"),
            ("abstain", "Unreadable", "#c2c2c2", "#0b0b0b"),
            ("dangerous", "Different medicine", "#dc3c3d", "#ffffff")]
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def font(size):
    return ImageFont.load_default(size=size * S)


def text(d, x, y, s, size=13, fill=INK, anchor="la"):
    d.text((x * S, y * S), s, font=font(size), fill=fill, anchor=anchor)


def box(d, x0, y0, x1, y1, fill, radius=0):
    d.rounded_rectangle([x0 * S, y0 * S, x1 * S, y1 * S], radius=radius * S, fill=fill)


def canvas(w, h):
    img = Image.new("RGB", (w * S, h * S), SURFACE)
    return img, ImageDraw.Draw(img)


def outcome_chart(shares, counts):
    img, d = canvas(820, 270)
    text(d, 24, 18, "What happens to each image", 19)
    text(d, 24, 46, "Held-out validation, report half. Submitted model with gated matching.", 13, MUTED)
    x = 24
    for _, label, fill, _ink in OUTCOMES:
        box(d, x, 76, x + 12, 88, fill, 2)
        text(d, x + 18, 82, label, 13, MUTED, "lm")
        x += 40 + d.textlength(label, font=font(13)) / S
    left, right = 180, 796
    for row, (subset, title) in enumerate((("val_seen", "Names seen in training"),
                                           ("val_unseen", "Names never seen"))):
        y = 112 + row * 70
        text(d, 24, y + 12, title, 13, INK, "lm")
        text(d, 24, y + 30, f"{counts[subset]} images", 12, MUTED, "lm")
        x = left
        for name, _, fill, ink in OUTCOMES:
            share = shares[subset][name]
            width = share * (right - left)
            if width <= 0:
                continue
            box(d, x, y, x + max(width - 2, 1), y + 42, fill, 3)
            if width > 44:
                text(d, x + width / 2 - 1, y + 21, f"{share:.1%}", 13, ink, "mm")
            x += width
        rest = "   ".join(f"{label.lower()} {shares[subset][n]:.1%}" for n, label, *_ in OUTCOMES[1:])
        text(d, right, y + 48, rest, 11, MUTED, "ra")
    img.save(OUT / "outcomes.png")


def substitutions(truth, read):
    """Letters swapped for other letters in the cheapest alignment of the two strings."""
    rows, cols = len(truth) + 1, len(read) + 1
    cost = [[i + j if 0 in (i, j) else 0 for j in range(cols)] for i in range(rows)]
    for i in range(1, rows):
        for j in range(1, cols):
            cost[i][j] = min(cost[i - 1][j] + 1, cost[i][j - 1] + 1,
                             cost[i - 1][j - 1] + (truth[i - 1] != read[j - 1]))
    i, j, out = len(truth), len(read), []
    while i and j:
        if cost[i][j] == cost[i - 1][j - 1] + (truth[i - 1] != read[j - 1]):
            if truth[i - 1] != read[j - 1]:
                out.append((truth[i - 1], read[j - 1]))
            i, j = i - 1, j - 1
        elif cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return out


def confusion_chart(pairs, images, top=14):
    involved = collections.Counter()
    for (a, b), n in pairs.items():
        involved[a] += n
        involved[b] += n
    chars = sorted(c for c, _ in sorted(involved.items(), key=lambda kv: (-kv[1], kv[0]))[:top])
    biggest = max(pairs[(a, b)] for a in chars for b in chars)
    cell, left, up = 34, 96, 118
    width = max(left + cell * len(chars) + 24, 620)
    img, d = canvas(width, up + cell * len(chars) + 46)
    shown = sum(pairs[(a, b)] for a in chars for b in chars)
    text(d, 24, 18, "Which letters get confused", 19)
    text(d, 24, 46, f"Letter substitutions in the raw readings of {images} validation images.", 13, MUTED)
    text(d, 24, 64, f"The {len(chars)} most involved characters: {shown} of {sum(pairs.values())} substitutions.", 13, MUTED)
    text(d, left + cell * len(chars) / 2, up - 24, "read as", 12, MUTED, "ms")
    text(d, 24, up + cell * len(chars) / 2, "written", 12, MUTED, "lm")
    for i, a in enumerate(chars):
        text(d, left - 12, up + i * cell + cell / 2, a, 14, INK, "mm")
        text(d, left + i * cell + cell / 2, up - 10, a, 14, INK, "mm")
        for j, b in enumerate(chars):
            n = pairs[(a, b)]
            x, y = left + j * cell, up + i * cell
            step = min(int(n / biggest * (len(BLUES) - 1) + 0.999), len(BLUES) - 1) if n else None
            box(d, x + 1, y + 1, x + cell - 1, y + cell - 1, BLUES[step] if n else "#f4f4f4", 3)
            if n:
                text(d, x + cell / 2, y + cell / 2, str(n), 12, "#ffffff" if step >= 3 else INK, "mm")
    text(d, 24, up + cell * len(chars) + 18, "Darker means more often. Grey means never.", 12, MUTED)
    img.save(OUT / "character_confusions.png")


def sample_table(rows, readings, outputs, lex):
    """The first examples of each kind in file order, so nothing is hand-picked."""
    wanted = [("val_seen", "exact", 2), ("val_unseen", "exact", 2), ("val_unseen", "dangerous", 3),
              ("val_unseen", "safe_error", 2), ("val_unseen", "abstain", 1)]
    label = {name: title for name, title, *_ in OUTCOMES}
    lines = ["| Written | Model read | Output | Result | Name seen in training |", "|---|---|---|---|---|"]
    cell = lambda s: s.replace("|", "\\|")
    for subset, kind, k in wanted:
        hits = [r for r in rows if r["split"] == subset and r["half"] == "report"
                and outcome(outputs[r["filename"]], r["label"], lex) == kind]
        for r in sorted(hits, key=lambda r: r["filename"])[:k]:
            lines.append(f"| {cell(r['label'])} | {cell(readings[r['filename']][0][0])} "
                         f"| {cell(outputs[r['filename']])} | {label[kind]} "
                         f"| {'yes' if subset == 'val_seen' else 'no'} |")
    (OUT / "sample_outputs.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main(results_path, split_path):
    with open(results_path, encoding="utf-8") as f:
        readings = json.load(f)["candidates"]
    with open(split_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    lex = Lexicon(label_names(r["label"] for r in rows))
    val = [r for r in rows if r["split"] != "train"]
    outputs = {r["filename"]: decide(readings[r["filename"]], lex, "gated", TAU) for r in val}
    OUT.mkdir(exist_ok=True)

    shares, counts = {}, {}
    for subset in ("val_seen", "val_unseen"):
        part = [r for r in val if r["split"] == subset and r["half"] == "report"]
        got = collections.Counter(outcome(outputs[r["filename"]], r["label"], lex) for r in part)
        counts[subset] = len(part)
        shares[subset] = {name: got[name] / len(part) for name, *_ in OUTCOMES}
        print(subset, counts[subset], {k: f"{v:.1%}" for k, v in shares[subset].items()})
    outcome_chart(shares, counts)

    pairs = collections.Counter()
    for r in val:
        pairs.update(substitutions(key(r["label"]), key(readings[r["filename"]][0][0])))
    confusion_chart(pairs, len(val))
    print("substitutions:", sum(pairs.values()), "most common:", pairs.most_common(6))

    sample_table(rows, readings, outputs, lex)

    # figures quoted in the README's limitations
    wrong = [r for r in val if r["half"] == "report"
             and outcome(outputs[r["filename"]], r["label"], lex) == "dangerous"]
    print("dangerous on report half:", len(wrong))


if __name__ == "__main__":
    main(*sys.argv[1:3])

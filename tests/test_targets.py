"""The training targets must be shifted exactly once. Run: python tests/test_targets.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from rx_models import trocr_targets

START, EOS, PAD = 2, 3, 1
inputs, labels = trocr_targets([[5, 6, 7], [8]], START, EOS, PAD)
assert inputs == [[START, 5, 6, 7], [START, 8, PAD, PAD]], inputs
assert labels == [[5, 6, 7, EOS], [8, EOS, -100, -100]], labels

inputs, labels = trocr_targets([[5, 6, 7, 8]], START, EOS, PAD, max_len=3)  # long names are cut, EOS kept
assert inputs == [[START, 5, 6]] and labels == [[5, 6, EOS]], (inputs, labels)
print("all checks passed")

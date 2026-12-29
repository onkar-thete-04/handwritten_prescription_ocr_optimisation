"""Grader check 2 of the Task 3 proposal, tried on a tiny random model (CPU, no download).

Usage: python docs/task3/target_check.py

With cross-entropy, the only negative entry of d(loss)/d(logits) at a position is that position's
target. So the targets can be read back however the repository computes its loss.
"""
import torch
import transformers as tf

torch.manual_seed(0)
START, PAD, EOS = 0, 1, 2
enc = tf.ViTConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64,
                   image_size=32, patch_size=8)
dec = tf.TrOCRConfig(vocab_size=40, d_model=32, decoder_layers=1, decoder_attention_heads=2,
                     decoder_ffn_dim=64, cross_attention_hidden_size=32, max_position_embeddings=32)
cfg = tf.VisionEncoderDecoderConfig.from_encoder_decoder_configs(enc, dec)
cfg.decoder_start_token_id, cfg.pad_token_id = START, PAD
model = tf.VisionEncoderDecoderModel(config=cfg).train()

pixels = torch.randn(2, 3, 32, 32)
texts = [[5, 6, 7, 8, 9], [10, 11, 12]]  # token ids of two names


def buggy_loss():
    labels = torch.tensor([[5, 6, 7, 8, 9, EOS], [10, 11, 12, EOS, -100, -100]])
    return model(pixel_values=pixels, labels=labels).loss


def fixed_loss():
    inputs = torch.tensor([[START, 5, 6, 7, 8, 9], [START, 10, 11, 12, PAD, PAD]])
    labels = torch.tensor([[5, 6, 7, 8, 9, EOS], [10, 11, 12, EOS, -100, -100]])
    logits = model(pixel_values=pixels, decoder_input_ids=inputs).logits
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100)


def check(step):
    """True if every target is the token that follows its decoder input (EOS at the end)."""
    seen = {}

    def before(module, args, kwargs):
        seen["inputs"] = kwargs["input_ids"].detach()

    def after(module, args, output):
        output.logits.retain_grad()
        seen["logits"] = output.logits

    hooks = [model.decoder.register_forward_pre_hook(before, with_kwargs=True),
             model.decoder.register_forward_hook(after)]
    model.zero_grad()
    step().backward()
    for h in hooks:
        h.remove()
    grad, inputs = seen["logits"].grad, seen["inputs"]
    active = grad.abs().sum(-1) > 0
    target = grad.argmin(-1)
    for row in range(len(texts)):
        positions = active[row].nonzero().flatten().tolist()
        following = inputs[row].tolist()[1:] + [EOS]
        wanted = [EOS if i == positions[-1] else following[i] for i in positions]
        if target[row, positions].tolist() != wanted or len(positions) != len(texts[row]) + 1:
            return False
    return True


buggy, fixed = check(buggy_loss), check(fixed_loss)
print("transformers", tf.__version__)
print("labels passed to the model   -> check", "PASSES" if buggy else "FAILS")
print("targets shifted exactly once -> check", "PASSES" if fixed else "FAILS")
assert not buggy and fixed

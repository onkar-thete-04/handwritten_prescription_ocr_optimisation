"""Load, fine-tune and run the candidate models. Needs a GPU to be practical."""
import math
import random
from pathlib import Path

import torch
from PIL import Image

PROMPT = ("This image is one handwritten medicine name cropped from a prescription. "
          "Reply with only the name, spelled exactly as written.")
QWEN_SIDE = 448
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32


def open_image(path, side=None):
    img = Image.open(path).convert("RGB")
    return img.resize((side, side), Image.BICUBIC) if side else img


def load(kind, source, adapter=None):
    """kind: trocr | qwen | florence. Returns (model, processor)."""
    import transformers as tf
    if kind == "trocr":
        proc = tf.TrOCRProcessor.from_pretrained(source)
        model = tf.VisionEncoderDecoderModel.from_pretrained(source)
        if model.config.decoder_start_token_id is None:
            model.config.decoder_start_token_id = proc.tokenizer.eos_token_id
        model.config.pad_token_id = proc.tokenizer.pad_token_id
    elif kind == "qwen":
        proc = tf.AutoProcessor.from_pretrained(source)
        model = tf.Qwen3VLForConditionalGeneration.from_pretrained(source, dtype=DTYPE, attn_implementation="sdpa")
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter)
    elif kind == "florence":
        proc = tf.AutoProcessor.from_pretrained(source)
        model = tf.Florence2ForConditionalGeneration.from_pretrained(source, dtype=DTYPE)
    else:
        raise ValueError(f"unknown model kind {kind}")
    return model.to(DEVICE).eval(), proc


def _qwen_text(proc):
    msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    return proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate(kind, model, proc, paths, batch=8, beams=5):
    """For each image: [(text, probability)] best first (beam search n-best)."""
    model.eval()
    out = []
    for i in range(0, len(paths), batch):
        chunk = paths[i:i + batch]
        kw = dict(num_beams=beams, num_return_sequences=beams, max_new_tokens=20,
                  output_scores=True, return_dict_in_generate=True, do_sample=False)
        if kind == "trocr":
            pix = proc(images=[open_image(p) for p in chunk], return_tensors="pt").pixel_values
            res = model.generate(pix.to(DEVICE, next(model.parameters()).dtype), **kw)
            texts = proc.batch_decode(res.sequences, skip_special_tokens=True)
        elif kind == "qwen":
            proc.tokenizer.padding_side = "left"
            inputs = proc(text=[_qwen_text(proc)] * len(chunk), images=[open_image(p, QWEN_SIDE) for p in chunk],
                          padding=True, return_tensors="pt").to(DEVICE)
            res = model.generate(**inputs, **kw)
            texts = proc.batch_decode(res.sequences[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        else:
            inputs = proc(text=["<OCR>"] * len(chunk), images=[open_image(p) for p in chunk],
                          return_tensors="pt").to(DEVICE, DTYPE)
            res = model.generate(**inputs, **kw)
            texts = proc.batch_decode(res.sequences, skip_special_tokens=True)
        scores = getattr(res, "sequences_scores", None)  # greedy search (beams=1) has none
        probs = scores.float().exp().tolist() if scores is not None else [1.0] * len(texts)
        for j in range(len(chunk)):
            pairs = [(texts[j * beams + b].strip(), probs[j * beams + b]) for b in range(beams)]
            out.append(sorted(pairs, key=lambda x: -x[1]))
    return out


def trocr_targets(token_lists, start, eos, pad, max_len=24):
    """Decoder inputs and targets, shifted exactly once: input [start, t1..tn] -> target [t1..tn, eos]."""
    seqs = [list(t[:max_len - 1]) + [eos] for t in token_lists]
    width = max(map(len, seqs))
    inputs = [[start] + s[:-1] + [pad] * (width - len(s)) for s in seqs]
    labels = [s + [-100] * (width - len(s)) for s in seqs]
    return inputs, labels


def train(kind, source, items, val_items, save_dir, epochs, batch, lr, accum=1):
    """items: [(path, label)]. Keeps the epoch with the best raw exact match on val_items."""
    from torchvision import transforms
    from transformers import get_linear_schedule_with_warmup
    from rx_common import key

    random.seed(0)
    torch.manual_seed(0)
    augment = transforms.RandomAffine(degrees=4, translate=(.03, .03), scale=(.9, 1.05), shear=4, fill=255)
    model, proc = load(kind, source)
    if kind == "qwen":
        from peft import LoraConfig, get_peft_model
        model.config.use_cache = False
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
        proc.tokenizer.padding_side = "right"
        prompt = _qwen_text(proc)
        dummy = Image.new("RGB", (QWEN_SIDE, QWEN_SIDE), "white")
        prompt_len = proc(text=[prompt], images=[dummy], return_tensors="pt").input_ids.shape[1]

    def make_batch(chunk):
        images = [augment(open_image(p, QWEN_SIDE if kind == "qwen" else None)) for p, _ in chunk]
        if kind == "trocr":
            pix = proc(images=images, return_tensors="pt").pixel_values
            # Do NOT pass labels to VisionEncoderDecoderModel: transformers 4.57 shifts them
            # in the wrapper and again in the loss, which teaches the model to skip characters.
            tokens = proc.tokenizer([t for _, t in chunk], add_special_tokens=False).input_ids
            inputs, labels = trocr_targets(tokens, model.config.decoder_start_token_id,
                                           proc.tokenizer.eos_token_id, model.config.pad_token_id)
            return {"pixel_values": pix.to(DEVICE), "decoder_input_ids": torch.tensor(inputs, device=DEVICE),
                    "labels": torch.tensor(labels, device=DEVICE)}
        proc.tokenizer.padding_side = "right"
        inputs = proc(text=[prompt + t + "<|im_end|>" for _, t in chunk], images=images,
                      padding=True, return_tensors="pt")
        labels = inputs.input_ids.clone()
        labels[:, :prompt_len] = -100
        labels[inputs.attention_mask == 0] = -100
        inputs["labels"] = labels
        return inputs.to(DEVICE)

    def batch_loss(data):
        if kind != "trocr":
            return model(**data).loss
        labels = data.pop("labels")
        logits = model(**data).logits.float()
        return torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    steps = math.ceil(len(items) / batch / accum) * epochs
    sched = get_linear_schedule_with_warmup(opt, steps // 10, steps)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    best = -1.0
    for epoch in range(epochs):
        model.train()
        order = random.sample(items, len(items))
        total, n_batches = 0.0, math.ceil(len(order) / batch)
        for step in range(n_batches):
            with torch.autocast(DEVICE, dtype=DTYPE, enabled=DEVICE == "cuda"):
                loss = batch_loss(make_batch(order[step * batch:(step + 1) * batch]))
            if epoch == 0 and step == 0:
                print(f"  first-batch loss {loss.item():.3f}", flush=True)
                if kind == "trocr" and loss.item() > 7:  # ~10 is what misaligned targets give
                    raise RuntimeError("first-batch loss too high: check the decoder targets")
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss is {loss.item()} at epoch {epoch} step {step}")
            scaler.scale(loss / accum).backward()
            total += loss.item()
            if (step + 1) % accum == 0 or step + 1 == n_batches:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sched.step()
        if kind == "qwen":
            model.config.use_cache = True
        preds = generate(kind, model, proc, [p for p, _ in val_items], batch=batch, beams=1)
        acc = sum(key(c[0][0]) == key(t) for c, (_, t) in zip(preds, val_items)) / len(val_items)
        print(f"  epoch {epoch + 1}/{epochs} loss {total / n_batches:.4f} tune exact {acc:.3f}", flush=True)
        if kind == "qwen":
            model.config.use_cache = False
        if acc > best:
            best = acc
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            model.save_pretrained(save_dir)
            proc.save_pretrained(save_dir)
    del model
    torch.cuda.empty_cache()
    return best

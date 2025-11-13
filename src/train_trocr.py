# src/train_trocr.py
#!/usr/bin/env python3
"""
Train TrOCR (VisionEncoderDecoderModel) on line-crops.

This script auto-adapts to your GPU memory:
 - Detects CUDA and GPU VRAM and picks safe defaults.
 - Enables fp16 if CUDA present.
 - Enables gradient checkpointing.
 - Attempts 8-bit loading with bitsandbytes if available (optional).
 - Resizes images to a GPU-appropriate resolution in collate_fn.
 - Keeps Seq2SeqTrainingArguments backward-compatible.

Usage:
accelerate launch src/train_trocr.py --train_csv data/trocr_lines/train.csv --val_csv data/trocr_lines/val.csv --output_dir experiments/trocr_training
"""
import argparse
import os
import inspect
import math
import numpy as np
from PIL import Image

# core HF imports
from datasets import load_dataset, Dataset
from transformers import (
    VisionEncoderDecoderModel,
    TrOCRProcessor,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

# optional imports
try:
    import torch
except Exception:
    torch = None

# Try import bitsandbytes (optional, speeds memory / 8-bit)
try:
    import bitsandbytes as bnb  # type: ignore
    BNB_AVAILABLE = True
except Exception:
    BNB_AVAILABLE = False

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--train_csv', required=True)
    p.add_argument('--val_csv', required=True)
    p.add_argument('--model_name', default='microsoft/trocr-base-printed')
    p.add_argument('--output_dir', default='experiments/trocr_training')
    p.add_argument('--per_device_train_batch_size', type=int, default=None)  # None => auto
    p.add_argument('--per_device_eval_batch_size', type=int, default=None)
    p.add_argument('--num_train_epochs', type=int, default=15)
    p.add_argument('--learning_rate', type=float, default=5e-5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--force_cpu', action='store_true', help="Force CPU (no CUDA)")
    p.add_argument('--force_small', action='store_true', help="Force smallest settings (for tiny GPUs)")
    return p.parse_args()

def get_gpu_info():
    """
    Return a tuple (cuda_available:bool, total_mem_mb:int or None, device_name:str or None)
    """
    if torch is None:
        return False, None, None
    if not torch.cuda.is_available():
        return False, None, None
    try:
        dev = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(dev)
        total_mb = int(props.total_memory / (1024 ** 2))
        name = props.name
        return True, total_mb, name
    except Exception:
        return True, None, None

def choose_defaults(total_mem_mb, force_small=False):
    """
    Return dict with chosen defaults:
      - train_batch, eval_batch, grad_accum, img_size, fp16
    """
    # Conservative default mapping (safe for small VRAM)
    if force_small:
        return dict(train_batch=1, eval_batch=1, grad_accum=8, img_size=(384, 64), fp16=True)

    # If we don't know memory, pick safe defaults
    if total_mem_mb is None:
        return dict(train_batch=1, eval_batch=1, grad_accum=4, img_size=(384, 64), fp16=True)

    # Heuristics
    if total_mem_mb >= 24000:
        # big GPU (A100 / 24GB+)
        return dict(train_batch=16, eval_batch=8, grad_accum=1, img_size=(1024, 128), fp16=True)
    if total_mem_mb >= 16000:
        return dict(train_batch=8, eval_batch=4, grad_accum=2, img_size=(800, 128), fp16=True)
    if total_mem_mb >= 8000:
        return dict(train_batch=4, eval_batch=2, grad_accum=4, img_size=(640, 96), fp16=True)
    if total_mem_mb >= 4000:
        return dict(train_batch=2, eval_batch=1, grad_accum=8, img_size=(512, 80), fp16=True)
    # Very small GPUs (<= ~4GB)
    return dict(train_batch=1, eval_batch=1, grad_accum=16, img_size=(384, 64), fp16=True)

def load_image(path):
    # lazy image loader
    return Image.open(path).convert("RGB")

def build_seq2seq_args(output_dir: str, **user_kwargs):
    """
    Build Seq2SeqTrainingArguments in a backward-compatible way.
    Only pass kwargs that exist in the Seq2SeqTrainingArguments constructor.
    """
    sig = inspect.signature(Seq2SeqTrainingArguments)
    valid_params = set(sig.parameters.keys())

    defaults = {
        "output_dir": output_dir,
        "per_device_train_batch_size": user_kwargs.get("per_device_train_batch_size", 1),
        "per_device_eval_batch_size": user_kwargs.get("per_device_eval_batch_size", 1),
        "predict_with_generate": user_kwargs.get("predict_with_generate", True),
        "num_train_epochs": user_kwargs.get("num_train_epochs", 3),
        "learning_rate": user_kwargs.get("learning_rate", 5e-5),
        "save_total_limit": user_kwargs.get("save_total_limit", 3),
        "logging_steps": user_kwargs.get("logging_steps", 100),
        "save_steps": user_kwargs.get("save_steps", 500),
        "fp16": user_kwargs.get("fp16", True),
        "remove_unused_columns": user_kwargs.get("remove_unused_columns", False),
        "push_to_hub": user_kwargs.get("push_to_hub", False),
        # gradient_accumulation_steps may or may not be accepted depending on transformers version
        "gradient_accumulation_steps": user_kwargs.get("gradient_accumulation_steps", 1),
    }

    if "evaluation_strategy" in valid_params:
        defaults["evaluation_strategy"] = user_kwargs.get("evaluation_strategy", "steps")
    if "eval_steps" in valid_params:
        defaults["eval_steps"] = user_kwargs.get("eval_steps", 500)
    if "logging_strategy" in valid_params:
        defaults["logging_strategy"] = user_kwargs.get("logging_strategy", "steps")

    safe_kwargs = {k: v for k, v in defaults.items() if k in valid_params}
    return Seq2SeqTrainingArguments(**safe_kwargs)

def main():
    args = parse_args()

    # GPU detection
    cuda_available, total_mem_mb, gpu_name = get_gpu_info()
    if args.force_cpu:
        cuda_available = False
        total_mem_mb = None
        gpu_name = None

    print("CUDA available:", cuda_available, "GPU:", gpu_name, "Total VRAM (MB):", total_mem_mb)
    defaults = choose_defaults(total_mem_mb, force_small=args.force_small)

    # If user provided explicit sizes, override auto choices
    train_bs = args.per_device_train_batch_size if args.per_device_train_batch_size is not None else defaults['train_batch']
    eval_bs = args.per_device_eval_batch_size if args.per_device_eval_batch_size is not None else defaults['eval_batch']
    grad_accum = defaults['grad_accum']
    img_size = defaults['img_size']
    use_fp16 = defaults['fp16'] and cuda_available

    print(f"Using settings -> train_bs: {train_bs}, eval_bs: {eval_bs}, grad_accum: {grad_accum}, img_size: {img_size}, fp16: {use_fp16}")

    # Processor
    processor = TrOCRProcessor.from_pretrained(args.model_name)

    # Try to load model in 8-bit if bitsandbytes available (can save memory)
    model = None
    if BNB_AVAILABLE and cuda_available:
        try:
            print("Attempting to load model in 8-bit (bitsandbytes)...")
            # load_in_8bit & device_map require accelerate/bnb support; may throw if unsupported on Windows local.
            model = VisionEncoderDecoderModel.from_pretrained(args.model_name, load_in_8bit=True, device_map="auto")
            print("Loaded model with load_in_8bit=True (bitsandbytes).")
        except Exception as e:
            print("8-bit load failed or unsupported in this environment:", e)
            model = None

    if model is None:
        # Normal load (will allocate on default device)
        # If CUDA available, the training run via accelerate will place model properly
        print("Loading model normally (no 8-bit).")
        model = VisionEncoderDecoderModel.from_pretrained(args.model_name)

    # sync tokenizer/generation tokens
    model.config.eos_token_id = processor.tokenizer.eos_token_id
    model.config.decoder_start_token_id = (
        processor.tokenizer.cls_token_id
        if hasattr(processor.tokenizer, 'cls_token_id')
        else processor.tokenizer.bos_token_id
    )

    # Enable gradient checkpointing to reduce activation memory (slower but memory saving)
    try:
        model.gradient_checkpointing_enable()
        print("Gradient checkpointing enabled.")
    except Exception:
        pass

    # load datasets from CSV
    data_files = {"train": args.train_csv, "validation": args.val_csv}
    ds = load_dataset('csv', data_files=data_files)
    train_ds = ds['train']
    val_ds = ds['validation']

    # Build training args in a backward-compatible way
    training_args = build_seq2seq_args(
        output_dir=args.output_dir,
        per_device_train_batch_size=train_bs,
        per_device_eval_batch_size=eval_bs,
        predict_with_generate=True,
        evaluation_strategy="steps",
        eval_steps=500,
        save_steps=500,
        logging_steps=100,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        save_total_limit=3,
        fp16=use_fp16,
        remove_unused_columns=False,
        push_to_hub=False,
        gradient_accumulation_steps=grad_accum,
    )

    # Create a simple data collator that uses processor on the fly and resizes images
    def collate_fn(batch):
        # resize images for memory/compute savings while preserving aspect ratio
        images = []
        max_w, max_h = img_size
        for x in batch:
            im = Image.open(x["image_path"]).convert("RGB")
            # maintain aspect ratio: resize to width = max_w and height proportionally, then crop/pad to max_h
            w, h = im.size
            # compute scale to fit width
            scale = max_w / w
            new_w = int(w * scale)
            new_h = int(h * scale)
            im = im.resize((new_w, new_h), resample=Image.BICUBIC)
            # if new_h > max_h, resize by height instead
            if new_h > max_h:
                scale_h = max_h / h
                im = im.resize((int(w * scale_h), int(h * scale_h)), resample=Image.BICUBIC)
            # finally center-crop or pad to (max_w, max_h)
            im_w, im_h = im.size
            # pad if smaller
            canvas = Image.new("RGB", (max_w, max_h), (255,255,255))
            left = max(0, (max_w - im_w) // 2)
            top = max(0, (max_h - im_h) // 2)
            canvas.paste(im, (left, top))
            images.append(canvas)

        pixel_inputs = processor(images=images, return_tensors="pt")
        # process labels
        with processor.as_target_processor():
            labels = processor.tokenizer([x["transcription"] for x in batch], padding="longest", return_tensors="pt").input_ids
        # replace pad token id's of the labels by -100 so it's ignored by loss
        labels[labels == processor.tokenizer.pad_token_id] = -100
        out = {"pixel_values": pixel_inputs['pixel_values'], "labels": labels}
        return out

    # Convert Hugging Face dataset to list of dicts for Trainer to iterate
    train_list = [{"image_path": p, "transcription": t} for p, t in zip(train_ds["image_path"], train_ds["transcription"])]
    val_list = [{"image_path": p, "transcription": t} for p, t in zip(val_ds["image_path"], val_ds["transcription"])]

    train_dataset = Dataset.from_list(train_list)
    eval_dataset = Dataset.from_list(val_list)

    # Print some memory info and clear cache
    if torch is not None and torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            print("CUDA allocated (MB):", torch.cuda.memory_allocated() / 1024**2)
            print("CUDA reserved (MB):", torch.cuda.memory_reserved() / 1024**2)
        except Exception:
            pass

    # Trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collate_fn,
        tokenizer=processor.tokenizer,
    )

    # Start training
    print("Starting training... If you still get OOM, try: --force_small or run on Colab/Kaggle with larger GPU.")
    trainer.train()
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print("Training complete. Model saved to", args.output_dir)


if __name__ == "__main__":
    main()

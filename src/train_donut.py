# src/train_donut.py
#!/usr/bin/env python3
"""
Donut fine-tuning template.

This script expects:
 - data/donut_train.jsonl
 - data/donut_val.jsonl
Where each line is a JSON with 'image' (path) and 'target' (string JSON of target fields).

Install (recommended):
pip install transformers datasets accelerate evaluate
If DonutProcessor is missing, install donor implementation:
pip install git+https://github.com/clovaai/donut.git

Run with accelerate:
accelerate launch src/train_donut.py --train_file data/donut_train.jsonl --val_file data/donut_val.jsonl --output_dir experiments/donut_training
"""
import argparse, json, os
from datasets import load_dataset, Dataset
from pathlib import Path
from transformers import AutoProcessor, VisionEncoderDecoderModel, Seq2SeqTrainer, Seq2SeqTrainingArguments
from PIL import Image

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--train_file', required=True)
    p.add_argument('--val_file', required=True)
    p.add_argument('--model_name', default='naver-clova-ix/donut-base')  # change if unavailable
    p.add_argument('--output_dir', default='experiments/donut_training')
    p.add_argument('--per_device_train_batch_size', type=int, default=4)
    p.add_argument('--per_device_eval_batch_size', type=int, default=4)
    p.add_argument('--num_train_epochs', type=int, default=20)
    p.add_argument('--learning_rate', type=float, default=5e-5)
    return p.parse_args()

def load_jsonl(path):
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            rows.append(json.loads(line))
    return rows

def pil_loader(p): return Image.open(p).convert("RGB")

def collate_fn(batch, processor):
    images = [pil_loader(x['image']) for x in batch]
    pixel_values = processor(images=images, return_tensors="pt").pixel_values
    with processor.as_target_processor():
        labels = processor.tokenizer([x['target'] for x in batch], padding="longest", return_tensors="pt").input_ids
    labels[labels == processor.tokenizer.pad_token_id] = -100
    return {"pixel_values": pixel_values, "labels": labels}

def main():
    args = parse_args()
    # load processor (DonutProcessor or AutoProcessor)
    try:
        processor = AutoProcessor.from_pretrained(args.model_name)
    except Exception as e:
        print("AutoProcessor failed to load. You may need to install ClovaAI Donut or use a compatible model. Error:", e)
        raise

    # model
    model = VisionEncoderDecoderModel.from_pretrained(args.model_name)
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id if hasattr(processor.tokenizer, 'cls_token_id') else processor.tokenizer.bos_token_id
    model.config.eos_token_id = processor.tokenizer.eos_token_id

    train_rows = load_jsonl(args.train_file)
    val_rows = load_jsonl(args.val_file)

    from datasets import Dataset
    train_ds = Dataset.from_list(train_rows)
    val_ds = Dataset.from_list(val_rows)

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        predict_with_generate=True,
        evaluation_strategy="steps",
        eval_steps=500,
        save_steps=500,
        logging_steps=100,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        fp16=True,
        save_total_limit=3,
    )

    # data collator wrapper
    def data_collator(batch):
        return collate_fn(batch, processor)

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        tokenizer=processor.tokenizer,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print("Donut training complete. Model saved to", args.output_dir)

if __name__ == "__main__":
    main()

"""
Colab / Kaggle GPU Training & ONNX INT8 Export Script for Claim-vs-Evidence NLI.

Recommended Base Model: MoritzLaurer/Multilingual-MiniLMv2-L6-mnli-xnli
Datasets:
  - csebuetnlp/xnli_bn (Bangla NLI)
  - fever / multi_nli (English claim-evidence pairs)
  - Optional custom Bangla fact-check pairs CSV (columns: premise, hypothesis, label)
    where label: 0=entailment (SUPPORTS), 1=neutral (NEUTRAL), 2=contradiction (CONTRADICTS)

Run on Google Colab / Kaggle T4 GPU:
  pip install -q transformers datasets accelerate onnxruntime optimum[onnxruntime]
  python pipelines/train_nli_colab.py --output-dir models/nli_int8
"""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Fine-tune and INT8-quantize NLI model for VeriFact AI.")
    parser.add_argument("--base-model", default="MoritzLaurer/Multilingual-MiniLMv2-L6-mnli-xnli")
    parser.add_argument("--output-dir", default="models/nli_int8")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-bn-samples", type=int, default=15000)
    parser.add_argument("--max-en-samples", type=int, default=15000)
    parser.add_argument("--custom-csv", default="", help="Optional CSV with premise,hypothesis,label (0/1/2)")
    args = parser.parse_args()

    from datasets import concatenate_datasets, load_dataset
    import numpy as np
    from optimum.onnxruntime import ORTModelForSequenceClassification, ORTQuantizer
    from optimum.onnxruntime.configuration import AutoQuantizationConfig
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    print(f"Loading tokenizer & model: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(args.base_model, num_labels=3)

    datasets_list = []

    print("Loading Bangla NLI (csebuetnlp/xnli_bn)...")
    bn_ds = load_dataset("csebuetnlp/xnli_bn", split="train").shuffle(seed=42)
    if args.max_bn_samples > 0:
        bn_ds = bn_ds.select(range(min(args.max_bn_samples, len(bn_ds))))
    bn_ds = bn_ds.select_columns(["premise", "hypothesis", "label"])
    datasets_list.append(bn_ds)

    print("Loading English NLI (multi_nli)...")
    en_ds = load_dataset("nyu-mll/multi_nli", split="train").shuffle(seed=42)
    if args.max_en_samples > 0:
        en_ds = en_ds.select(range(min(args.max_en_samples, len(en_ds))))
    en_ds = en_ds.select_columns(["premise", "hypothesis", "label"])
    datasets_list.append(en_ds)

    if args.custom_csv and Path(args.custom_csv).exists():
        custom = load_dataset("csv", data_files=args.custom_csv, split="train")
        datasets_list.append(custom.select_columns(["premise", "hypothesis", "label"]))

    full_ds = concatenate_datasets(datasets_list).shuffle(seed=42)
    split_ds = full_ds.train_test_split(test_size=0.05, seed=42)

    def tokenize_fn(batch):
        return tokenizer(
            batch["premise"],
            batch["hypothesis"],
            truncation=True,
            max_length=256,
            padding="max_length",
        )

    train_tok = split_ds["train"].map(tokenize_fn, batched=True)
    eval_tok = split_ds["test"].map(tokenize_fn, batched=True)

    fp32_dir = Path(args.output_dir) / "_fp32"
    fp32_dir.mkdir(parents=True, exist_ok=True)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        acc = float((preds == labels).mean())
        return {"accuracy": acc}

    training_args = TrainingArguments(
        output_dir=str(fp32_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=2e-5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="no",
        fp16=True,
        logging_steps=100,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=eval_tok,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    onnx_dir = Path(args.output_dir) / "_onnx_fp32"
    model.save_pretrained(str(fp32_dir))
    tokenizer.save_pretrained(str(fp32_dir))

    print("Exporting to ONNX & applying INT8 dynamic quantization...")
    ort_model = ORTModelForSequenceClassification.from_pretrained(str(fp32_dir), export=True)
    ort_model.save_pretrained(str(onnx_dir))

    quantizer = ORTQuantizer.from_pretrained(str(onnx_dir))
    qconfig = AutoQuantizationConfig.avx512_vnni(is_static=False, per_channel=False)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    quantizer.quantize(save_dir=str(out_dir), quantization_config=qconfig)
    tokenizer.save_pretrained(str(out_dir))
    print(f"Done! INT8 NLI model saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()

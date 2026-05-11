"""
Optional transformer fine-tuning entrypoint.

Use this when you have the datasets locally and a GPU:
python training/train_bert_text_model.py --datasets datasets/liar/train.tsv datasets/kaggle_real_fake/news.csv

The Flask app can run without this file; it is included to support a BERT/RoBERTa
production upgrade path while keeping local setup lightweight.
"""

import argparse
from pathlib import Path

from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from training.train_text_model import load_datasets


LABELS = ["FAKE", "REAL", "MISLEADING"]
LABEL_TO_ID = {label: idx for idx, label in enumerate(LABELS)}


def main():
    parser = argparse.ArgumentParser(description="Fine-tune BERT/RoBERTa for fake-news detection.")
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--base-model", default="distilroberta-base")
    parser.add_argument("--output-dir", default="models/saved/roberta_news")
    args = parser.parse_args()

    data = load_datasets(args.datasets)
    data["label"] = data["label"].map(LABEL_TO_ID)
    dataset = Dataset.from_pandas(data[["text", "label"]]).train_test_split(test_size=0.18, seed=42)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=384)

    tokenized = dataset.map(tokenize, batched=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=len(LABELS),
        id2label={idx: label for label, idx in LABEL_TO_ID.items()},
        label2id=LABEL_TO_ID,
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=3,
        weight_decay=0.01,
        load_best_model_at_end=True,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        tokenizer=tokenizer,
    )
    trainer.train()
    trainer.save_model(Path(args.output_dir))
    tokenizer.save_pretrained(Path(args.output_dir))


if __name__ == "__main__":
    main()

"""분류 모델 학습. 미리 나눠 둔 train/validation/test.jsonl을 읽는다(여기서 다시 나누지 않는다).

ai/ 폴더(Colab에서는 clone한 폴더)에서 실행한다.

  python -m src.training.train --data-dir <3개 파일이 있는 폴더> --output-dir <모델을 둘 폴더> \
      --epochs 5 --batch-size 16 --lr 2e-5

output-dir에 남는 것: 모델·토크나이저, metrics.json(라벨별 지표),
predictions_test.jsonl(test 단위별 정답과 확률. ROC Curve를 그릴 때 쓴다).
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from src.training.data.dataset import (
    label_count_table,
    load_splits,
    prepare_records,
    validate_splits,
)
from src.training.data.labels import ID_TO_LABEL, LABEL_TO_ID, LABELS
from src.training.evaluate import MIN_SUPPORT, compute_metrics, format_report, label_report

MODEL_NAME = "klue/roberta-base"

DEFAULT_OUTPUT_DIR = "artifacts/models/scholarship-classifier-v1"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="자격조건 문장 Multi-label 분류 모델 학습")
    parser.add_argument(
        "--data-dir",
        required=True,
        help="train.jsonl, validation.jsonl, test.jsonl이 있는 폴더",
    )
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=float, default=5.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--model-name",
        default=MODEL_NAME,
        help="사전학습 모델 이름 또는 로컬 폴더",
    )
    return parser.parse_args(argv)


def notice_count(records: list[dict]) -> int | None:
    """공고 수. notice_id가 없는 행뿐이면 None(표에 적지 않는다)."""
    notices = {record["notice_id"] for record in records if record.get("notice_id") is not None}
    return len(notices) or None


def best_checkpoint_metric(validation_records: list[dict]) -> tuple[str, bool]:
    """가장 좋은 checkpoint를 고르는 기준 이름과 "클수록 좋은가".

    validation에 평가할 수 있는 라벨(양성 MIN_SUPPORT개 이상)이 하나라도 있으면 macro_f1이다.
    하나도 없으면 macro_f1이 nan이다. nan은 어떤 값보다도 크지 않아서 Trainer가 checkpoint를
    하나도 고르지 못하고 마지막 epoch의 가중치를 말없이 저장한다. 그때는 validation loss로 고른다.
    """
    positives = Counter(
        label for record in validation_records for label in set(record["labels"])
    )

    if any(positives[label] >= MIN_SUPPORT for label in LABELS):
        return "macro_f1", True

    return "loss", False


def prediction_rows(records: list[dict], probabilities) -> list[dict]:
    """단위별 정답과 라벨별 확률. 문장은 넣지 않는다(unit_id로 원본과 맞춘다)."""
    return [
        {
            "unit_id": record.get("unit_id", index),
            "labels": record["labels"],
            "probabilities": {
                label: round(float(row[position]), 6) for position, label in enumerate(LABELS)
            },
        }
        for index, (record, row) in enumerate(zip(records, probabilities, strict=True))
    ]


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    # 데이터 검사를 먼저 한다. 잘못된 데이터면 모델을 내려받기 전에 멈춘다.
    splits = load_splits(args.data_dir)
    validate_splits(splits)
    print(label_count_table(splits))

    best_metric, greater_is_better = best_checkpoint_metric(splits["validation"])

    if best_metric != "macro_f1":
        print(
            f"validation에 양성이 {MIN_SUPPORT}개 이상인 라벨이 없어 macro_f1을 계산할 수 없다. "
            "가장 좋은 checkpoint는 validation loss로 고른다."
        )

    # 무거운 라이브러리는 여기서 불러온다(인자 해석과 데이터 검사는 이것 없이 돈다).
    from datasets import Dataset
    from scipy.special import expit
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    output_dir = Path(args.output_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=args.max_length)

    datasets = {
        name: Dataset.from_list(prepare_records(records)).map(
            tokenize,
            batched=True,
            remove_columns=["text", "group_id"],
        )
        for name, records in splits.items()
    }

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABELS),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
        problem_type="multi_label_classification",
    )

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model=best_metric,
        greater_is_better=greater_is_better,
        logging_steps=20,
        save_total_limit=1,
        report_to="none",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        processing_class=tokenizer,
    )

    trainer.train()

    reports = {}
    test_probabilities = None

    for name in ("validation", "test"):
        output = trainer.predict(datasets[name])
        probabilities = expit(output.predictions)
        reports[name] = label_report(output.label_ids, probabilities)
        print()
        print(format_report(name, reports[name], notices=notice_count(splits[name])))

        if name == "test":
            test_probabilities = probabilities

    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    metrics = {
        "model_name": args.model_name,
        "args": vars(args),
        "rows": {name: len(records) for name, records in splits.items()},
        "validation": reports["validation"],
        "test": reports["test"],
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with (output_dir / "predictions_test.jsonl").open("w", encoding="utf-8", newline="\n") as file:
        for row in prediction_rows(splits["test"], test_probabilities):
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\nModel saved: {output_dir}")


if __name__ == "__main__":
    main()

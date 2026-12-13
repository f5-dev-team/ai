"""학습 스크립트: 인자, 학습 전 데이터 검사, 예측 파일의 행 모양.

실제 학습(모델 내려받기)은 여기서 하지 않는다.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.training import train
from src.training.data.labels import LABELS
from src.training.evaluate import MIN_SUPPORT, compute_metrics

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_defaults():
    args = train.parse_args(["--data-dir", "some/folder"])

    assert args.data_dir == "some/folder"
    assert args.output_dir == "artifacts/models/scholarship-classifier-v1"
    assert args.epochs == 5
    assert args.batch_size == 16
    assert args.lr == 2e-5
    assert args.max_length == 128
    assert args.seed == 42
    assert args.model_name == "klue/roberta-base"


def test_every_argument_can_be_set():
    args = train.parse_args(
        [
            "--data-dir", "d",
            "--output-dir", "o",
            "--epochs", "1",
            "--batch-size", "4",
            "--lr", "3e-5",
            "--max-length", "64",
            "--seed", "7",
            "--model-name", "local/model",
        ]
    )

    assert (args.data_dir, args.output_dir, args.model_name) == ("d", "o", "local/model")
    assert (args.epochs, args.batch_size, args.lr) == (1, 4, 3e-5)
    assert (args.max_length, args.seed) == (64, 7)


def test_data_dir_is_required():
    with pytest.raises(SystemExit):
        train.parse_args([])


def write_splits(folder: Path, splits: dict[str, list[dict]]) -> None:
    for name, records in splits.items():
        lines = [json.dumps(record, ensure_ascii=False) for record in records]
        (folder / f"{name}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def record(group, reviewed=True):
    return {
        "text": "지어낸 문장",
        "labels": ["ACADEMIC"],
        "group_id": group,
        "source": "real",
        "reviewed": reviewed,
    }


def test_main_stops_on_bad_splits_before_training(tmp_path):
    # 같은 group이 train과 test에 있다 → 모델을 불러오기 전에 멈춘다
    write_splits(
        tmp_path,
        {
            "train": [record("g1", reviewed=False)],
            "validation": [record("g2")],
            "test": [record("g1")],
        },
    )

    with pytest.raises(ValueError, match="같은 group이 train와 test에 있다: g1"):
        train.main(["--data-dir", str(tmp_path), "--output-dir", str(tmp_path / "out")])

    assert not (tmp_path / "out").exists()


def test_main_needs_the_three_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        train.main(["--data-dir", str(tmp_path)])


def test_notice_count():
    records = [{"notice_id": 901}, {"notice_id": 901}, {"notice_id": 902}, {"notice_id": None}, {}]

    assert train.notice_count(records) == 2
    assert train.notice_count([{}, {"notice_id": None}]) is None


def labeled(*labels):
    return {"text": "지어낸 문장", "labels": list(labels)}


def metric_values(records):
    """Trainer가 epoch마다 받는 값(모델이 아무것도 양성으로 예측하지 않았을 때)."""
    matrix = np.array([[int(label in row["labels"]) for label in LABELS] for row in records])
    return compute_metrics((np.full(matrix.shape, -5.0), matrix))


def test_best_checkpoint_is_chosen_by_macro_f1_when_a_label_can_be_evaluated():
    # 한 라벨만 양성 5개(MIN_SUPPORT)여도 macro_f1은 숫자다 → 지금까지와 같은 기준
    records = [labeled("ACADEMIC")] * MIN_SUPPORT + [labeled("PERIOD")] * 2 + [labeled()] * 10

    assert train.best_checkpoint_metric(records) == ("macro_f1", True)
    assert not np.isnan(metric_values(records)["macro_f1"])


def test_best_checkpoint_falls_back_to_loss_when_no_label_can_be_evaluated():
    # 모든 라벨이 양성 5개 미만이면 macro_f1이 nan이라 checkpoint를 고를 수 없다
    records = (
        [labeled("ACADEMIC")] * (MIN_SUPPORT - 1)
        + [labeled("PERIOD", "ADMINISTRATIVE")] * (MIN_SUPPORT - 1)
        + [labeled()] * 10
    )

    assert train.best_checkpoint_metric(records) == ("loss", False)
    assert np.isnan(metric_values(records)["macro_f1"])


def test_best_checkpoint_falls_back_to_loss_without_any_positive():
    assert train.best_checkpoint_metric([labeled()] * 20) == ("loss", False)


def test_best_checkpoint_counts_a_label_once_per_record():
    # 한 행에 같은 라벨이 두 번 적혀 있어도 양성은 한 개다(평가 행렬과 같은 기준)
    records = [labeled("ACADEMIC", "ACADEMIC")] * (MIN_SUPPORT - 1) + [labeled()] * 10

    assert train.best_checkpoint_metric(records) == ("loss", False)
    assert np.isnan(metric_values(records)["macro_f1"])


def test_prediction_rows_keep_unit_id_labels_and_probabilities_without_text():
    records = [
        {"unit_id": "n901_u0001", "text": "지어낸 문장", "labels": ["ACADEMIC"]},
        {"text": "지어낸 문장", "labels": []},
    ]
    probabilities = np.array([[0.9] + [0.1] * 6, [0.2] * 7])

    rows = train.prediction_rows(records, probabilities)

    assert rows[0]["unit_id"] == "n901_u0001"
    assert rows[1]["unit_id"] == 1
    assert rows[0]["labels"] == ["ACADEMIC"]
    assert list(rows[0]["probabilities"]) == LABELS
    assert rows[0]["probabilities"]["ACADEMIC"] == 0.9
    assert all("text" not in row for row in rows)
    json.dumps(rows)

    with pytest.raises(ValueError):
        train.prediction_rows(records, probabilities[:1])


def test_importing_train_does_not_load_the_heavy_libraries():
    script = (
        "import sys; import src.training.train; "
        "print([m for m in ('torch', 'transformers', 'datasets') if m in sys.modules])"
    )

    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "[]"

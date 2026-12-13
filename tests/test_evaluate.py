"""분류 모델 평가: 라벨별 지표, 계산할 수 없는 값의 표시, 표 출력."""

import math

import numpy as np
import pytest
from scipy.special import logit

from src.training.data.labels import LABEL_TO_ID, LABELS
from src.training.evaluate import compute_metrics, format_report, label_report

ACADEMIC = LABEL_TO_ID["ACADEMIC"]
FINANCIAL = LABEL_TO_ID["FINANCIAL"]
PERSONAL = LABEL_TO_ID["PERSONAL_ELIGIBILITY"]


def matrices():
    """6행짜리 정답과 확률.

    ACADEMIC: 2개 맞힘, 1개 놓침, 1개 잘못 짚음. PERSONAL: 전부 맞힘. FINANCIAL: 양성 1개.
    """
    truth = np.zeros((6, len(LABELS)), dtype=int)
    scores = np.full((6, len(LABELS)), 0.05)

    truth[:, ACADEMIC] = [1, 1, 1, 0, 0, 0]
    scores[:, ACADEMIC] = [0.9, 0.8, 0.2, 0.1, 0.6, 0.1]

    truth[:, FINANCIAL] = [1, 0, 0, 0, 0, 0]
    scores[:, FINANCIAL] = [0.3, 0.1, 0.1, 0.1, 0.1, 0.1]

    truth[:, PERSONAL] = [0, 0, 1, 1, 0, 0]
    scores[:, PERSONAL] = [0.1, 0.1, 0.7, 0.9, 0.2, 0.3]

    return truth, scores


def test_label_metrics_are_computed_per_label():
    report = label_report(*matrices(), min_support=2)

    academic = report["labels"]["ACADEMIC"]
    assert academic["support"] == 3
    assert academic["predicted"] == 3
    assert academic["precision"] == pytest.approx(2 / 3)
    assert academic["recall"] == pytest.approx(2 / 3)
    assert academic["f1"] == pytest.approx(2 / 3)
    assert academic["roc_auc"] == pytest.approx(8 / 9)

    personal = report["labels"]["PERSONAL_ELIGIBILITY"]
    assert (personal["precision"], personal["recall"], personal["f1"]) == (1.0, 1.0, 1.0)
    assert personal["roc_auc"] == 1.0


def test_label_below_min_support_is_not_evaluated_and_left_out_of_macro():
    report = label_report(*matrices(), min_support=2)

    financial = report["labels"]["FINANCIAL"]
    assert financial["support"] == 1
    assert financial["evaluable"] is False
    assert financial["precision"] is None
    assert financial["recall"] is None
    assert financial["f1"] is None
    assert financial["roc_auc"] is None

    # 양성이 0개인 라벨도 같다
    assert report["labels"]["OTHER"]["support"] == 0
    assert report["labels"]["OTHER"]["evaluable"] is False

    macro = report["macro"]
    assert macro["labels"] == 2
    assert macro["f1"] == pytest.approx((2 / 3 + 1) / 2)
    assert macro["recall"] == pytest.approx((2 / 3 + 1) / 2)
    assert macro["precision"] == pytest.approx((2 / 3 + 1) / 2)
    assert macro["roc_auc"] == pytest.approx((8 / 9 + 1) / 2)


def test_default_min_support_is_five():
    report = label_report(*matrices())

    assert report["min_support"] == 5
    assert report["macro"] == {
        "labels": 0,
        "precision": None,
        "recall": None,
        "f1": None,
        "roc_auc": None,
    }


def test_detection_counts_units_with_at_least_one_label():
    report = label_report(*matrices(), min_support=2)

    # 정답에 라벨이 있는 단위 4개를 모두 찾았고, 라벨이 없는 단위 1개를 잘못 짚었다
    assert report["detection"] == {
        "support": 4,
        "predicted": 5,
        "recall": 1.0,
        "precision": 0.8,
    }


def test_roc_auc_is_none_when_every_row_is_positive():
    truth = np.zeros((2, len(LABELS)), dtype=int)
    scores = np.full((2, len(LABELS)), 0.1)
    truth[:, ACADEMIC] = [1, 1]
    scores[:, ACADEMIC] = [0.9, 0.4]

    academic = label_report(truth, scores, min_support=1)["labels"]["ACADEMIC"]

    assert academic["recall"] == 0.5
    assert academic["roc_auc"] is None


def test_precision_is_zero_when_nothing_is_predicted():
    truth = np.zeros((3, len(LABELS)), dtype=int)
    scores = np.full((3, len(LABELS)), 0.1)
    truth[:, ACADEMIC] = [1, 1, 0]

    academic = label_report(truth, scores, min_support=1)["labels"]["ACADEMIC"]

    assert academic["predicted"] == 0
    assert academic["precision"] == 0.0
    assert academic["recall"] == 0.0


def test_threshold_changes_predictions():
    truth, scores = matrices()

    strict = label_report(truth, scores, threshold=0.85, min_support=2)

    assert strict["labels"]["ACADEMIC"]["predicted"] == 1
    assert strict["labels"]["ACADEMIC"]["recall"] == pytest.approx(1 / 3)


def test_wrong_shape_is_an_error():
    with pytest.raises(ValueError):
        label_report(np.zeros((2, 3)), np.zeros((2, 3)))

    with pytest.raises(ValueError):
        label_report(np.zeros((2, len(LABELS))), np.zeros((3, len(LABELS))))


def test_format_report_shows_na_and_the_number_of_macro_labels():
    text = format_report("test", label_report(*matrices(), min_support=2), notices=7)
    lines = text.splitlines()

    assert lines[0] == "=== test | 공고 7건 | 단위 6 | threshold 0.5 ==="
    assert len(lines) == 2 + len(LABELS) + 2

    academic = next(line for line in lines if line.startswith("ACADEMIC"))
    assert academic.split() == ["ACADEMIC", "3", "0.667", "0.667", "0.667", "0.889"]

    financial = next(line for line in lines if line.startswith("FINANCIAL"))
    assert financial.split()[:6] == ["FINANCIAL", "1", "n/a", "n/a", "n/a", "n/a"]
    assert "양성 2개 미만: 평가 불가" in financial

    assert lines[-2].split() == ["macro", "(2", "labels)", "0.833", "0.833", "0.833", "0.944"]
    assert "정답 4, 예측 5, recall 1.000, precision 0.800" in lines[-1]


def test_format_report_without_notice_count():
    text = format_report("validation", label_report(*matrices()))

    assert text.splitlines()[0] == "=== validation | 단위 6 | threshold 0.5 ==="
    assert "macro (0 labels)" in text
    assert "0.000" not in text.splitlines()[-2]


def test_compute_metrics_matches_the_report_macro():
    truth = np.zeros((12, len(LABELS)), dtype=int)
    scores = np.full((12, len(LABELS)), 0.05)
    truth[:6, ACADEMIC] = 1
    scores[:5, ACADEMIC] = 0.9

    metrics = compute_metrics((logit(scores), truth.astype(np.float32)))
    macro = label_report(truth, scores)["macro"]

    assert set(metrics) == {"macro_f1", "macro_recall", "roc_auc"}
    assert metrics["macro_recall"] == pytest.approx(5 / 6)
    assert metrics["macro_f1"] == pytest.approx(macro["f1"])
    assert metrics["roc_auc"] == pytest.approx(macro["roc_auc"])


def test_compute_metrics_gives_nan_when_no_label_can_be_evaluated():
    truth, scores = matrices()

    metrics = compute_metrics((logit(scores), truth.astype(np.float32)))

    assert all(math.isnan(value) for value in metrics.values())

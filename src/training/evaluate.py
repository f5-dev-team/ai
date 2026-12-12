"""분류 모델 평가: 라벨별 Precision·Recall·F1·ROC-AUC와 표 출력.

계산할 수 없는 값은 None으로 두고 표에 n/a로 적는다(임의 숫자를 만들지 않는다).
- ROC-AUC: 그 라벨의 양성이나 음성이 0개면 계산할 수 없다
- 양성이 min_support개 미만인 라벨: "평가 불가"로 표시하고 macro 평균에서 뺀다
"""

import numpy as np
from scipy.special import expit
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from src.training.data.labels import LABELS

THRESHOLD = 0.5
MIN_SUPPORT = 5


def _mean(values: list[float | None]) -> float | None:
    numbers = [value for value in values if value is not None]
    return float(np.mean(numbers)) if numbers else None


def label_report(
        labels,
        probabilities,
        threshold: float = THRESHOLD,
        min_support: int = MIN_SUPPORT,
) -> dict:
    """정답(0/1 행렬)과 확률 행렬로 라벨별 지표를 만든다. 열 순서는 LABELS다.

    Precision은 예측한 양성이 0개면 0으로 둔다(scikit-learn의 zero_division=0과 같다).
    """
    truth = np.asarray(labels).astype(int)
    scores = np.asarray(probabilities, dtype=float)

    if truth.ndim != 2 or truth.shape != scores.shape or truth.shape[1] != len(LABELS):
        raise ValueError(f"행렬 모양이 맞지 않는다: 정답 {truth.shape}, 확률 {scores.shape}")

    predicted = (scores >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth,
        predicted,
        average=None,
        labels=list(range(len(LABELS))),
        zero_division=0,
    )

    per_label = {}

    for index, name in enumerate(LABELS):
        support = int(truth[:, index].sum())
        evaluable = support >= min_support
        has_both_classes = 0 < support < len(truth)

        per_label[name] = {
            "support": support,
            "predicted": int(predicted[:, index].sum()),
            "evaluable": evaluable,
            "precision": float(precision[index]) if evaluable else None,
            "recall": float(recall[index]) if evaluable else None,
            "f1": float(f1[index]) if evaluable else None,
            "roc_auc": (
                float(roc_auc_score(truth[:, index], scores[:, index]))
                if evaluable and has_both_classes
                else None
            ),
        }

    evaluable_items = [item for item in per_label.values() if item["evaluable"]]
    truth_any = truth.any(axis=1)
    predicted_any = predicted.any(axis=1)
    detected = int((truth_any & predicted_any).sum())

    return {
        "rows": int(len(truth)),
        "threshold": threshold,
        "min_support": min_support,
        "labels": per_label,
        "macro": {
            "labels": len(evaluable_items),
            "precision": _mean([item["precision"] for item in evaluable_items]),
            "recall": _mean([item["recall"] for item in evaluable_items]),
            "f1": _mean([item["f1"] for item in evaluable_items]),
            "roc_auc": _mean([item["roc_auc"] for item in evaluable_items]),
        },
        # 라벨이 하나라도 붙은 단위를 "조건 문장"으로 보고, 그것을 찾아냈는지
        "detection": {
            "support": int(truth_any.sum()),
            "predicted": int(predicted_any.sum()),
            "recall": detected / int(truth_any.sum()) if truth_any.any() else None,
            "precision": detected / int(predicted_any.sum()) if predicted_any.any() else None,
        },
    }


def _cell(value: float | None, width: int) -> str:
    return f"{'n/a':>{width}}" if value is None else f"{value:>{width}.3f}"


def format_report(name: str, report: dict, notices: int | None = None) -> str:
    """label_report 결과를 사람이 읽는 표로 만든다."""
    header = f"=== {name}"
    if notices is not None:
        header += f" | 공고 {notices}건"
    header += f" | 단위 {report['rows']} | threshold {report['threshold']} ==="

    lines = [
        header,
        f"{'label':<22}{'support':>8}{'precision':>11}{'recall':>8}{'f1':>8}{'roc_auc':>9}",
    ]

    for label, item in report["labels"].items():
        line = (
            f"{label:<22}{item['support']:>8}"
            + _cell(item["precision"], 11)
            + _cell(item["recall"], 8)
            + _cell(item["f1"], 8)
            + _cell(item["roc_auc"], 9)
        )
        if not item["evaluable"]:
            line += f"   ← 양성 {report['min_support']}개 미만: 평가 불가"
        lines.append(line)

    macro = report["macro"]
    macro_title = f"macro ({macro['labels']} labels)"
    lines.append(
        f"{macro_title:<22}{'':>8}"
        + _cell(macro["precision"], 11)
        + _cell(macro["recall"], 8)
        + _cell(macro["f1"], 8)
        + _cell(macro["roc_auc"], 9)
    )

    detection = report["detection"]
    lines.append(
        "조건 문장 검출(라벨 1개 이상): "
        f"정답 {detection['support']}, 예측 {detection['predicted']}, "
        f"recall {_cell(detection['recall'], 0).strip()}, "
        f"precision {_cell(detection['precision'], 0).strip()}"
    )

    return "\n".join(lines)


def compute_metrics(eval_pred) -> dict[str, float]:
    """Trainer가 epoch마다 부른다. 값은 label_report의 macro와 같다(없으면 nan)."""
    logits, labels = eval_pred
    report = label_report(labels, expit(logits))
    macro = report["macro"]

    def number(value: float | None) -> float:
        return float("nan") if value is None else value

    return {
        "macro_f1": number(macro["f1"]),
        "macro_recall": number(macro["recall"]),
        "roc_auc": number(macro["roc_auc"]),
    }

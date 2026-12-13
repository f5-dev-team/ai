import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from src.training.data.labels import LABELS, LABEL_TO_ID


def load_records(file_path: str | Path) -> list[dict]:
    path = Path(file_path)

    records = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if line:
                records.append(json.loads(line))

    return records


def encode_labels(labels: list[str]) -> list[float]:
    encoded = np.zeros(len(LABELS), dtype=np.float32)

    for label in labels:
        encoded[LABEL_TO_ID[label]] = 1.0

    return encoded.tolist()


def prepare_records(records: list[dict]) -> list[dict]:
    return [
        {
            "text": record["text"],
            "labels": encode_labels(record["labels"]),
            "group_id": record["group_id"],
        }
        for record in records
    ]


SPLIT_NAMES = ("train", "validation", "test")


def load_splits(data_dir: str | Path) -> dict[str, list[dict]]:
    """미리 나눠 둔 train.jsonl, validation.jsonl, test.jsonl을 읽는다. 다시 나누지 않는다."""
    folder = Path(data_dir)

    return {
        name: load_records(folder / f"{name}.jsonl")
        for name in SPLIT_NAMES
    }


def find_split_problems(splits: dict[str, list[dict]]) -> list[str]:
    """분할이 지켜야 하는 규칙을 검사해 어긴 내용을 문장으로 돌려준다(없으면 빈 목록).

    1. 같은 group이 두 split에 없다(같은 장학사업이 학습과 평가에 함께 들어가지 않게)
    2. 합성 데이터(source == "synthetic")는 train에만 있다
    3. validation, test의 행은 전부 사람이 검수했다(reviewed == true)
    4. 라벨 이름은 LABELS 안에 있다
    """
    problems = []

    for name in SPLIT_NAMES:
        if not splits.get(name):
            problems.append(f"{name}: 행이 없다")

    groups = {
        name: {record["group_id"] for record in splits.get(name, [])}
        for name in SPLIT_NAMES
    }

    for index, first in enumerate(SPLIT_NAMES):
        for second in SPLIT_NAMES[index + 1:]:
            shared = sorted(groups[first] & groups[second])

            if shared:
                problems.append(
                    f"같은 group이 {first}와 {second}에 있다: {', '.join(shared)}"
                )

    for name in ("validation", "test"):
        records = splits.get(name, [])
        synthetic = sum(1 for record in records if record.get("source") == "synthetic")
        unreviewed = sum(1 for record in records if record.get("reviewed") is not True)

        if synthetic:
            problems.append(f"{name}: 합성 데이터 {synthetic}행(합성은 train에만 둔다)")

        if unreviewed:
            problems.append(f"{name}: 검수하지 않은 행 {unreviewed}개")

    for name in SPLIT_NAMES:
        unknown = sorted(
            {
                str(label)
                for record in splits.get(name, [])
                for label in record["labels"]
                if label not in LABEL_TO_ID
            }
        )

        if unknown:
            problems.append(f"{name}: LABELS에 없는 라벨 {', '.join(unknown)}")

    return problems


def validate_splits(splits: dict[str, list[dict]]) -> None:
    """규칙을 하나라도 어기면 ValueError. 학습을 시작하기 전에 부른다."""
    problems = find_split_problems(splits)

    if problems:
        raise ValueError("분할 검사 실패\n- " + "\n- ".join(problems))


def label_count_table(splits: dict[str, list[dict]]) -> str:
    """라벨별 양성 개수 표. train은 실제 공고와 합성을 나눠 센다."""
    columns = {
        "train(real)": [
            record
            for record in splits.get("train", [])
            if record.get("source") != "synthetic"
        ],
        "train(syn)": [
            record
            for record in splits.get("train", [])
            if record.get("source") == "synthetic"
        ],
        "validation": splits.get("validation", []),
        "test": splits.get("test", []),
    }

    def row(title: str, counts: list[int]) -> str:
        return f"{title:<22}" + "".join(f"{count:>13}" for count in counts)

    lines = [f"{'label':<22}" + "".join(f"{name:>13}" for name in columns)]

    for label in LABELS:
        lines.append(
            row(
                label,
                [
                    sum(1 for record in records if label in record["labels"])
                    for records in columns.values()
                ],
            )
        )

    lines.append(
        row(
            "(라벨 없음)",
            [
                sum(1 for record in records if not record["labels"])
                for records in columns.values()
            ],
        )
    )
    lines.append(row("단위 합계", [len(records) for records in columns.values()]))
    lines.append(
        row(
            "group 수",
            [
                len({record["group_id"] for record in records})
                for records in columns.values()
            ],
        )
    )

    return "\n".join(lines)


def split_records(
        records: list[dict],
        seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    groups = [record["group_id"] for record in records]
    unique_groups = set(groups)

    if len(unique_groups) >= 3:
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=0.30,
            random_state=seed,
        )

        train_idx, temp_idx = next(
            splitter.split(records, groups=groups)
        )

        train_records = [records[i] for i in train_idx]
        temp_records = [records[i] for i in temp_idx]

        temp_groups = [
            record["group_id"]
            for record in temp_records
        ]

        second_splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=0.50,
            random_state=seed,
        )

        val_idx, test_idx = next(
            second_splitter.split(
                temp_records,
                groups=temp_groups,
            )
        )

        validation_records = [
            temp_records[i]
            for i in val_idx
        ]

        test_records = [
            temp_records[i]
            for i in test_idx
        ]

        return (
            train_records,
            validation_records,
            test_records,
        )

    train_records, temp_records = train_test_split(
        records,
        test_size=0.30,
        random_state=seed,
    )

    validation_records, test_records = train_test_split(
        temp_records,
        test_size=0.50,
        random_state=seed,
    )

    print(
        "[WARNING] Group 수가 부족하여 "
        "smoke-test용 random split을 사용합니다."
    )

    return (
        train_records,
        validation_records,
        test_records,
    )
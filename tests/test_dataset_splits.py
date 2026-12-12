"""미리 나눈 분할 읽기, 분할 검사 4개, 라벨별 개수 표.

문장은 전부 테스트용으로 지은 것이다(실제 공고 문장을 넣지 않는다).
"""

import json

import pytest

from src.training.data.dataset import (
    find_split_problems,
    label_count_table,
    load_splits,
    validate_splits,
)


def row(labels, group, source="real", reviewed=True, text="지어낸 문장"):
    return {
        "text": text,
        "labels": labels,
        "group_id": group,
        "notice_id": None,
        "source": source,
        "reviewed": reviewed,
    }


def good_splits():
    return {
        "train": [
            row(["ACADEMIC"], "g1", reviewed=False),
            row([], "g1", reviewed=False),
            row(["ACTIVITY"], "synthetic_v1", source="synthetic", reviewed=False),
        ],
        "validation": [row(["ACADEMIC", "FINANCIAL"], "g2"), row([], "g2")],
        "test": [row(["PERIOD"], "g3"), row([], "g4")],
    }


def test_good_splits_have_no_problems():
    assert find_split_problems(good_splits()) == []
    validate_splits(good_splits())


@pytest.mark.parametrize(
    ("first", "second"),
    [("train", "validation"), ("train", "test"), ("validation", "test")],
)
def test_same_group_in_two_splits_is_a_problem(first, second):
    splits = good_splits()
    splits[first].append(row([], "shared", reviewed=first != "train"))
    splits[second].append(row([], "shared"))

    assert find_split_problems(splits) == [f"같은 group이 {first}와 {second}에 있다: shared"]


@pytest.mark.parametrize("name", ["validation", "test"])
def test_synthetic_rows_outside_train_are_a_problem(name):
    splits = good_splits()
    splits[name].append(row(["ACTIVITY"], "synthetic_eval", source="synthetic"))

    assert find_split_problems(splits) == [f"{name}: 합성 데이터 1행(합성은 train에만 둔다)"]


@pytest.mark.parametrize("name", ["validation", "test"])
@pytest.mark.parametrize("reviewed", [False, None, "true", 1])
def test_unreviewed_rows_in_evaluation_splits_are_a_problem(name, reviewed):
    splits = good_splits()
    splits[name].append(row([], splits[name][0]["group_id"], reviewed=reviewed))

    assert find_split_problems(splits) == [f"{name}: 검수하지 않은 행 1개"]


def test_missing_reviewed_key_counts_as_unreviewed():
    splits = good_splits()
    del splits["test"][0]["reviewed"]

    assert find_split_problems(splits) == ["test: 검수하지 않은 행 1개"]


def test_unreviewed_rows_in_train_are_fine():
    assert all(record["reviewed"] is False for record in good_splits()["train"])
    assert find_split_problems(good_splits()) == []


@pytest.mark.parametrize("name", ["train", "validation", "test"])
def test_label_outside_labels_is_a_problem(name):
    splits = good_splits()
    splits[name][0]["labels"] = ["ACADEMIC", "ELIGIBILITY", "ETC"]

    assert find_split_problems(splits) == [f"{name}: LABELS에 없는 라벨 ELIGIBILITY, ETC"]


def test_empty_split_is_a_problem():
    splits = good_splits()
    splits["validation"] = []

    assert find_split_problems(splits) == ["validation: 행이 없다"]


def test_validate_splits_reports_every_problem_at_once():
    splits = good_splits()
    splits["test"].append(row(["ETC"], "g1", source="synthetic", reviewed=False))

    with pytest.raises(ValueError) as error:
        validate_splits(splits)

    message = str(error.value)
    assert message.startswith("분할 검사 실패")
    assert "같은 group이 train와 test에 있다: g1" in message
    assert "test: 합성 데이터 1행" in message
    assert "test: 검수하지 않은 행 1개" in message
    assert "test: LABELS에 없는 라벨 ETC" in message


def test_load_splits_reads_the_three_files_without_splitting_again(tmp_path):
    for name, records in good_splits().items():
        lines = [json.dumps(record, ensure_ascii=False) for record in records]
        (tmp_path / f"{name}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    assert load_splits(tmp_path) == good_splits()


def test_load_splits_needs_all_three_files(tmp_path):
    (tmp_path / "train.jsonl").write_text("", encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        load_splits(tmp_path)


def test_label_count_table_counts_real_and_synthetic_train_rows_apart():
    lines = label_count_table(good_splits()).splitlines()

    assert lines[0].split() == ["label", "train(real)", "train(syn)", "validation", "test"]
    assert lines[1].split() == ["ACADEMIC", "1", "0", "1", "0"]
    assert lines[2].split() == ["FINANCIAL", "0", "0", "1", "0"]
    assert lines[4].split() == ["ACTIVITY", "0", "1", "0", "0"]
    assert lines[6].split() == ["PERIOD", "0", "0", "0", "1"]
    assert lines[8].split() == ["(라벨", "없음)", "1", "0", "1", "1"]
    assert lines[9].split() == ["단위", "합계", "2", "1", "2", "2"]
    assert lines[10].split() == ["group", "수", "1", "1", "1", "2"]
    assert len(lines) == 11

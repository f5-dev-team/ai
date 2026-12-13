"""합성 학습 문장 생성기: 같은 seed면 같은 결과, 문장이 겹치지 않음, 라벨이 종류와 맞음."""

from collections import Counter
from pathlib import Path

import pytest

from src.training.data import synthetic
from src.training.data.dataset import find_split_problems, load_records
from src.training.data.drafting import labels_for_condition, sort_labels
from src.training.data.labels import LABELS
from src.training.data.synthetic import DEFAULT_COUNTS, GROUP_ID, generate, write_jsonl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COMMITTED_FILE = PROJECT_ROOT / "data" / "training" / "synthetic_v1.jsonl"


def test_same_seed_gives_the_same_rows():
    assert generate() == generate()
    assert generate(seed=7) == generate(seed=7)
    assert generate(seed=7) != generate()


def test_default_counts_per_category():
    rows = generate()

    assert Counter(row["category"] for row in rows) == DEFAULT_COUNTS
    assert len(rows) == 150


def test_texts_are_unique_and_fully_filled():
    texts = [row["text"] for row in generate()]

    assert len(set(texts)) == len(texts)
    assert all("{" not in text and "}" not in text for text in texts)
    assert all(text == text.strip() and "  " not in text for text in texts)
    # 실제 공고 쪽은 공백을 뺀 글자가 5자 미만인 조각을 버린다. 합성도 그보다 길어야 한다.
    assert min(len(text.replace(" ", "")) for text in texts) >= 5


def test_rows_are_marked_as_synthetic_train_material():
    for row in generate():
        assert row["source"] == "synthetic"
        assert row["group_id"] == GROUP_ID
        assert row["reviewed"] is False
        assert row["notice_id"] is None


def test_labels_are_known_and_in_label_order():
    for row in generate():
        assert row["labels"]
        assert set(row["labels"]) <= set(LABELS)
        assert sort_labels(row["labels"]) == row["labels"]


def test_labels_match_the_category():
    rows = generate()

    assert all(row["labels"] == ["ACTIVITY"] for row in rows if row["category"] == "activity")
    assert all(
        row["labels"] == ["PERSONAL_ELIGIBILITY"] for row in rows if row["category"] == "personal"
    )
    assert all(len(row["labels"]) >= 2 for row in rows if row["category"] == "overlap")


def test_activity_sentences_agree_with_the_draft_keyword_rule():
    # 실제 공고의 초안 규칙과 합성 문장이 같은 기준을 쓰는지 본다
    for row in generate():
        if row["category"] == "activity":
            assert "ACTIVITY" in labels_for_condition("other", row["text"]), row["text"]


def test_every_topic_is_used():
    texts = " ".join(row["text"] for row in generate())

    for word in ("봉사", "자격증", "학생회", "만 ", "성별", "자녀", "소득", "평점"):
        assert word in texts


def test_counts_can_be_changed():
    rows = generate(counts={"activity": 3})

    assert len(rows) == 3
    assert {row["category"] for row in rows} == {"activity"}


def test_asking_for_more_than_the_templates_can_make_is_an_error(monkeypatch):
    monkeypatch.setattr(synthetic, "TEMPLATES", {"tiny": [[("나이가 어린", ["OTHER"])]]})
    monkeypatch.setattr(synthetic, "WRAPPERS", ["{m} 자", "{m} 학생"])

    assert len(generate(counts={"tiny": 2})) == 2

    with pytest.raises(ValueError):
        generate(counts={"tiny": 3})


def test_synthetic_rows_cannot_go_into_evaluation_splits():
    rows = generate(counts={"activity": 2})
    splits = {"train": rows[:1], "validation": rows[1:], "test": rows[1:]}

    problems = find_split_problems(splits)

    assert "validation: 합성 데이터 1행(합성은 train에만 둔다)" in problems
    assert "test: 합성 데이터 1행(합성은 train에만 둔다)" in problems


def test_write_jsonl_round_trips(tmp_path):
    rows = generate(counts={"overlap": 5})
    target = tmp_path / "nested" / "synthetic.jsonl"

    write_jsonl(rows, target)

    assert load_records(target) == rows
    assert b"\r\n" not in target.read_bytes()


def test_committed_file_is_what_the_generator_makes():
    # 생성기를 고치면 파일도 다시 만들어야 한다:
    #   python -m src.training.data.synthetic --output data/training/synthetic_v1.jsonl
    assert load_records(COMMITTED_FILE) == generate()

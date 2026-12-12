"""공고 원문을 색인용 chunk로 나누는 규칙.

가장 중요한 성질: chunk의 글은 원문에서 잘라 낸 그대로다. chunk 안에서 고른 구절은 Backend가
대조하는 본문(공백을 정리한 한 줄)에도 그대로 들어 있어야 한다.
"""

import pytest

from src.service.modules.condition_analysis import chunker
from src.service.modules.condition_analysis.chunker import Chunk, split_sources
from src.service.modules.document_analysis.sources import (
    collapse_whitespace,
    normalize_whitespace,
)
from tests.source_fakes import body_source, hwp_source, pdf_source

# 본문은 줄바꿈 없는 한 줄로 온다.
BODY = (
    "2026학년도 2학기 장학생 선발 안내 "
    "□ 지원자격 가. 3학년 이상 재학생 나. 직전 학기 평점 3.5 이상 ※ 단, 편입생은 제외 "
    "□ 선발제외대상 - 휴학생 - 타 장학금 수혜자 "
    "□ 신청기간 2026. 9. 1.(화) ~ 9. 12.(토) "
    "□ 제출서류 1. 신청서 2. 성적증명서"
)


@pytest.fixture
def small_chunks(monkeypatch):
    """짧은 글로 나누기 규칙을 보려고 크기 기준을 줄인다."""
    monkeypatch.setattr(chunker, "TARGET_CHARS", 60)
    monkeypatch.setattr(chunker, "MAX_CHARS", 100)
    monkeypatch.setattr(chunker, "MIN_CHARS", 10)


def texts(chunks: list[Chunk]) -> list[str]:
    return [chunk.text for chunk in chunks]


# ---------- 원문 그대로 ----------


def test_short_source_is_one_chunk_with_the_whole_text():
    [chunk] = split_sources([body_source(BODY)])

    assert normalize_whitespace(chunk.text) == BODY
    assert (chunk.document_id, chunk.page, chunk.order) == (None, None, 0)


def test_every_chunk_is_a_verbatim_piece_of_the_source(small_chunks):
    chunks = split_sources([body_source(BODY)])

    assert len(chunks) > 1
    for chunk in chunks:
        assert normalize_whitespace(chunk.text) in BODY
    # 빠진 글이 없다.
    assert " ".join(normalize_whitespace(chunk.text) for chunk in chunks) == BODY


def test_items_without_a_space_between_them_are_not_pulled_apart():
    # "자격①"처럼 표지 앞에 공백이 없는 글. 항목을 따로 잘라 이어 붙이면 공백이 끼어든다.
    source = body_source("지원자격①재학생②휴학생은 제외")

    [chunk] = split_sources([source])

    assert chunk.text == "지원자격①재학생②휴학생은 제외"


def test_line_breaks_are_kept_but_spaces_inside_a_line_are_cleaned():
    source = hwp_source("7", "□  지원자격\n\n  가. 재학생   \n나. 평점 3.5 이상\n")

    [chunk] = split_sources([source])

    assert chunk.text == "□ 지원자격\n가. 재학생\n나. 평점 3.5 이상"


# ---------- 어디서 끊는가 ----------


def test_outer_list_items_start_new_chunks_and_keep_their_children(small_chunks):
    chunks = split_sources([body_source(BODY)])

    assert [(chunk.heading, chunk.text) for chunk in chunks] == [
        ("", "2026학년도 2학기 장학생 선발 안내"),
        (
            "□ 지원자격",
            "□ 지원자격 가. 3학년 이상 재학생 나. 직전 학기 평점 3.5 이상 ※ 단, 편입생은 제외",
        ),
        ("□ 선발제외대상", "□ 선발제외대상 - 휴학생 - 타 장학금 수혜자"),
        ("□ 신청기간 2026. 9. 1.(화) ~ 9. 12.(토)", "□ 신청기간 2026. 9. 1.(화) ~ 9. 12.(토)"),
        ("□ 제출서류", "□ 제출서류 1. 신청서 2. 성적증명서"),
    ]


def test_section_longer_than_the_target_is_cut_between_items(small_chunks):
    source = body_source(
        "□ 지원자격 가. 3학년 이상 재학생으로 등록을 마친 자 나. 직전 학기 평점 3.5 이상인 자 "
        "다. 소득 8구간 이하인 자 라. 타 장학금 수혜자가 아닌 자"
    )

    chunks = split_sources([source])

    assert texts(chunks) == [
        "□ 지원자격 가. 3학년 이상 재학생으로 등록을 마친 자 나. 직전 학기 평점 3.5 이상인 자",
        "다. 소득 8구간 이하인 자 라. 타 장학금 수혜자가 아닌 자",
    ]
    # 이어진 chunk도 같은 제목 아래에 있다. 제목은 chunk 글에 덧붙이지 않는다.
    assert [chunk.heading for chunk in chunks] == ["□ 지원자격", "□ 지원자격"]


def test_exception_sentence_stays_with_its_condition():
    # 단서·예외 문장이 조건과 같은 chunk에 있어야 판정 때 함께 보인다.
    [chunk] = split_sources([body_source(BODY)])

    assert "직전 학기 평점 3.5 이상 ※ 단, 편입생은 제외" in normalize_whitespace(chunk.text)


def test_heading_is_cut_to_a_short_label():
    source = body_source("□ " + "가" * 300 + " - 재학생")

    [chunk] = split_sources([source])

    assert len(chunk.heading) == chunker.HEADING_CHARS


def test_item_longer_than_the_limit_is_cut_at_sentence_ends(small_chunks):
    sentences = [
        f"{number}번째 문장은 장학금 신청 자격을 설명하는 긴 문장입니다." for number in "가나다라마"
    ]
    text = " ".join(sentences)

    chunks = split_sources([body_source(text)])

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.text) <= chunker.MAX_CHARS
        assert chunk.text.endswith("입니다.")
        assert chunk.text in text
    assert " ".join(texts(chunks)) == text


def test_long_text_without_spaces_is_cut_by_length(small_chunks):
    text = "가" * 250

    chunks = split_sources([body_source(text)])

    assert [len(chunk.text) for chunk in chunks] == [100, 100, 50]
    assert "".join(texts(chunks)) == text


# ---------- 출처와 페이지 ----------


def test_pages_are_never_merged_and_keep_their_numbers():
    source = pdf_source("3001", ["□ 지원자격\n가. 재학생", "", "나. 평점 3.5 이상"])

    chunks = split_sources([source])

    assert [(chunk.document_id, chunk.page, chunk.text) for chunk in chunks] == [
        ("3001", 1, "□ 지원자격\n가. 재학생"),
        ("3001", 3, "나. 평점 3.5 이상"),
    ]
    # 다음 페이지로 이어진 항목도 같은 제목 아래에 있다.
    assert [chunk.heading for chunk in chunks] == ["□ 지원자격", "□ 지원자격"]


def test_heading_seen_late_on_a_page_carries_over_to_the_next_page():
    # 첫 쪽의 두 번째 □는 앞 chunk가 짧아 같은 chunk에 담긴다. 다음 쪽은 그 두 번째 제목에 속한다.
    source = pdf_source("3001", ["□ 지원자격\n- 재학생\n□ 제출서류", "- 성적증명서"])

    chunks = split_sources([source])

    assert [(chunk.page, chunk.heading, chunk.text) for chunk in chunks] == [
        (1, "□ 지원자격", "□ 지원자격\n- 재학생\n□ 제출서류"),
        (2, "□ 제출서류", "- 성적증명서"),
    ]


def test_body_and_hwp_have_no_page():
    chunks = split_sources([body_source("본문 안내"), hwp_source("7", "첨부 안내")])

    assert [(chunk.document_id, chunk.page) for chunk in chunks] == [(None, None), ("7", None)]


def test_order_counts_across_sources():
    sources = [
        body_source("본문 안내"),
        pdf_source("3001", ["1쪽", "2쪽"]),
        hwp_source("7", "한글"),
    ]

    chunks = split_sources(sources)

    assert [chunk.order for chunk in chunks] == [0, 1, 2, 3]
    assert [chunk.document_id for chunk in chunks] == [None, "3001", "3001", "7"]


def test_heading_does_not_carry_over_to_another_source():
    sources = [body_source("□ 지원자격 - 재학생"), hwp_source("7", "표지 없는 첨부 글")]

    chunks = split_sources(sources)

    assert [chunk.heading for chunk in chunks] == ["□ 지원자격", ""]


@pytest.mark.parametrize("text", ["", "   ", "\n\n"])
def test_source_without_text_has_no_chunks(text):
    assert split_sources([body_source(text)]) == []


def test_no_sources_no_chunks():
    assert split_sources([]) == []


# ---------- 여러 모양의 글에서 "원문 그대로"가 지켜지는지 ----------


@pytest.mark.parametrize(
    "text",
    [
        BODY,
        "Ⅰ. 사업 개요 1. 목적: 인재 양성 2. 대상: 재학생 Ⅱ. 신청 방법 1) 온라인 접수 2) 서류 제출",
        "① 소득 8구간 이하②차상위계층③기초생활수급자 ※ 증빙서류 필수",
        "가. 26. 9. 1.(화) ~ 9. 12.(토) 나. 평점 3. 5 이상 다. 2026-2학기 등록 예정자",
        "표지가 하나도 없는 긴 안내문입니다. 문장만 이어집니다. 끝.",
        "o 지원대상 o 선발인원: 10명 * 성적 우수자 우대 - 면접 있음",
    ],
)
def test_chunks_cover_the_text_verbatim_for_many_shapes(small_chunks, text):
    chunks = split_sources([body_source(text)])

    position = 0
    for chunk in chunks:
        normalized = normalize_whitespace(chunk.text)
        found = text.find(normalized, position)
        assert found >= 0, normalized
        # chunk 사이에 빠진 글은 공백뿐이다.
        assert text[position:found].strip() == ""
        position = found + len(normalized)
    assert text[position:].strip() == ""


# ---------- chunk 사이의 글(gap) ----------

SHAPES = [
    BODY,
    "Ⅰ. 사업 개요 1. 목적: 인재 양성 2. 대상: 재학생 Ⅱ. 신청 방법 1) 온라인 접수 2) 서류 제출",
    "① 소득 8구간 이하②차상위계층③기초생활수급자 ※ 증빙서류 필수",
    "표지가 하나도 없는 긴 안내문입니다. 문장만 이어집니다. 끝. " * 5,
    "가" * 250,
    "□  지원자격\n\n  가. 재학생   \n나. 평점 3.5 이상\n" * 6,
    "공백없이이어지는긴글" * 12 + " 그리고 띄어 쓴 글이 이어집니다. " + "다시붙여쓴글" * 20,
]


@pytest.mark.parametrize("text", SHAPES)
def test_gaps_put_the_chunks_back_into_the_source_text(small_chunks, text):
    chunks = split_sources([hwp_source("7", text)])

    assert len(chunks) > 1
    assert chunks[0].gap == ""
    # chunk와 사이 글을 차례로 이으면 원문(줄 안의 공백만 정리한 글)이 그대로 나온다.
    rebuilt = "".join(chunk.gap + chunk.text for chunk in chunks)
    assert rebuilt == chunker._line_text(text).strip()
    # Backend가 대조하는 글(공백을 정리한 한 줄)과도 같다.
    assert normalize_whitespace(rebuilt) == normalize_whitespace(text)
    for chunk in chunks[1:]:
        assert chunk.gap.strip() == ""


def test_gap_is_empty_where_a_word_was_cut_and_a_space_where_a_space_was(small_chunks):
    cut_in_word = split_sources([body_source("가" * 250)])
    cut_at_space = split_sources(
        [
            body_source(
                " ".join(
                    f"{name}번째 문장은 장학금 신청 자격을 설명하는 긴 문장입니다."
                    for name in "가나다"
                )
            )
        ]
    )

    assert [chunk.gap for chunk in cut_in_word] == ["", "", ""]
    assert [chunk.gap for chunk in cut_at_space] == ["", " ", " "][: len(cut_at_space)]


def test_first_chunk_of_every_page_and_source_has_an_empty_gap(small_chunks):
    sources = [
        body_source(
            "□ 지원자격 가. 재학생 나. 평점 3.5 이상 □ 제출서류 1. 신청서 2. 성적증명서 3. 추천서"
        ),
        pdf_source(
            "9", ["□ 선발 방법 - 서류 심사 - 면접 심사 □ 발표 - 개별 통지", "□ 문의 - 장학팀"]
        ),
    ]

    chunks = split_sources(sources)

    firsts = {}
    for chunk in chunks:
        firsts.setdefault((chunk.document_id, chunk.page), chunk)
    assert len(firsts) == 3
    assert [chunk.gap for chunk in firsts.values()] == ["", "", ""]


# ---------- Backend가 공백으로 보지 않는 문자 ----------


@pytest.mark.parametrize("character", ["\x85", "\x1c", "\x1d", "\x1e"])
def test_characters_backend_keeps_do_not_break_lines(character):
    # str.splitlines()는 이 문자들에서 줄을 나눈다. Backend는 이 문자들을 그대로 둔다.
    # 줄을 나누면 "재학생 지원 가능"이 대조를 통과하지만 Backend는 그 구절을 받지 않는다.
    text = f"재학생{character}지원 가능"

    [chunk] = split_sources([body_source(text)])

    assert chunk.text == text
    assert "재학생 지원 가능" not in normalize_whitespace(chunk.text)
    assert normalize_whitespace(chunk.text) == normalize_whitespace(text)


def test_control_character_at_the_end_of_a_line_is_kept():
    # 줄 끝의 \x1c는 Backend 본문에서 글 가운데에 남는다(앞뒤 끝에서만 지워진다).
    text = "재학생\x1c\n지원 가능"

    [chunk] = split_sources([hwp_source("7", text)])

    assert chunk.text == "재학생\x1c\n지원 가능"
    assert normalize_whitespace(chunk.text) == normalize_whitespace(text)


def test_lines_break_only_at_characters_backend_treats_as_whitespace():
    for character in "\n\r\x0b\f\u2028\u2029":
        assert collapse_whitespace(character) == " "
        [chunk] = split_sources([hwp_source("7", f"가. 재학생{character}나. 휴학생")])
        assert chunk.text == "가. 재학생\n나. 휴학생"

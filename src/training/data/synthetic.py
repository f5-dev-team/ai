"""합성 학습 문장 생성기(dataset_v1). 템플릿과 슬롯 값을 조합해 문장을 만든다.

- train에만 쓴다. validation·test에 넣으면 분할 검사(dataset.find_split_problems)가 막는다
- LLM을 부르지 않는다. seed가 같으면 같은 결과가 나온다
- 문장은 전부 이 파일의 틀에서 나온다. 실제 공고 문장을 옮겨 적지 않는다

ai/ 폴더에서 실행한다.

  python -m src.training.data.synthetic --output data/training/synthetic_v1.jsonl
"""

import argparse
import json
import random
import re
from pathlib import Path

GROUP_ID = "synthetic_v1"
SEED = 42
DEFAULT_OUTPUT = Path("data/training/synthetic_v1.jsonl")

# 종류별 문장 수. 실제 공고에서 양성이 적은 것만 만든다.
DEFAULT_COUNTS = {
    "activity": 60,
    "personal": 50,
    "overlap": 40,
}

SLOTS = {
    "hours": [10, 15, 20, 24, 30, 36, 40, 50, 60, 80, 100],
    "years": [1, 2, 3],
    "semesters": [1, 2, 3, 4],
    "count": [1, 2, 3],
    "number": [1, 2, 3, 4, 5],
    "contest": [
        "전국 규모 공모전",
        "교내 경진대회",
        "학술 발표 대회",
        "창업 경진대회",
        "전국 체육대회",
        "기능 경기 대회",
        "프로그래밍 경진대회",
        "디자인 공모전",
    ],
    "certificate": [
        "정보처리기사",
        "컴퓨터활용능력 1급",
        "한국사능력검정 2급 이상",
        "사회복지사 2급",
        "전산회계 1급",
        "간호조무사",
        "산업안전기사",
    ],
    "language": [
        "TOEIC 700점",
        "TOEIC 800점",
        "TOEIC 850점",
        "TOEFL 80점",
        "TEPS 600점",
        "JLPT N2",
        "HSK 5급",
    ],
    "age": [24, 25, 26, 27, 28, 29, 30, 34, 39],
    "age_low": [18, 19, 20],
    "birth_year": [1995, 1998, 2000, 2002, 2004],
    "gpa": ["2.5", "3.0", "3.3", "3.5", "3.8", "4.0"],
    "grade": [1, 2, 3, 4],
    "bracket": [3, 4, 5, 6, 7, 8],
    "field": ["이공", "인문", "사회", "예체능", "보건"],
    "status_fact": [
        "국가보훈대상자임",
        "다문화가정의 자녀임",
        "장애인으로 등록된 사실",
        "북한이탈주민임",
    ],
}

# 문장의 앞부분(꾸미는 말)과 라벨. 안쪽 목록 하나가 한 소재다(소재를 돌아가며 뽑는다).
TEMPLATES = {
    "activity": [
        [
            ("봉사활동 시간이 {hours}시간 이상인", ["ACTIVITY"]),
            ("최근 {years}년간 봉사활동 실적이 {hours}시간 이상인", ["ACTIVITY"]),
            ("교내외 봉사활동을 {hours}시간 이상 한", ["ACTIVITY"]),
            ("사회봉사 {hours}시간 이상을 채운", ["ACTIVITY"]),
            ("해외 봉사단에 {count}회 이상 참가한", ["ACTIVITY"]),
        ],
        [
            ("{contest}에서 입상한 실적이 있는", ["ACTIVITY"]),
            ("{contest} 수상 경력이 있는", ["ACTIVITY"]),
            ("최근 {years}년 안에 {contest}에서 수상한", ["ACTIVITY"]),
        ],
        [
            ("{certificate} 자격증을 취득한", ["ACTIVITY"]),
            ("{certificate} 자격증을 가지고 있는", ["ACTIVITY"]),
            ("공인 어학 성적이 {language} 이상인", ["ACTIVITY"]),
            ("{language} 이상의 어학 성적표를 가진", ["ACTIVITY"]),
        ],
        [
            ("학생회 임원으로 {semesters}학기 이상 활동한", ["ACTIVITY"]),
            ("동아리 활동 경력이 {years}년 이상인", ["ACTIVITY"]),
            ("비교과 프로그램을 {count}개 이상 수료한", ["ACTIVITY"]),
            ("멘토링 활동에 {semesters}학기 이상 참여한", ["ACTIVITY"]),
        ],
    ],
    "personal": [
        [
            ("만 {age}세 이하인", ["PERSONAL_ELIGIBILITY"]),
            ("만 {age_low}세 이상 만 {age}세 이하인", ["PERSONAL_ELIGIBILITY"]),
            ("공고일 기준 만 {age}세 미만인", ["PERSONAL_ELIGIBILITY"]),
            ("신청일 현재 나이가 만 {age}세 이하인", ["PERSONAL_ELIGIBILITY"]),
            ("{birth_year}년 1월 1일 이후에 태어난", ["PERSONAL_ELIGIBILITY"]),
        ],
        [
            ("성별이 여성인", ["PERSONAL_ELIGIBILITY"]),
            ("성별이 남성인", ["PERSONAL_ELIGIBILITY"]),
            ("주민등록상 성별이 여성인", ["PERSONAL_ELIGIBILITY"]),
            ("주민등록상 성별이 남성인", ["PERSONAL_ELIGIBILITY"]),
            ("여성으로서 대한민국 국적을 가진", ["PERSONAL_ELIGIBILITY"]),
        ],
        [
            ("국가보훈대상자 본인 또는 그 자녀인", ["PERSONAL_ELIGIBILITY"]),
            ("다문화가정의 자녀인", ["PERSONAL_ELIGIBILITY"]),
            ("장애인으로 등록된", ["PERSONAL_ELIGIBILITY"]),
            ("북한이탈주민 본인 또는 그 자녀인", ["PERSONAL_ELIGIBILITY"]),
            ("세 자녀 이상 다자녀 가정의 자녀인", ["PERSONAL_ELIGIBILITY"]),
            ("한부모가족의 자녀인", ["PERSONAL_ELIGIBILITY"]),
            ("자립준비청년에 해당하는", ["PERSONAL_ELIGIBILITY"]),
            ("조손 가정에서 자란", ["PERSONAL_ELIGIBILITY"]),
            ("농어업인의 자녀인", ["PERSONAL_ELIGIBILITY"]),
            ("아동복지시설에서 보호가 끝난", ["PERSONAL_ELIGIBILITY"]),
            ("군 복무를 마친", ["PERSONAL_ELIGIBILITY"]),
            ("만 {age}세 이하이며 다문화가정의 자녀인", ["PERSONAL_ELIGIBILITY"]),
        ],
    ],
    "overlap": [
        [
            (
                "직전 학기 평점이 {gpa} 이상이고 봉사활동 시간이 {hours}시간 이상인",
                ["ACADEMIC", "ACTIVITY"],
            ),
            (
                "{grade}학년에 재학 중이며 {contest}에서 입상한 실적이 있는",
                ["ACADEMIC", "ACTIVITY"],
            ),
        ],
        [
            ("{grade}학년 재학생으로서 만 {age}세 이하인", ["ACADEMIC", "PERSONAL_ELIGIBILITY"]),
            ("{field} 계열에 재학 중인 여성인", ["ACADEMIC", "PERSONAL_ELIGIBILITY"]),
        ],
        [
            (
                "직전 학기 평점이 {gpa} 이상이며 소득 {bracket}구간 이하인",
                ["ACADEMIC", "FINANCIAL"],
            ),
        ],
        [
            (
                "소득 {bracket}구간 이하이며 다문화가정의 자녀인",
                ["FINANCIAL", "PERSONAL_ELIGIBILITY"],
            ),
            ("기초생활수급자로서 만 {age}세 이하인", ["FINANCIAL", "PERSONAL_ELIGIBILITY"]),
        ],
        [
            (
                "소득 {bracket}구간 이하이고 봉사활동 시간이 {hours}시간 이상인",
                ["FINANCIAL", "ACTIVITY"],
            ),
            (
                "만 {age}세 이하이며 {certificate} 자격증을 취득한",
                ["PERSONAL_ELIGIBILITY", "ACTIVITY"],
            ),
        ],
        [
            (
                "봉사활동 {hours}시간 이상을 확인서로 증빙할 수 있는",
                ["ACTIVITY", "ADMINISTRATIVE"],
            ),
            (
                "{status_fact}을 증명하는 서류를 제출할 수 있는",
                ["PERSONAL_ELIGIBILITY", "ADMINISTRATIVE"],
            ),
        ],
        [
            (
                "소득 {bracket}구간 이하이고 직전 학기 평점이 {gpa} 이상이며 "
                "{certificate} 자격증을 취득한",
                ["ACADEMIC", "FINANCIAL", "ACTIVITY"],
            ),
            (
                "{grade}학년 재학생으로서 소득 {bracket}구간 이하이고 만 {age}세 이하인",
                ["ACADEMIC", "FINANCIAL", "PERSONAL_ELIGIBILITY"],
            ),
        ],
    ],
}

# 문장의 틀. {m}에 꾸미는 말이 들어간다. 라벨의 뜻을 더하는 낱말(재학생, 서류, 기간)은 쓰지 않는다.
WRAPPERS = [
    "{m} 자",
    "{m} 학생",
    "○ {m} 자",
    "- {m} 학생",
    "가. {m} 자",
    "{number}. {m} 자",
    "{m} 자에 한하여 지원할 수 있다",
    "{m} 학생을 대상으로 한다",
    "지원 자격: {m} 자",
    "선발 대상은 {m} 학생이다",
    "{m} 학생을 우선 선발한다",
    "{m} 자여야 한다",
    "{m} 사람만 신청할 수 있다",
    "※ {m} 자는 선발에서 제외한다",
]

_SLOT = re.compile(r"\{(\w+)\}")


def _fill(pattern: str, rng: random.Random, **fixed: str) -> str:
    def replace(match: re.Match) -> str:
        name = match.group(1)
        return fixed[name] if name in fixed else str(rng.choice(SLOTS[name]))

    return _SLOT.sub(replace, pattern)


def generate(counts: dict[str, int] | None = None, seed: int = SEED) -> list[dict]:
    """종류별로 counts개씩, 서로 다른 문장을 만든다. 순서와 내용은 seed로 정해진다."""
    counts = DEFAULT_COUNTS if counts is None else counts
    rng = random.Random(seed)

    rows: list[dict] = []
    seen: set[str] = set()

    for category, target in counts.items():
        topics = TEMPLATES[category]
        made = 0
        attempts = 0

        while made < target:
            if attempts >= target * 200:
                raise ValueError(f"{category}: 서로 다른 문장 {target}개를 만들지 못했다")

            # 소재를 돌아가며 고른다. 한 소재의 문장이 바닥나도 다음 소재로 넘어간다.
            pattern, labels = rng.choice(topics[attempts % len(topics)])
            attempts += 1

            modifier = _fill(pattern, rng)
            text = _fill(rng.choice(WRAPPERS), rng, m=modifier)

            if text in seen:
                continue

            seen.add(text)
            made += 1
            rows.append(
                {
                    "text": text,
                    "labels": list(labels),
                    "group_id": GROUP_ID,
                    "notice_id": None,
                    "source": "synthetic",
                    "reviewed": False,
                    "draft_from": "template",
                    "category": category,
                }
            )

    return rows


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    with target.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="합성 학습 문장을 만들어 JSONL로 저장한다")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)

    rows = generate(seed=args.seed)
    write_jsonl(rows, args.output)

    by_category: dict[str, int] = {}
    for row in rows:
        by_category[row["category"]] = by_category.get(row["category"], 0) + 1

    print(f"{args.output}: {len(rows)}행 {by_category}")


if __name__ == "__main__":
    main()

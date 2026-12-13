"""LLM 조건 추출(SourceAnalyzer의 extract 자리).

AnalysisInput → 입력 고르기 → 조각별 LLM 호출 → Pydantic 검증 → 인용문 원문 대조 → AnalysisOutput

- 같은 호출에서 신청 기간 구절(applicationPeriodQuote)도 받는다. LLM은 구절만 고르고, 원문 대조를
  통과한 구절에서 period.py가 날짜를 읽는다. 구절을 못 얻어도 requirementsComplete는 그대로다.
  구절이 신청 기간 항목에 적힌 것이 아니면(period_label.py) 신청 기간으로 쓰지 않는다.
- 조각 하나의 호출이 실패하면 그 조각만 빠지고 requirementsComplete가 false가 된다.
- 시도한 호출이 전부 실패하면 ConditionExtractionError를 던진다(작업은 FAILED).
- 분석 시작(AnalysisInput.started_at) 뒤 NEW_CALL_CUTOFF_SECONDS가 지나면 새 호출을 하지 않고
  그때까지의 조건으로 끝낸다. Backend 계약 검증과 100초 마감은 jobs.py가 맡는다.

로그에는 공고 본문, 인용문, 설명, LLM 응답, 예외 메시지를 남기지 않는다.
"""

import json
import logging
import re
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cache
from pathlib import Path
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
)
from pydantic.alias_generators import to_camel

from src.service.modules.document_analysis.analyzer import AnalysisOutput
from src.service.modules.document_analysis.contract_validator import (
    FIELDS,
    GPA_FIELDS,
    INCOME_FIELD,
    NATIONALITY_FIELD,
    NATIONALITY_VALUES,
    NUMERIC_FIELDS,
    OPERATORS,
    OTHER_FIELD,
    has_valid_expected_value,
)
from src.service.modules.document_analysis.exclusion_title import ExclusionTitles
from src.service.modules.document_analysis.llm import LlmCallError, LlmClient
from src.service.modules.document_analysis.period import ApplicationPeriod, choose_period
from src.service.modules.document_analysis.period_label import has_application_label
from src.service.modules.document_analysis.postprocess import refine as refine_requirement
from src.service.modules.document_analysis.postprocess import refine_group
from src.service.modules.document_analysis.priority import is_exclusion, with_priority
from src.service.modules.document_analysis.quote_tail import QuoteTails
from src.service.modules.document_analysis.quotes import (
    SourceIndex,
    has_broken_decimal,
    quote_has_number,
)
from src.service.modules.document_analysis.schemas import Requirement, SourceLocation
from src.service.modules.document_analysis.selection import (
    ExtractionUnit,
    SelectFn,
    select_all_sources,
)
from src.service.modules.document_analysis.sources import (
    AnalysisInput,
    SourceKind,
    normalize_whitespace,
)

logger = logging.getLogger(__name__)

PROMPT_VERSION = "v6"
PROMPT_PATH = Path(__file__).parent / "prompts" / "condition_extraction.md"
SCHEMA_NAME = "scholarship_conditions"
# LLM 출력에서 신청 기간 구절을 담는 키. 응답 계약의 키가 아니라 LLM과 주고받는 이름이다.
PERIOD_QUOTE_KEY = "applicationPeriodQuote"
# 신청 기간 항목에 적힌 것이 아닌 구절(period_label.py)을 어떻게 할지.
# False: 구절이 없는 것으로 본다(시작·마감·원문 모두 None).
# True: 날짜만 읽지 않고 원문은 남길 수 있다.
KEEP_UNLABELED_PERIOD_TEXT = False

# 동시에 보내는 LLM 호출 수
MAX_CONCURRENT_CALLS = 4
# 호출 한 번의 제한 시간(초)
CALL_TIMEOUT_SECONDS = 40.0
# 분석 시작 뒤 이 시간이 지나면 새 호출(재시도 포함)을 시작하지 않는다.
NEW_CALL_CUTOFF_SECONDS = 80.0
# 진행 중인 호출도 이 시각 전에 끝나도록 timeout을 줄인다. jobs.py의 마감은 100초다.
HARD_STOP_SECONDS = 92.0
# 재시도 전에 쉬는 시간(초). 429에 바로 다시 부르면 또 429가 난다.
RETRY_WAIT_SECONDS = 1.0

# 값이 정수인 field. LLM이 3.0으로 적어도 3으로 내보낸다(뜻은 같고 JSON 표기만 다르다).
INTEGER_FIELDS = frozenset({"grade", "age", "volunteerHours", INCOME_FIELD})
AGE_FIELD = "age"
# 최대 나이(age LTE)가 이 값 이하이면 값 조건으로 내지 않는다.
MAX_CHILD_AGE_LIMIT = 18
_ASCII_DIGITS = re.compile(r"[0-9]+")
# Backend가 값만 비교해서 판정하는 field. 값 조건이면 인용문이 달라도 같은 조건으로 본다.
VALUE_ONLY_FIELDS = frozenset({"grade", "enrollmentStatus", "gender", NATIONALITY_FIELD})


class ConditionExtractionError(Exception):
    """시도한 LLM 호출이 모두 실패했다. 작업은 FAILED로 끝난다."""


class DropReason(StrEnum):
    SCHEMA = "schema"
    QUOTE_EMPTY = "quote_empty"
    QUOTE_NOT_FOUND = "quote_not_found"
    DESCRIPTION_EMPTY = "description_empty"


class _UnitStatus(StrEnum):
    OK = "ok"
    FAILED = "failed"
    # 시간 예산이 지나 한 번도 부르지 못했다.
    NOT_STARTED = "not_started"


class _LlmCondition(BaseModel):
    """LLM이 돌려주는 조건 하나. 키 이름은 계약과 같은 camelCase다."""

    model_config = ConfigDict(alias_generator=to_camel, extra="forbid")

    source_quote: StrictStr
    field: StrictStr
    operator: StrictStr
    expected_value: (
        StrictInt | StrictFloat | StrictStr | list[StrictInt | StrictFloat] | list[StrictStr] | None
    )
    gpa_scale: StrictInt | StrictFloat | None
    required: StrictBool
    description: StrictStr


@dataclass
class _UnitResult:
    status: _UnitStatus
    requirements: list[Requirement] = field(default_factory=list)
    extracted: int = 0
    dropped: Counter = field(default_factory=Counter)
    downgraded: int = 0
    text_cleared: int = 0
    gpa_scale_cleared: int = 0
    # 후처리가 자격 조건이 아니라고 보고 뺀 수. dropped(검증·대조 탈락)와 따로 센다.
    noise_dropped: int = 0
    # 후처리 규칙 이름 → 적용된 횟수
    refined: Counter = field(default_factory=Counter)
    # 조건 하나 후처리 전의 필수 국적 값(refine_group의 nationality_values)
    nationality_values: set[str] = field(default_factory=set)
    input_tokens: int = 0
    output_tokens: int = 0
    # 이 조각의 신청 기간 구절(원문 대조를 통과하고 공백을 정리한 것). 없으면 None
    period_quote: str | None = None
    # period_quote가 신청 기간 항목에 적힌 것인지(period_label.py). 구절이 없으면 뜻이 없다.
    period_quote_labeled: bool = False
    # LLM이 준 구절이 원문에 없어 버렸다. 조건의 dropped와 달리 requirementsComplete에 쓰지 않는다.
    period_quote_dropped: bool = False


def build_json_schema() -> dict[str, Any]:
    """구조화 출력용 JSON 스키마(strict). field·operator 이름은 계약 검증기의 상수에서 가져온다."""
    condition = {
        "type": "object",
        # 모델은 이 순서대로 쓴다. 원문 구절을 먼저 복사한 뒤 값을 정하게 한다.
        "properties": {
            "sourceQuote": {"type": "string"},
            "field": {"type": "string", "enum": sorted(FIELDS)},
            "operator": {"type": "string", "enum": sorted(OPERATORS)},
            "expectedValue": {
                "anyOf": [
                    {"type": "number"},
                    {"type": "string"},
                    {"type": "array", "items": {"type": "number"}},
                    {"type": "array", "items": {"type": "string"}},
                    {"type": "null"},
                ]
            },
            "gpaScale": {"type": ["number", "null"]},
            "required": {"type": "boolean"},
            "description": {"type": "string"},
        },
        "required": [
            "sourceQuote",
            "field",
            "operator",
            "expectedValue",
            "gpaScale",
            "required",
            "description",
        ],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "conditions": {"type": "array", "items": condition},
            # conditions 뒤에 둔다. 모델은 조건을 다 쓴 뒤에 이 키를 쓰므로 조건 출력이 이 키의
            # 영향을 받지 않는다.
            PERIOD_QUOTE_KEY: {"type": ["string", "null"]},
        },
        "required": ["conditions", PERIOD_QUOTE_KEY],
        "additionalProperties": False,
    }


@cache
def load_prompt() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8")


class ConditionExtractor:
    def __init__(
        self,
        llm: LlmClient,
        select: SelectFn = select_all_sources,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        always_incomplete: bool = False,
        max_concurrency: int = MAX_CONCURRENT_CALLS,
        system_prompt: str | None = None,
        refine: bool = True,
    ) -> None:
        self._llm = llm
        self._select = select
        # SourceLoader와 같은 시계여야 한다. AnalysisInput.started_at과 비교한다.
        self._clock = clock
        self._sleep = sleep
        # mock 제공자처럼 실제로 추출하지 않는 서버는 "빠짐없이 추출했다"고 답하지 않는다.
        self._always_incomplete = always_incomplete
        self._max_concurrency = max_concurrency
        self._system_prompt = system_prompt
        # 후처리(postprocess.refine)를 끄면 프롬프트 v2 때와 같은 경로다. 비교 실행에만 쓴다.
        self._refine = refine
        self._json_schema = build_json_schema()

    def __call__(self, analysis_input: AnalysisInput) -> AnalysisOutput:
        started_at = analysis_input.started_at
        extraction_started = self._clock()
        system_prompt = self._system_prompt if self._system_prompt is not None else load_prompt()
        units = self._select(analysis_input)
        indexes = {id(source): SourceIndex(source) for source in analysis_input.sources}
        # 제외 제목 찾기(출처마다 하나). 항목 나누기는 조건이 처음 나올 때 한 번만 한다.
        titles = {id(source): ExclusionTitles(source) for source in analysis_input.sources}
        # 인용문 바로 뒤의 글 찾기(출처마다 하나). 국적 조건이 나올 때만 쓴다.
        tails = {id(source): QuoteTails(source) for source in analysis_input.sources}

        def run(unit: ExtractionUnit) -> _UnitResult:
            index = indexes.get(id(unit.source)) or SourceIndex(unit.source)
            unit_titles = titles.get(id(unit.source)) or ExclusionTitles(unit.source)
            unit_tails = tails.get(id(unit.source)) or QuoteTails(unit.source)
            return self._run_unit(unit, index, unit_titles, unit_tails, system_prompt, started_at)

        results: list[_UnitResult] = []
        if units:
            workers = max(1, min(self._max_concurrency, len(units)))
            with ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="condition-extraction"
            ) as pool:
                # map은 입력 순서대로 결과를 준다. 조건 순서가 출처 순서(본문, 첨부)를 따른다.
                results = list(pool.map(run, units))

        failed = sum(result.status is _UnitStatus.FAILED for result in results)
        not_started = sum(result.status is _UnitStatus.NOT_STARTED for result in results)
        succeeded = len(results) - failed - not_started
        if failed and not succeeded:
            raise ConditionExtractionError(
                f"LLM 호출이 모두 실패했습니다 failed={failed} notStarted={not_started}"
            )

        collected = [requirement for result in results for requirement in result.requirements]
        refined = sum((result.refined for result in results), Counter())
        merged = 0
        if self._refine:
            # 공고 단위 규칙: 함께 만족할 수 없거나 기준이 갈린 필수 값 조건을 낮추거나 합친다.
            # 중복 제거보다 먼저 한다. 낮춰진 조건은 값이 없어 인용문까지 같아야 중복으로 지워진다.
            # 합쳐서 줄어든 조건은 놓친 조건이 아니므로 requirementsComplete를 낮추지 않는다.
            nationality_values = frozenset().union(*(r.nationality_values for r in results))
            grouped = refine_group(collected, nationality_values=nationality_values)
            refined.update(rule for rule in grouped.applied if rule is not None)
            merged = len(collected) - len(grouped.requirements)
            collected = grouped.requirements
        # 등급은 후처리와 중복 제거가 끝난 조건에 붙인다. required가 낮춰진 조건이 3으로 가야 한다.
        requirements = [with_priority(item) for item in _remove_duplicates(collected)]
        dropped = sum(sum(result.dropped.values()) for result in results)
        complete = (
            not self._always_incomplete
            and not analysis_input.skipped
            and failed == 0
            and not_started == 0
            and dropped == 0
        )
        # 신청 기간은 complete를 정한 뒤에 따로 구한다. 구절이 없거나 버려져도 complete는 그대로다.
        period_quotes = [
            (result.period_quote, result.period_quote_labeled)
            for result in results
            if result.period_quote is not None
        ]
        period = _application_period(
            analysis_input, period_quotes, keep_unlabeled_text=KEEP_UNLABELED_PERIOD_TEXT
        )
        logger.info(
            "조건 추출 완료 scholarshipId=%s version=%s model=%s effort=%s promptVersion=%s "
            "units=%d failed=%d notStarted=%d extracted=%d kept=%d dropped=%d downgraded=%d "
            "textCleared=%d gpaScaleCleared=%d deduped=%d complete=%s "
            "inputTokens=%d outputTokens=%d seconds=%.3f noiseDropped=%d refined=%s merged=%d "
            "priority=%s periodQuotes=%d periodQuotesDropped=%d period=%s "
            "periodQuotesUnlabeled=%d",
            analysis_input.scholarship_id,
            analysis_input.scholarship_version,
            self._llm.model,
            self._llm.reasoning_effort,
            PROMPT_VERSION,
            len(results),
            failed,
            not_started,
            sum(result.extracted for result in results),
            len(requirements),
            dropped,
            sum(result.downgraded for result in results),
            sum(result.text_cleared for result in results),
            sum(result.gpa_scale_cleared for result in results),
            len(collected) - len(requirements),
            complete,
            sum(result.input_tokens for result in results),
            sum(result.output_tokens for result in results),
            self._clock() - extraction_started,
            sum(result.noise_dropped for result in results),
            _format_reasons(refined),
            merged,
            _format_priorities(requirements),
            len(period_quotes),
            sum(result.period_quote_dropped for result in results),
            _period_kind(period),
            sum(not labeled for _, labeled in period_quotes),
        )
        return AnalysisOutput(
            requirements_complete=complete, requirements=requirements, application_period=period
        )

    def _run_unit(
        self,
        unit: ExtractionUnit,
        index: SourceIndex,
        titles: ExclusionTitles,
        tails: QuoteTails,
        system_prompt: str,
        started_at: float,
    ) -> _UnitResult:
        label = f"documentId={unit.source.document_id or '-'} part={unit.part}/{unit.total}"
        attempt = 0
        while True:
            elapsed = self._clock() - started_at
            if elapsed >= NEW_CALL_CUTOFF_SECONDS:
                logger.warning(
                    "LLM 호출 생략 %s attempt=%d reason=time_budget elapsedSeconds=%.3f",
                    label,
                    attempt + 1,
                    elapsed,
                )
                return _UnitResult(_UnitStatus.FAILED if attempt else _UnitStatus.NOT_STARTED)

            attempt += 1
            timeout = min(CALL_TIMEOUT_SECONDS, HARD_STOP_SECONDS - elapsed)
            call_started = self._clock()
            try:
                response = self._llm.complete(
                    system=system_prompt,
                    user=unit.text,
                    schema_name=SCHEMA_NAME,
                    json_schema=self._json_schema,
                    timeout=timeout,
                )
                items, period_quote = _parse_output(response.text)
            except Exception as exc:  # 이 조각만 실패로 끝낸다. 다른 조각의 결과는 유지한다.
                retry = isinstance(exc, LlmCallError) and exc.retryable and attempt == 1
                self._log_failure(label, attempt, exc, self._clock() - call_started, retry)
                if not retry:
                    return _UnitResult(_UnitStatus.FAILED)
                self._sleep(RETRY_WAIT_SECONDS)
                continue

            result = _UnitResult(
                _UnitStatus.OK,
                extracted=len(items),
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
            )
            for item in _expand_nationality_in(items) if self._refine else items:
                converted = _convert(item, index)
                if isinstance(converted, DropReason):
                    result.dropped[converted] += 1
                    continue
                result.downgraded += converted.downgraded
                result.text_cleared += converted.text_cleared
                result.gpa_scale_cleared += converted.gpa_scale_cleared
                requirement = converted.requirement
                if requirement.field == NATIONALITY_FIELD and requirement.required:
                    # _convert를 거친 국적 조건은 EQ와 두 값 가운데 하나다.
                    result.nationality_values.add(requirement.expected_value)
                if self._refine:
                    # 인용문이 "선발제외대상" 같은 제목 아래의 항목이면 그 제목을 함께 넘긴다.
                    # 국적 조건이면 인용문이 원문에서 놓인 자리 바로 뒤의 글도 넘긴다(잘린 단서).
                    quote = requirement.source_quote or ""
                    refined = refine_requirement(
                        requirement,
                        exclusion_title=titles.find(quote),
                        quote_tails=tails.find(quote)
                        if requirement.field == NATIONALITY_FIELD
                        else (),
                    )
                    result.refined.update(refined.rules)
                    if refined.requirement is None:
                        # 자격 조건이 아닌 문장이다. 놓친 조건이 아니라서 dropped로 세지 않는다.
                        result.noise_dropped += 1
                        continue
                    requirement = refined.requirement
                result.requirements.append(requirement)
            if period_quote is not None:
                # 조건의 인용문과 같은 대조다. 이 조각의 출처에 글자 그대로 없으면 버린다.
                period_match = index.locate(period_quote)
                if period_match is None:
                    result.period_quote_dropped = True
                else:
                    result.period_quote = period_match.quote
                    result.period_quote_labeled = has_application_label(
                        unit.source, period_match.quote
                    )
            logger.info(
                "LLM 호출 %s attempt=%d seconds=%.3f inputTokens=%d outputTokens=%d "
                "extracted=%d kept=%d dropped=%d downgraded=%d textCleared=%d gpaScaleCleared=%d "
                "reasons=%s noiseDropped=%d refined=%s periodQuote=%s",
                label,
                attempt,
                self._clock() - call_started,
                result.input_tokens,
                result.output_tokens,
                result.extracted,
                len(result.requirements),
                sum(result.dropped.values()),
                result.downgraded,
                result.text_cleared,
                result.gpa_scale_cleared,
                _format_reasons(result.dropped),
                result.noise_dropped,
                _format_reasons(result.refined),
                _period_quote_status(result),
            )
            return result

    @staticmethod
    def _log_failure(
        label: str, attempt: int, exc: Exception, seconds: float, will_retry: bool
    ) -> None:
        # 예외 메시지에는 요청·응답 내용이 섞일 수 있어 종류만 남긴다.
        if isinstance(exc, LlmCallError):
            kind, status, error_type = exc.kind.value, exc.status, exc.error_type
        elif isinstance(exc, _BadOutput):
            kind, status, error_type = "bad_output", None, None
        else:
            kind, status, error_type = "unexpected", None, type(exc).__name__
        logger.warning(
            "LLM 호출 실패 %s attempt=%d kind=%s status=%s errorType=%s seconds=%.3f willRetry=%s",
            label,
            attempt,
            kind,
            status if status is not None else "-",
            error_type or "-",
            seconds,
            will_retry,
        )


class _BadOutput(Exception):
    """LLM 응답이 {"conditions": [...]} 모양이 아니다."""


def _parse_output(text: str) -> tuple[list[object], str | None]:
    """LLM 응답에서 조건 목록과 신청 기간 구절을 꺼낸다.

    조건 목록이 없으면 _BadOutput(호출 실패)이다. 신청 기간 키는 없거나 문자열이 아니거나 공백뿐이면
    구절 없음(None)으로 본다. 그것 때문에 조건까지 버리지 않는다.
    """
    try:
        data = json.loads(text)
    except ValueError:
        raise _BadOutput from None
    conditions = data.get("conditions") if isinstance(data, dict) else None
    if not isinstance(conditions, list):
        raise _BadOutput
    quote = data.get(PERIOD_QUOTE_KEY)
    if not isinstance(quote, str) or not normalize_whitespace(quote):
        quote = None
    return conditions, quote


def _application_period(
    analysis_input: AnalysisInput,
    quotes: list[tuple[str, bool]],
    *,
    keep_unlabeled_text: bool,
) -> ApplicationPeriod | None:
    """원문 대조를 통과한 구절들(본문 먼저, 그다음 첨부 순서)에서 신청 기간을 정한다.

    quotes는 (구절, 신청 기간 항목에 적힌 것인지)다. 항목에 적힌 구절 가운데 날짜가 읽히는 첫 구절을
    쓰고, 그런 구절이 없으면 첫 구절을 원문만으로 쓴다. 쓸 구절이 없으면 None.

    항목에 적히지 않은 구절에서는 날짜를 읽지 않는다. keep_unlabeled_text가 False면 그 구절은 없는
    것으로 보고, True면 날짜를 읽지 않는 후보로 남긴다. 그때는 날짜를 낸 구절이 없으면 출처 순서의
    첫 구절이 원문만으로 남는다.
    """
    labeled = [quote for quote, is_labeled in quotes if is_labeled]
    period = None
    if labeled:
        period = choose_period(
            labeled,
            published=analysis_input.published_date,
            title=analysis_input.title,
            body=_body_text(analysis_input),
        )
    if keep_unlabeled_text and quotes and (period is None or not period.has_date):
        return ApplicationPeriod(text=quotes[0][0].strip())
    return period


def _body_text(analysis_input: AnalysisInput) -> str | None:
    for source in analysis_input.sources:
        if source.kind is SourceKind.BODY:
            return " ".join(page.text for page in source.pages)
    return None


def _period_kind(period: ApplicationPeriod | None) -> str:
    """로그용. 날짜를 읽었으면 dates, 원문만 있으면 text, 구절이 없으면 none."""
    if period is None or period.text is None:
        return "none"
    return "dates" if period.has_date else "text"


def _period_quote_status(result: _UnitResult) -> str:
    """로그용. 구절의 내용은 담지 않는다."""
    if result.period_quote is not None:
        return "found" if result.period_quote_labeled else "unlabeled"
    return "not_found" if result.period_quote_dropped else "none"


@dataclass(frozen=True)
class _Converted:
    requirement: Requirement
    # 깨진 숫자, 없는 값, 0 이하 값, 18 이하의 최대 나이 때문에 TEXT로 낮췄다.
    downgraded: bool
    # TEXT 조건에 붙어 온 값(expectedValue, gpaScale)을 지웠다.
    text_cleared: bool
    # 인용문에 적혀 있지 않은 gpaScale을 지웠다.
    gpa_scale_cleared: bool


def _expand_nationality_in(items: list[object]) -> list[object]:
    """필수 국적 IN을 값마다 EQ 하나로 편다. 값이 모두 KOREAN·FOREIGNER일 때만.

    Backend는 국적 IN을 받지 않아 _convert가 other + TEXT로 바꾸는데, 그러면 값이 사라져 공고 단위
    규칙(refine_group)이 보지 못한다. "내국인 학생 및 외국인 유학생"에서 모델이 KOREAN은 EQ로,
    FOREIGNER는 IN으로 내면 필수 KOREAN만 남아 외국인 유학생이 부적격이 된다. EQ로 펴면 함께 만족할
    수 없는 필수 조건이 되어 refine_group이 모두 낮춘다. 값이 하나인 IN은 EQ와 뜻이 같다.
    refine_group에 기대는 변환이라 후처리를 끈 실행에서는 하지 않는다.
    """
    expanded: list[object] = []
    for item in items:
        values = _nationality_in_values(item)
        if values is None:
            expanded.append(item)
        else:
            expanded.extend({**item, "operator": "EQ", "expectedValue": value} for value in values)
    return expanded


def _nationality_in_values(item: object) -> list[str] | None:
    if not isinstance(item, dict):
        return None
    if item.get("field") != NATIONALITY_FIELD or item.get("operator") != "IN":
        return None
    if item.get("required") is not True:
        return None
    values = item.get("expectedValue")
    if not isinstance(values, list) or not values:
        return None
    if not all(type(value) is str and value in NATIONALITY_VALUES for value in values):
        return None
    return list(dict.fromkeys(values))


def _convert(item: object, index: SourceIndex) -> _Converted | DropReason:
    """LLM 조건 하나를 응답 조건으로 바꾼다. 뺄 때는 이유를 돌려준다."""
    try:
        condition = _LlmCondition.model_validate(item)
    except ValidationError:
        return DropReason.SCHEMA

    if not normalize_whitespace(condition.source_quote):
        return DropReason.QUOTE_EMPTY
    if not condition.description.strip():
        # 계약 검증기와 같은 규칙(contract_validator의 description 검사). 여기서 미리 빼야
        # 중복 제거가 빈 사본을 남기고 정상 사본을 버리는 일이 없다.
        return DropReason.DESCRIPTION_EMPTY
    match = index.locate(condition.source_quote)
    if match is None:
        return DropReason.QUOTE_NOT_FOUND

    field_name = condition.field
    operator = condition.operator
    expected = condition.expected_value
    gpa_scale = condition.gpa_scale
    downgraded = False
    text_cleared = False
    gpa_scale_cleared = False
    if condition.field in GPA_FIELDS and operator != "TEXT" and has_broken_decimal(match.quote):
        # "3. 5"처럼 원문 숫자가 갈라졌다. 값을 추측하지 않고 확인 필요 조건으로 낮춘다.
        operator, expected, gpa_scale = "TEXT", None, None
        downgraded = True
    elif operator != "TEXT" and _has_no_usable_value(condition.field, expected):
        # 값 연산자인데 값이 없거나 0 이하다("나이 0 이상"). 모델이 값으로 옮기지 못한 조건이다.
        # 그대로 두면 값이 없는 조건은 계약 6번 위반으로 빠지고, 0은 뜻 없는 조건으로 나간다.
        # 문장은 남기고 확인 필요 조건으로 낮춘다.
        operator, expected, gpa_scale = "TEXT", None, None
        downgraded = True
    elif _is_child_age_limit(condition.field, operator, expected):
        # "만 14세 미만은 법정대리인 서명"처럼 서류 안내 문장의 나이가 최대 나이 조건으로 나올 때가
        # 있다. 그대로 두면 대학생이 모두 나이에서 탈락한다. 확인 필요 조건으로 낮춘다.
        operator, expected, gpa_scale = "TEXT", None, None
        downgraded = True
    elif operator == "TEXT" and (expected is not None or gpa_scale is not None):
        # TEXT는 "값으로 옮기지 않은 조건"이다. Backend는 TEXT 조건의 값을 쓰지 않으므로
        # 지워도 뜻이 같다. 그대로 두면 계약 6-3·6-4 위반으로 조건이 통째로 빠진다.
        expected, gpa_scale = None, None
        text_cleared = True
    elif gpa_scale is not None and not quote_has_number(match.quote, gpa_scale):
        # 만점은 원문에 적혀 있을 때만 옮긴다. 인용문에 그 숫자가 없으면 모델이 지어낸 값이다.
        # 조건과 기준 점수는 그대로 두고 gpaScale만 지운다.
        gpa_scale = None
        gpa_scale_cleared = True
    if field_name == NATIONALITY_FIELD:
        if gpa_scale is not None:
            # 국적에는 만점이 없다. 그대로 두면 계약 위반으로 조건이 빠진다.
            gpa_scale = None
            gpa_scale_cleared = True
        if not has_valid_expected_value(field_name, operator, expected):
            # Backend는 국적 조건을 EQ와 KOREAN·FOREIGNER 두 값으로만 받는다. TEXT, IN, 다른 값은
            # 조건 하나가 아니라 응답 전체를 버리게 만든다. 문장은 남기고, 정해진 항목이 없는
            # 확인 필요 조건(other + TEXT)으로 바꾼다.
            downgraded = downgraded or operator != "TEXT"
            field_name, operator, expected = OTHER_FIELD, "TEXT", None
    expected = _normalize_expected_value(field_name, operator, expected)

    location = None
    if match.document_id is not None:
        location = SourceLocation(document_id=match.document_id, page=match.page, section=None)
    try:
        requirement = Requirement(
            field=field_name,
            operator=operator,
            expected_value=expected,
            gpa_scale=gpa_scale,
            required=condition.required,
            description=condition.description,
            source_quote=match.quote,
            source_location=location,
        )
    except ValidationError:
        return DropReason.SCHEMA
    return _Converted(requirement, downgraded, text_cleared, gpa_scale_cleared)


def _has_no_usable_value(field_name: str, expected: object) -> bool:
    """값 연산자 조건의 값이 없거나(null, 빈 배열) 어떤 학생에게도 뜻이 없는 수인지.

    나이·학년·학점·봉사 시간은 0 이하, 소득 구간은 음수가 그렇다(0구간은 실제로 쓰는 값이다).
    값이 그럴듯하지만 틀린 조건은 여기서 가리지 못한다.
    """
    if expected is None:
        return True
    values = expected if type(expected) is list else [expected]
    if not values:
        return True
    numbers = [value for value in values if type(value) is int or type(value) is float]
    if field_name in NUMERIC_FIELDS:
        return any(number <= 0 for number in numbers)
    if field_name == INCOME_FIELD:
        return any(number < 0 for number in numbers)
    return False


def _is_child_age_limit(field_name: str, operator: str, expected: object) -> bool:
    """최대 나이가 MAX_CHILD_AGE_LIMIT 이하인 나이 조건인지("만 18세 이하").

    대학생 대상 장학금의 자격으로 보기 어려운 값이다. 개발용 공고에서 보호자 동의 안내 문장이
    이렇게 나온 것을 보고 정한 기준이고, 새 공고로 검증하지 못했다.
    """
    if field_name != AGE_FIELD or operator != "LTE":
        return False
    return (type(expected) is int or type(expected) is float) and expected <= MAX_CHILD_AGE_LIMIT


def _normalize_expected_value(field_name: str, operator: str, expected: object) -> object:
    """뜻이 같은 값의 JSON 표기만 계약에 맞춘다. 값을 추측하거나 뜻을 바꾸지 않는다."""
    if field_name in INTEGER_FIELDS:
        if type(expected) is list:
            expected = [_whole_float_to_int(value) for value in expected]
        else:
            expected = _whole_float_to_int(expected)
    if (
        field_name == INCOME_FIELD
        and operator in ("GTE", "LTE")
        and type(expected) is str
        and _ASCII_DIGITS.fullmatch(expected)
    ):
        # 계약 7번: 소득 구간의 이상/이하는 숫자만 받는다. "4"는 4와 같은 뜻이다.
        # "나", "4구간"처럼 숫자로 바꿀 수 없는 값은 그대로 두고 계약 검증기에 맡긴다.
        expected = int(expected)
    return expected


def _whole_float_to_int(value: object) -> object:
    if type(value) is float and value.is_integer():
        return int(value)
    return value


def _format_priorities(requirements: list[Requirement]) -> str:
    """등급별 개수만 적는다(예: "1:2,2:9,3:1,null:0"). 조건의 내용은 담지 않는다."""
    counts = Counter(requirement.priority for requirement in requirements)
    return ",".join(
        f"{'null' if grade is None else grade}:{counts[grade]}" for grade in (1, 2, 3, None)
    )


def _remove_duplicates(requirements: list[Requirement]) -> list[Requirement]:
    """같은 조건은 하나만 남긴다. 남은 조건의 순서는 바꾸지 않는다.

    1단계: 구조와 인용문이 모두 같은 조건(_duplicate_key)은 하나만 남긴다.
    2단계: 학년·학적·성별·국적의 값 조건은 여러 출처에서 나왔으면 인용문이 달라도 한 출처의 것만
    남긴다(_value_only_key). 같은 출처 안에서는 1단계까지만 한다. 한 문서 안에서 인용문이 다르면
    대상 집단이나 학기 같은 단서가 다른 조건일 수 있다.

    남기는 쪽은 두 단계 모두 본문이다. 본문 인용문은 공고 화면에서 바로 찾아볼 수 있고,
    첨부 인용문은 파일을 열어야 확인된다. 본문에 없으면 먼저 나온 첨부의 것을 남긴다.
    어느 첨부가 더 나은 근거인지 가릴 기준이 없어서, 실행마다 결과가 같도록 순서로 정했다.
    """
    chosen: dict[tuple[object, ...], int] = {}
    for position, requirement in enumerate(requirements):
        key = _duplicate_key(requirement)
        current = chosen.get(key)
        if current is None or (
            _source_of(requirements[current]) is not None and _source_of(requirement) is None
        ):
            # 출처는 본문, 첨부 순서로 오므로 보통은 앞의 것이 본문이다.
            # 순서가 달라도 본문을 남긴다.
            chosen[key] = position
    unique = [requirements[position] for position in sorted(chosen.values())]

    kept_source: dict[tuple[object, ...], str | None] = {}
    for requirement in unique:
        key = _value_only_key(requirement)
        if key is None:
            continue
        source = _source_of(requirement)
        if key not in kept_source or (kept_source[key] is not None and source is None):
            kept_source[key] = source
    return [
        requirement
        for requirement in unique
        if (key := _value_only_key(requirement)) is None
        or _source_of(requirement) == kept_source[key]
    ]


def _source_of(requirement: Requirement) -> str | None:
    """조건이 나온 출처. 본문이면 None, 첨부면 그 문서의 documentId."""
    location = requirement.source_location
    return None if location is None else location.document_id


def _duplicate_key(requirement: Requirement) -> tuple[object, ...]:
    # 연도·학기("2026년 1학기"), 거주 기간("2년 이상")처럼 값에 담기지 않는 단서는 인용문에만 있다.
    # 그래서 operator와 관계없이 인용문(공백을 정리한 것)까지 같아야 같은 조건으로 본다.
    # 같은 조건이 두 번 남는 것은 판정에 영향이 없지만, 다른 조건을 잃으면 학생이 놓친다.
    #
    # 제외 조건인지도 함께 본다. 인용문이 같아도 뜻이 반대일 수 있다. 본문의 "재학생"(자격)과
    # 첨부의 제외 제목 아래 "재학생"(제외 대상)은 후처리 뒤 둘 다 TEXT라 구조와 인용문이 같다.
    # 설명만 다르다("재학생이어야 한다" / "선발제외대상: 재학생").
    return (*_structure_key(requirement), requirement.source_quote, is_exclusion(requirement))


def _value_only_key(requirement: Requirement) -> tuple[object, ...] | None:
    # 학년·학적·성별·국적의 값 조건은 Backend가 값만 비교해서 판정하므로 값이 같으면 판정도 같다.
    # 본문과 첨부는 표현이 달라 인용문이 다르고, 그대로 두면 화면에 같은 조건이 두 번 보인다.
    # TEXT 조건은 값이 없고 인용문이 곧 내용이라 여기에 넣지 않는다.
    if requirement.field not in VALUE_ONLY_FIELDS or requirement.operator == "TEXT":
        return None
    return _structure_key(requirement)


def _structure_key(requirement: Requirement) -> tuple[object, ...]:
    value = requirement.expected_value
    if type(value) is list:
        # ["ENROLLED", "ON_LEAVE"]와 ["ON_LEAVE", "ENROLLED"]는 같은 조건이다.
        value_key = json.dumps(sorted(json.dumps(element) for element in value))
    else:
        # 3, 3.0, "3"은 서로 다른 값으로 본다.
        value_key = json.dumps(value)
    return (
        requirement.field,
        requirement.operator,
        requirement.required,
        value_key,
        json.dumps(requirement.gpa_scale),
    )


def _format_reasons(dropped: Counter) -> str:
    if not dropped:
        return "-"
    return ",".join(f"{reason.value}:{count}" for reason, count in sorted(dropped.items()))

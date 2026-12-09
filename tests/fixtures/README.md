# 테스트 fixtures

Backend가 실제로 주고받는 JSON 예시입니다. AI 서버의 요청·응답 스키마가 Backend와 맞는지 확인하는 계약 테스트에 씁니다.

- 출처: `f5-dev-team/backend` develop `dc8753f`
- Backend 테스트가 바뀌면 이 파일들도 다시 맞춰야 합니다.

| 파일 | 출처 | 옮기면서 바꾼 것 |
|---|---|---|
| `document_analysis_request.json` | `DocumentAnalysisClientTest`의 `new DocumentAnalysisRequest("1001", 2, null, List.of(new Document("3001", "scholarship-originals/example.pdf")), "2023-12-08", "장학 공고")` | 원본은 JSON 문자열이 아니라 Java 레코드 생성자다. 레코드 필드 순서(`scholarshipId`, `scholarshipVersion`, `sourceText`, `documents`, `publishedDate`, `title`)대로 JSON으로 옮겨 적었다 |
| `document_analysis_request_text_only.json` | `DocumentAnalysisClientTest`의 `new DocumentAnalysisRequest("1001", 2, "본문", List.of(), null, "장학 공고")` | 위와 같음 |
| `document_analysis_accepted.json` | `DocumentAnalysisClientTest`의 POST 응답 문자열 | 없음 |
| `document_analysis_result_empty.json` | `DocumentAnalysisClientTest`의 GET 응답 문자열 | 들여쓰기 제거. 원본에 없는 신청 기간 키 3개를 `null`로 덧붙였다(아래 참고) |
| `document_analysis_result_completed.json` | `DocumentAnalysisIntegrationTest`의 `result()` | 원본의 `%d` 세 자리에 값을 넣었다: `scholarshipId` `"1001"`, `scholarshipVersion` `2`, `sourceLocation.documentId` `"3001"` (들여쓰기 제거). 원본에 없는 `priority`와 신청 기간 키 3개를 `null`로 덧붙였다(아래 참고) |
| `document_analysis_result_period_priority.json` | `DocumentAnalysisIntegrationTest`의 `storesOptionalPriorityWithTheAnalyzedVersion` 응답 문자열(`priority` 3인 경우) | `%d`에 `"1001"`을 넣었다. 원본에 없는 조건 키(`gpaScale`, `sourceQuote`, `sourceLocation`)를 `null`로 덧붙였다(아래 참고) |

`null`로 덧붙인 키: Backend는 `priority`와 신청 기간 키(`applicationStartAt`, `applicationEndAt`, `applicationPeriodText`)가 없어도, `null`이어도 받습니다. AI 서버는 값이 없을 때 키를 빼지 않고 `null`로 내보내므로, 응답 fixture는 AI가 실제로 내보내는 모양(키가 모두 있음)으로 적었습니다.

주의: `DocumentAnalysisClientTest`는 엄격 설정이 없는 `new JsonMapper()`로 읽고, `DocumentAnalysisIntegrationTest`의 `result()`는 Backend 실제 설정(`JsonConfig`: 모르는 필드 거부, 타입 자동 변환 없음)으로 읽습니다.

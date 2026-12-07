---
title: "[코드 기록] 재무예측 LLM — FastAPI·Nginx 연동과 응답 타입 수정"
date: 2026-12-07T00:03:00+09:00
tags: ["코드분석", "FastAPI", "Nginx", "재무예측", "개발기록"]
categories: ["ML/AI"]
summary: "브라우저와 GPU 서버 사이 프록시를 구성하고, 응답 객체·배열 불일치와 배치 추론 비용을 정리한 기록."
toc: true
draft: false
post_group: devlog
---

[시리즈 안내]({{< relref "posts/financial-llm-devlog" >}}) · 이전: [정보누수 수정]({{< relref "posts/financial-llm-leakage" >}})

2026년 1월 12·13일에는 모델과 웹 UI를 연결했다. 모델이 GPU 서버에서 실행된다는 사실과 브라우저가 그 서버에 접근할 수 있다는 사실은 별개였다.

## 브라우저와 서버의 네트워크 경로

```text
브라우저 → 웹 서버 → Nginx /api → GPU 서버의 FastAPI → 모델
```

웹 서버에서 GPU 서버로 요청이 성공해도 사용자 PC의 브라우저는 내부 서버 주소에 접근할 수 없었다. 프론트엔드는 같은 사이트의 `/api`로 요청하고 웹 서버가 전달하는 구조로 바꿨다. 다음의 호스트 이름은 공개용 예시다.

```nginx
location /api/ {
    proxy_pass http://gpu-backend.internal:8000/;
    proxy_http_version 1.1;
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_read_timeout 120s;
}
```

이 예제에서 `proxy_pass` 끝의 슬래시 때문에 `/api/health`는 백엔드의 `/health`로 전달된다. 실제 호스트와 전체 웹 서버 설정은 각 환경에 맞춰 구성한다.

프론트엔드의 호출은 다음처럼 상대 경로로 정리했다.

```typescript
export async function getPrediction(data: unknown) {
  const response = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
  if (!response.ok) throw new Error("predict failed");
  return response.json();
}
```

## 객체와 배열을 혼동한 오류

연결 후에는 다음 오류가 발생했다.

```text
predictions.filter is not a function
```

서버가 `predictions`를 객체로 반환했지만 프론트엔드는 배열로 보고 `.filter()`를 호출했다.

```json
{
  "predictions": {
    "매출액": 12.0,
    "영업이익": 4.3
  }
}
```

임시로 프론트에서 변환할 수 있다.

```typescript
const predictions = Object.entries(result.predictions).map(
  ([name, value]) => ({ name, value })
);
```

후속 기록에서는 서버 응답 자체를 UI가 기대하는 배열로 맞췄다. 아래 수치는 구조를 설명하기 위한 가상 예제다.

```json
{
  "predictions": [
    {
      "targetName": "매출액",
      "targetType": "rate",
      "currentValue": 100000000,
      "predictedValue": 112000000,
      "changeRate": 12.0,
      "unit": "원"
    }
  ]
}
```

같은 맥락에서 FastAPI의 response model도 실제 반환하는 dict·list 구조와 일치시켜야 한다. 네트워크 상태 확인과 응답 스키마 검증을 나눠 확인하니 오류 위치를 좁히기 쉬웠다.

## 전체 예측과 설명 생성을 나누기

전체 기업마다 LM 설명을 생성하는 비용이 커서 두 단계 배치 작업을 구성했다.

| 단계 | 대상 | 처리 |
| --- | --- | --- |
| 1 | 전체 테스트 샘플 | 수치 예측과 오차 저장 |
| 2 | 선택한 데모 샘플 | 설명 생성 |

원문에는 오차가 작은 샘플을 선별하는 스크립트도 있다. 이 결과는 **데모 사례**로 표시해야 하며 전체 성능의 근거로 사용해서는 안 된다. 전체 테스트 지표와 선별 조건·샘플 수를 따로 보관한다.

## 당시 확인된 결과와 남은 검증

1월 12일 기록에는 서버 간 포트 연결 문제가 남아 있었고, 13일 후속 기록에는 프록시 연결과 프론트 타입 불일치를 해결하고 차트 렌더링을 확인했다고 적혀 있다. 앞선 미완료 체크리스트를 현재 상태로 가져오지 않고 후속 기록과 함께 읽었다.

이 게시 작업에서는 실제 운영 서버 접속이나 모델 API 호출을 수행하지 않았다. 위 코드는 당시 문제와 해결 방식을 공개용 주소로 정리한 예제다.

출처: 노션 「260112 일지」, 「260113 일지」.


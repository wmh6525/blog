---
title: "[개발기록] 재무예측 LLM — 정보누수 수정과 2단계 추론"
date: 2026-12-07T00:02:00+09:00
tags: ["코드분석", "연구노트", "LLM", "정보누수", "재무예측"]
categories: ["ML/AI"]
summary: "정답 텍스트를 본 hidden state로 예측하던 문제를 수정하고 수치 예측과 설명 생성을 나눈 과정."
toc: true
draft: false
post_group: devlog
---

[시리즈 안내]({{< relref "posts/financial-llm-devlog" >}}) · 이전: [LoRA 학습]({{< relref "posts/financial-llm-lora-training" >}}) · 다음: [서비스 연동]({{< relref "posts/financial-llm-serving" >}})

2026년 1월 7일 기록에는 전망·위기 분류 정확도가 첫 에포크부터 100%로 나온 문제가 있다. 정답이 포함된 텍스트를 읽은 뒤의 hidden state를 분류에 사용하고 있었다.

## 정답 태그를 지우는 것으로 끝나지 않았다

초기 입력에는 다음과 같이 정답 라벨이 들어 있었다.

```text
[REASON]
분석 내용…
전망: [OUTLOOK]고성장[/OUTLOOK]
현재 위기: [RISK]정상[/RISK]
[/REASON]
```

라벨 이후 토큰의 표현으로 분류하면 이미 정답 정보를 본 상태다. 1월 7·8일에는 정답 태그를 제거하고 헤드들이 같은 표현을 공유하도록 바꾸었다.

그러나 **1월 12일 기록에서는 설명 안에 다음 해 수치가 남아 있으면 `reason_end_pos`도 누수를 일으킬 수 있다**는 점을 다시 확인했다. 따라서 초기 수정안을 최종 해결책으로 소개해서는 안 된다. 정답을 목표 출력으로 학습하는 것 자체보다, 그 출력을 이미 읽은 표현으로 별도 예측 헤드를 평가하는 것이 문제였다.

## 예측 위치를 설명 시작점으로 옮기기

```text
현재(t) 정보 … [REASON] 정답(t+1)과 학습용 설명 [/REASON]
                  ↑
          회귀·분류가 읽는 위치
```

인과적 attention을 사용하는 언어모델에서는 이 시작 위치가 뒤쪽 설명을 보지 못하도록 해야 한다. 입력 프롬프트 자체에도 미래 수치나 미래 자료가 들어가면 안 된다.

아래는 공개 V3 코드의 핵심 발췌다.

```python
outputs = self.lm(
    input_ids=input_ids,
    attention_mask=attention_mask,
    labels=labels,
    output_hidden_states=True,
    return_dict=True,
)
last_hidden = outputs.hidden_states[-1]
batch_idx = torch.arange(input_ids.size(0), device=last_hidden.device)
shared_repr = last_hidden[batch_idx, reason_start_pos, :]

raw_reg = self.regression_head(shared_repr)
risk_logits = self.risk_classifier(shared_repr)
```

이 변경은 설명을 통해 정답을 보는 경로를 막기 위한 것이다. 피처 생성·연도 분할·자료 공개 시점까지 포함한 모든 누수 가능성을 자동으로 해결하는 것은 아니다.

## LM 라벨 마스킹

수치 헤드가 쓰는 표현과 언어모델의 학습 목표를 분리했다. LM은 설명 부분을 생성하도록 프롬프트와 패딩의 라벨을 무시한다.

```python
labels = input_ids.clone()
labels[:reason_start + 1] = -100
labels[attention_mask == 0] = -100
```

`[REASON]`과 `[/REASON]`은 특수 토큰으로 등록하고 embedding 크기를 맞춘다. 토큰 길이를 자를 때 종료 태그가 사라지면 샘플이 제외될 수 있으므로 제외 비율도 확인해야 한다.

## 추론을 두 단계로 나누기

| 단계 | 입력 | 출력 |
| --- | --- | --- |
| 1단계 | 현재 재무정보 + 설명 시작 토큰 | 재무 수치 예측, 위기 분류 |
| 2단계 | 현재 정보 + 1단계 예측 요약 | 설명 또는 JSON 리포트 |

설명 생성이 실패하면 규칙 기반 리포트로 대체하는 방향이 기록돼 있다. 생성 문장이 예측 숫자를 바꿔 쓰지 않는지 별도 확인도 필요하다.

1월 13일에는 reason 프롬프트를 바꾸면서 예측값도 달라졌다는 기록이 있다. 1단계 예측용 프롬프트를 고정하고 2단계 생성용 프롬프트를 분리하면 어떤 변경이 수치에 영향을 주는지 추적하기 쉽다.

## JSON을 문자열로 잘라내지 않기

1월 15일 기록에서는 evidence·root_causes·actions 같은 구조를 유지하며 토큰 길이를 줄이는 방식을 정리했다.

- evidence는 필수 지표를 남기고 선택 항목부터 줄인다.
- 설명·notes의 문장 길이를 줄인다.
- 직렬화 후 파싱과 필수 필드 검증을 수행한다.
- 생성 종료 태그와 토큰 예산을 확인한다.

이는 당시 설계 기록이며, 함께 공개한 전체 코드의 모든 함수가 이 JSON 사양까지 구현했다는 뜻은 아니다.

## 평가 해석에서 주의한 점

위기 분류 라벨을 현재 지표로 계산했다면 그 분류 성능은 현재 상태의 규칙을 얼마나 재현하는지를 보여준다. 미래 부실을 맞힌 정확도로 표현하면 안 된다.

누수 검증에는 학습·추론 입력 비교와 피처 생성 경로 점검이 필요하다. 초기 정확도가 낮다는 사실이나 최종 정확도가 100% 미만이라는 사실만으로 누수가 없다고 판정할 수 없다.

출처: 노션 「260107 일지」, 「260108 일지」, 「260112 일지」, 「260113 일지」, 「260115 일지」 및 V3 코드.


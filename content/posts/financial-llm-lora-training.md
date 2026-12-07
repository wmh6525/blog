---
title: "[코드 기록] 재무예측 LLM — 23개 타겟과 LoRA·DDP 학습"
date: 2026-12-07T00:01:00+09:00
tags: ["코드분석", "LoRA", "PyTorch", "DDP", "재무예측"]
categories: ["ML/AI"]
summary: "재무 항목별 변화율·비율 설계, LoRA 설정, 손실 가중치와 DDP 학습 과정의 시행착오."
toc: true
draft: false
post_group: devlog
---

[시리즈 안내와 공개 범위]({{< relref "posts/financial-llm-devlog" >}}) · 다음: [정보누수 수정]({{< relref "posts/financial-llm-leakage" >}})

2026년 1월 8·9·15일 노션 기록과 LoRA V3 코드를 정리한 글이다. 기업의 현재 재무정보로 다음 해 값을 예측할 때, 모든 항목에 같은 타겟 표현을 적용하기 어려웠다.

## 변화율과 복원식을 함께 설계하기

매출액·자산처럼 규모 차이가 큰 항목은 변화율로 바꾸었다. 현재 값이 음수이거나 0에 가까울 때도 정의되도록 분모를 제한했다.

```python
def encode_rate(current, future, min_denom=1e7):
    denom = max(abs(float(current)), min_denom)
    return (float(future) - float(current)) / denom * 100.0

def restore_rate(current, rate, min_denom=1e7):
    denom = max(abs(float(current)), min_denom)
    return float(current) + denom * float(rate) / 100.0
```

예를 들어 현재 -100, 미래 50이고 최소 분모가 1이라면 변화율은 150%다. 복원은 `-100 + 100 × 1.5 = 50`이다. 단순히 `current * (1 + rate / 100)`로 복원하면 부호가 틀어진다.

학습에서는 극단적인 변화율을 ±200%로 클리핑했다. **클리핑한 타겟으로는 원래 금액을 완전히 복원할 수 없다.** 평가에는 클리핑 비율과 금액 오차를 함께 남겨야 한다.

## 손익은 마진율로 표현하기

영업이익과 순이익은 적자·흑자 전환이 있어 작은 현재 값으로 변화율을 계산하면 매우 커진다. 그래서 다음 해 매출액 대비 비율을 타겟으로 두는 방향으로 확장했다.

| 타입 | 예시 | 표현 |
| --- | --- | --- |
| rate | 매출액·자산·부채 | 현재 대비 변화율 |
| margin | 영업이익·순이익 | 다음 해 매출액 대비 손익 비율 |
| cost_ratio | 매출원가·판관비 | 다음 해 매출액 대비 비용 비율 |
| cf_ratio | 영업활동현금흐름 | 다음 해 매출액 대비 현금흐름 비율 |

학습 타겟을 계산할 때 미래 매출액을 사용하는 것과 미래 매출액을 입력에 넣는 것은 구분해야 한다. 추론 시 비율에서 금액을 복원할 때는 **예측한 미래 매출액**을 사용한다.

타겟은 초기 6개에서 손익·자산·자본·부채·현금흐름을 포함하는 23개로 늘어났다. 정확한 목록은 [V3 코드](/blog/code/financial-llm/train_final_v3.py)의 `TARGET_COLS`와 `TARGET_TYPES`를 함께 보면 된다.

## LoRA 설정

다음은 원문 LoRA V3 코드의 설정을 발췌한 것이다.

```python
from peft import LoraConfig, TaskType, get_peft_model

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
)
base_lm = get_peft_model(base_lm, lora_config)
```

베이스 모델은 `Qwen/Qwen2.5-14B-Instruct`다. LoRA가 적용된 언어모델 위에 회귀 헤드와 위기 분류 헤드를 연결한다. 다른 비공개 학습 기법의 코드를 이름만 바꾼 예제가 아니다.

## 출력 범위와 손실 함수

타겟을 100으로 나눈 스케일에 맞춰 출력 범위를 제한했다.

```python
import torch

def activate_target(raw, target_type):
    if target_type == "rate":
        return 2.0 * torch.tanh(raw / 2.0)
    if target_type in ("margin", "cf_ratio"):
        return 0.5 * torch.tanh(raw / 0.5)
    if target_type == "cost_ratio":
        return 1.5 * torch.sigmoid(raw)
    raise ValueError(target_type)
```

회귀에는 타겟별 가중치를 둔 Smooth L1을 사용했다. 다중 태스크 손실은 언어 생성, 회귀, 위기 분류를 구분한다.

```python
loss = (
    lambda_lm * lm_loss
    + lambda_reg * reg_loss
    + lambda_risk * risk_loss
)
```

원문에서는 `lm_loss`에 회귀 가중치를 잘못 곱한 부분을 수정한 기록이 있다. 타겟 수도 버전마다 달라지므로, 과거 6개 타겟의 가중치 배열을 23개 타겟 코드에 그대로 붙이면 안 된다.

## DDP 실행에서 바뀐 점

기록의 DDP 구성은 GPU마다 프로세스를 하나 두고 모델 전체를 복제한다. `device_map="auto"`로 모델을 분산하는 구성과 섞지 않았다.

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun \
  --nproc_per_node=2 --master_port=29505 train_final_v3.py \
  --train_path ./final_data/train.parquet \
  --val_path ./final_data/val.parquet \
  --epochs 10 --batch_size 4 --grad_accum 4
```

이 설정의 전역 배치 크기는 `2 × 4 × 4 = 32`다. 각 GPU에는 베이스 모델과 학습 중간값 등이 들어갈 메모리가 필요하다. LoRA를 쓴다는 이유만으로 14B 모델이 작은 GPU에 반드시 들어가는 것은 아니다.

## 코드 재사용 시 남은 점검

공개 파일은 당시 코드 보관본이며, 실행 환경을 고정한 배포 패키지는 아니다. 특히 DDP에서 rank 0의 early stopping 결정을 다른 rank와 공유하는지, 검증 지표를 rank 전체에서 집계하는지, 마지막 누적 배치의 optimizer step이 실행되는지를 점검해야 한다. 이 글을 작성하며 GPU 학습을 다시 실행하지 않았다.

출처: 노션 「260108 일지」, 「260109 일지」, 「260115 일지」, V3 전체 코드 기록.


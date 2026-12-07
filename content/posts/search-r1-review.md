---
title: "[논문 리뷰] Search-R1 — 강화학습으로 LLM에게 '언제, 무엇을 검색할지' 스스로 배우게 하기"
date: 2026-04-14
tags: ["논문리뷰", "RAG", "LLM", "강화학습", "Search-R1"]
categories: ["ML/AI"]
summary: "Search-R1 논문 상세 리뷰. DeepSeek-R1의 RL 접근법을 검색 증강으로 확장하여, 지도 학습 라벨 없이 LLM이 추론과 검색을 자율적으로 교차 수행하는 법을 학습한다. RAG 대비 +41.8% 성능 향상."
math: true
toc: true
draft: false
topics: ["학습법", "검색·RAG"]
fields: ["언어모델", "에이전트"]
paper_library: true
post_group: papers
---

<!-- LEARNING-START -->
## 처음 읽는 분을 위한 안내

**학습 위치:** [자료를 찾아 답하는 AI]({{< relref "learn" >}}#rag) · 10/17

질문을 받은 모델이 바로 답하는 대신, 필요한 순간에 검색하고 그 결과를 읽은 뒤 다시 행동한다. 이 검색 행동을 잘했는지 보상으로 평가하며 학습한다. 모델이 쓴 말과 검색 도구가 돌려준 자료를 구분해 따라가자.

**먼저 알아둘 말**

- [에이전트·도구]({{< relref "ai-glossary" >}}#agent): 에이전트는 목표를 위해 행동을 선택하고 그 결과를 보고 다음 행동을 정하는 시스템이다. 도구는 검색이나 코드 실행처럼 호출할 수 있는 기능이다.
- [강화학습·보상]({{< relref "ai-glossary" >}}#rl): 행동의 결과에 대한 보상을 보고 행동 선택 방식을 학습하는 방법. 보상은 무엇을 잘했다고 평가할지 정한 신호다.
- [정책·롤아웃]({{< relref "ai-glossary" >}}#policy): 정책은 주어진 상황에서 행동을 선택하는 방식이다. 롤아웃은 그 정책으로 행동하고 결과를 받은 과정을 기록한 것이다.

**이번 글의 목표:** 검색 행동을 보상으로 학습하는 과정 따라가기.

**이 학습 경로의 앞 글:** [\[서베이\] RAG End-to-end 공동 학습 논문 총정리 — ORQA, REALM, RAG, RETRO, Atlas, REPLUG, RA-DIT, Self-RAG]({{< relref "posts/rag-end-to-end-training-survey" >}}).

보상과 정책이 낯설다면 [강화학습 입문]({{< relref "posts/reinforcement-learning-beginner-guide" >}})의 앞부분을 먼저 읽자.

**본문에서 먼저 볼 순서:** **1. 문제: 기존 RAG는 "언제, 무엇을 검색할지" 모른다** → **2. 핵심 아이디어: DeepSeek-R1 + 검색 엔진** → **7. 실험 결과**.

첫 독서에서는 문제와 방법의 흐름을 잡자. 수식·코드·세부 성능표는 두 번째에 읽어도 된다. 구현과 수학적 주장까지 확인하려면 그 부분을 다시 살펴봐야 한다.

<!-- PAPER-PREREQUISITES -->
### 선수 개념과 읽을 논문

**먼저 이해할 개념:** 벡터의 유사도, 관련/무관 예시의 비교, 검색과 생성의 구분.

아래 순서는 이 글을 이해하기 위한 공부 순서다. ‘개념 준비’는 읽기 안내이며, 직접적인 연구 계보는 연결 칸에 따로 표시했다. 이미 해당 개념을 설명할 수 있다면 아는 부분은 넘어가도 된다.

| 순서·논문 | 연결·익힐 개념 | 먼저 볼 부분 |
|---|---|---|
| 1. [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) · [블로그 해설]({{< relref "posts/rag-survey-2026" >}}) | **개념 준비**: 검색기·생성기·외부 지식 | 질문에서 문서를 검색하고 문서와 함께 답을 만드는 구성 |
| 2. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) · [블로그 해설]({{< relref "posts/reinforcement-learning-beginner-guide" >}}) | **개념 준비**: 정책·보상·정책 갱신 | 행동의 확률을 갱신하는 목적과 큰 변경을 제한하는 장치 |
| 3. [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629) | **개념 준비**: 생각·행동·관측의 반복 | 추론 문장, 도구 호출, 도구 결과의 순서 |

**현재 글과 연결하기:** 위 개념을 익힌 뒤, 이 글에서 ‘검색 행동을 보상으로 학습하는 과정 따라가기’에 해당하는 부분을 읽자. 기존 방법의 어느 단계가 바뀌었는지 그림이나 입력·출력으로 설명해 보자.

[선수 논문 전체 지도와 원문 읽는 법]({{< relref "paper-prerequisites" >}}) · [용어 사전]({{< relref "ai-glossary" >}})

<!-- PAPER-PREREQUISITES-END -->

<!-- LEARNING-START-END -->

---

## 논문 정보

- **제목**: Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning
- **저자**: Bowen Jin (UIUC), Hansi Zeng (UMass), Zhenrui Yue, Jinsung Yoon, Sercan O. Arik (Google Cloud AI Research), Dong Wang, Hamed Zamani, Jiawei Han
- **학회**: COLM 2025
- **코드**: [github.com/PeterGriffinJin/Search-R1](https://github.com/PeterGriffinJin/Search-R1) (4.4K+ stars)

---

## 1. 문제: 기존 RAG는 "언제, 무엇을 검색할지" 모른다

### 기존 접근법의 한계

| 접근법 | 문제 |
|--------|------|
| **Standard RAG** | 고정된 1회 검색 → 복잡한 질의에 부족 |
| **Self-RAG** | 반성 토큰을 **지도 학습**으로 주입 → 라벨 데이터 필요 |
| **CRAG** | **외부 평가기** 별도 학습 필요 |
| **IRCoT / ReAct** | 프롬프팅 기반 → LLM의 기존 능력에 의존, 학습 없음 |

> **Search-R1의 질문**: 지도 학습 라벨 없이, **결과만 보고** LLM이 스스로 검색 전략을 학습할 수 있지 않을까?

---

## 2. 핵심 아이디어: DeepSeek-R1 + 검색 엔진

**DeepSeek-R1**이 증명한 것: RL로 **결과 보상만** 주면 LLM이 스스로 추론, 자기검증, 자기수정을 학습한다.

**Search-R1이 확장한 것**: 같은 원리를 **검색 엔진 호출**까지 적용.

```
DeepSeek-R1:   질의 → [추론... 추론... 추론...] → 정답
Search-R1:     질의 → [추론... 검색! ... 추론... 검색! ... 추론...] → 정답
                              ↑ LLM이 스스로 학습               ↑ 정답 여부만 보상
```

---

## 3. 상호작용 형식: 특수 토큰 6개

| 토큰 쌍 | 역할 | 생성 주체 |
|---------|------|---------|
| `<think>` ... `</think>` | 내부 추론 | LLM |
| `<search>` ... `</search>` | 검색 쿼리 | LLM |
| `<information>` ... `</information>` | 검색 결과 | **시스템** (검색 엔진) |
| `<answer>` ... `</answer>` | 최종 답변 | LLM |

### 실제 상호작용 예시

```
<think> "Curious" 향수와 관련된 정보를 찾아야 한다 </think>
<search> Curious fragrance information </search>
<information> Doc 1: Curious는 Britney Spears의 향수 브랜드로... </information>
<think> Britney Spears의 향수이군. 그녀의 출생지를 찾아보자 </think>
<search> Britney Spears birthplace </search>
<information> Doc 1: Britney Spears는 미시시피주 McComb에서... </information>
<think> McComb, Mississippi가 답이다 </think>
<answer> McComb, Mississippi </answer>
```

**LLM이 스스로 결정하는 것**: 언제 `<search>`를 호출할지, 어떤 쿼리를 작성할지, 언제 `<answer>`로 종료할지.

---

## 4. RL 학습 프레임워크

### 4.1 목적 함수

표준 RL:

$$\max_{\pi_\theta} \mathbb{E}_{x \sim D, y \sim \pi_\theta(\cdot|x)} [r_\phi(x, y)] - \beta \cdot D_{KL}[\pi_\theta \| \pi_{ref}]$$

Search-R1 확장 — 검색 엔진 $R$과의 상호작용 포함:

$$\max_{\pi_\theta} \mathbb{E}_{x \sim D, y \sim \pi_\theta(\cdot|x; R)} [r_\phi(x, y)] - \beta \cdot D_{KL}[\pi_\theta(\cdot|x; R) \| \pi_{ref}(\cdot|x; R)]$$

궤적 $y$에는 LLM이 생성한 토큰과 검색 엔진이 반환한 토큰이 **모두 포함된다**.

### 4.2 보상 함수: 놀랍도록 단순

$$r_\phi(x, y) = \text{EM}(a_{pred}, a_{gold})$$

**이진 Exact Match** — 정답이면 1, 아니면 0. 그게 전부.

- 형식 보상 없음
- 과정 보상 없음
- 신경망 보상 모델 없음
- 검색 품질 보상 없음

**결과만 보고 모든 것을 학습한다.**

### 4.3 핵심 기술: 검색 토큰 손실 마스킹

궤적에는 LLM이 생성한 토큰과 검색 엔진이 반환한 토큰이 섞여 있다. 검색 결과 토큰에 대해 정책 그래디언트를 계산하면 안 된다 — LLM이 생성한 것이 아니므로.

$$J(\theta) = \mathbb{E}\left[\frac{1}{\sum I(y_t)} \sum_{t: I(y_t)=1} \min(\text{ratio} \cdot A_t, \text{clip}(\text{ratio}) \cdot A_t)\right]$$

$$I(y_t) = \begin{cases} 1 & \text{LLM이 생성한 토큰} \\ 0 & \text{검색 엔진이 반환한 토큰} \end{cases}$$

`<information>...</information>` 블록의 토큰은 그래디언트에서 **제외**.

### 마스킹 효과

| 구성 | 평균 정확도 (7B) |
|------|-------------|
| 마스킹 없이 | 0.343 |
| **마스킹 적용** | **0.431 (+25.7%)** |

### 4.4 PPO vs GRPO

| | PPO | GRPO |
|--|-----|------|
| 비평(critic) 모델 | 필요 | **불필요** |
| 수렴 속도 | 느림 | **빠름** |
| 안정성 | **안정** | 보상 붕괴 위험 |
| 최종 성능 (7B) | **0.431** | 0.350 |

PPO가 더 안정적이고 최종 성능이 높다.

한 롤아웃 안에서 모델이 검색 요청을 쓰고, 검색 엔진이 자료를 돌려주고, 모델이 이어서 답한다. 이 토큰들이 같은 대화 기록에 들어 있어도 생성 주체는 다르다. 아래 마스킹은 검색 엔진이 반환한 토큰을 모델의 행동처럼 학습하지 않도록 구분한다. 보상은 최종 결과에서 얻더라도 정책을 갱신할 대상은 모델이 실제로 선택한 행동이어야 한다.

---

## 5. 롤아웃 알고리즘

```
입력: 질의 x, 최대 검색 횟수 B
출력: 전체 궤적 y

1. 초기화: y = [], 검색 횟수 b = 0
2. WHILE b < B:
   a. LLM이 토큰 생성 (</search>, </answer>, <eos> 중 하나까지)
   b. IF <search> 감지:
        쿼리 추출 → 검색 엔진 호출 R(q)
        결과를 <information>...</information>으로 삽입
        b += 1
   c. IF <answer> 감지:
        최종 답변 추출 → 반환
   d. IF 잘못된 액션:
        "이전 액션이 유효하지 않습니다..." 메시지 삽입 → 재시도
3. 반환: 전체 궤적 y
```

---

## 6. 학습 설정

| 항목 | 값 |
|------|-----|
| 베이스 모델 | Qwen2.5-3B/7B/14B, Llama-3.1-8B |
| GPU | **8× H100** |
| 학습 스텝 | 500 |
| 총 배치 크기 | 512 |
| 최대 시퀀스 길이 | 4,096 토큰 |
| 최대 응답 길이 | 500 토큰/턴 |
| 최대 검색 횟수 | 4 (기본) |
| 검색 결과 수 (top-k) | 3 |
| 정책 학습률 | 1e-6 |
| KL 계수 $\beta$ | 0.001 |
| 클립 비율 $\epsilon$ | 0.2 |
| 검색기 | E5-base-v2 + FAISS-GPU |
| 학습 데이터 | NQ + HotpotQA (합산) |
| 프레임워크 | veRL (volcengine) + vLLM 0.6.3 |

---

## 7. 실험 결과

### 7.1 주요 결과 (Qwen2.5-7B-Base, PPO)

| 방법 | NQ | TriviaQA | PopQA | HotpotQA | 2Wiki | Musique | Bamboogle | **평균** |
|------|-----|---------|-------|---------|-------|---------|----------|--------|
| Direct | 0.134 | 0.408 | 0.140 | 0.183 | 0.250 | 0.031 | 0.120 | 0.181 |
| RAG | 0.349 | 0.585 | 0.392 | 0.299 | 0.235 | 0.058 | 0.208 | 0.304 |
| IRCoT | 0.224 | 0.478 | 0.301 | 0.133 | 0.149 | 0.072 | 0.224 | 0.239 |
| Self-RAG (SFT) | 0.318 | 0.354 | 0.121 | 0.217 | 0.259 | 0.066 | 0.112 | 0.207 |
| R1 (검색 없음) | 0.297 | 0.539 | 0.202 | 0.242 | 0.273 | 0.083 | 0.296 | 0.276 |
| Rejection Sampling | 0.360 | 0.592 | 0.380 | 0.331 | 0.296 | 0.123 | 0.355 | 0.348 |
| **Search-R1** | **0.480** | **0.638** | **0.457** | **0.433** | **0.382** | **0.196** | **0.432** | **0.431** |

**Search-R1 vs RAG: +41.8% 상대 개선** (0.304 → 0.431)

### 7.2 모델 규모별 스케일링

| 모델 | RAG 평균 | Search-R1 평균 | 개선 |
|------|---------|-------------|------|
| Qwen2.5-3B | 0.270 | 0.303 | +12.2% |
| Qwen2.5-7B | 0.304 | **0.431** | **+41.8%** |
| Qwen2.5-14B | 0.281 | **0.479** | **+70.5%** |

모델이 클수록 검색 행동 학습 효과가 커진다.

### 7.3 Top-k 검색 결과 수

| top-k | 평균 |
|-------|------|
| 1 | 0.375 |
| **3** | **0.431** |
| 5 | 0.400 |

top-k=3이 최적. 5개는 노이즈 증가.

---

## 8. 창발적 행동 (Emergent Behavior)

### 8.1 자기검증 (Self-Verification)

RL 학습 중 모델이 **자발적으로** 다음 행동을 보인다:

```
<think> 충분한 정보를 모은 것 같다. 하지만 확인해보자 </think>
<search> [이미 알고 있는 내용을 재검증하는 쿼리] </search>
<information> [확인 결과] </information>
<think> 맞다. 확신을 가지고 답하겠다 </think>
<answer> ... </answer>
```

이것은 DeepSeek-R1에서 관찰된 자기검증 행동의 **검색 증강 버전**이다.

### 8.2 점진적 검색 증가

학습 초기 (0-100 스텝): 응답 길이 감소 (불필요한 토큰 제거, 과제 구조 적응)

학습 후기 (100-500 스텝): 응답 길이 **증가** — 검색 호출 빈도가 올라가면서 검색 결과가 응답에 포함

→ 모델이 **학습이 진행될수록 더 많이 검색**하는 행동을 학습.

---

## 9. 다른 접근법과의 핵심 차이

| | 학습 방식 | 검색 라벨 | LLM 수정 | 검색 전략 |
|--|---------|---------|---------|---------|
| **RAG** | 없음 | 불필요 | 없음 | 고정 1회 |
| **Self-RAG** | **SFT** (반성 토큰) | **필요** | **필수** | 학습된 판단 |
| **CRAG** | SFT (T5 평가기) | **필요** | 없음 | 3단계 분류 |
| **IRCoT** | 없음 (프롬프팅) | 불필요 | 없음 | 프롬프트 의존 |
| **Search-R1** | **RL** (결과 보상만) | **불필요** | 없음 | **자율 학습** |

**Search-R1만의 독보적 장점**: 지도 학습 라벨이 **전혀 필요 없다**. 정답 여부만 보상으로 주면 모든 검색 행동이 RL에서 창발한다.

---

## 10. 성공/실패 사례 분석

### 성공: 멀티홉 분해

**질의**: "Chris Jericho와 Gary Barlow의 공통 직업은?"

```
<search> Chris Jericho career </search>     → 프로레슬러이자 뮤지션
<search> Gary Barlow career </search>       → 가수, 작곡가
<search> Chris Jericho musician </search>   → 밴드 Fozzy 보컬
<think> 둘 다 뮤지션! </think>
<answer> musician </answer>  ✅
```

4번의 검색으로 복잡한 비교 질의를 분해하여 정답 도출.

### 실패: 복잡한 질의 미분해

**질의**: 복잡한 멀티홉 질의를 **통째로** 검색 엔진에 전달 → 관련 없는 결과 → 오답

모델이 질의를 하위 질문으로 **분해하지 못하는 경우** 실패.

---

## 11. Ablation Study 요약

| 실험 | 핵심 발견 |
|------|---------|
| 토큰 마스킹 | **+25.7%** — 가장 중요한 기술적 기여 |
| PPO vs GRPO | PPO가 안정적이고 최종 성능 높음 |
| top-k | 3이 최적, 5는 노이즈 |
| GRPO 그룹 크기 | 1(=REINFORCE)이 가장 안정적 |
| Base vs Instruct | RL 후 최종 성능은 유사 — RL이 격차를 해소 |
| 모델 규모 | 클수록 검색 학습 효과 증가 (3B < 7B < 14B) |

---

## 12. 후속 연구 생태계

| 프로젝트 | 확장 방향 |
|---------|---------|
| **Search-R1++** | 프롬프트/보상/정책 최적화 → 0.403→0.442 |
| **DeepResearcher** | 실제 웹 환경에서의 심층 연구 에이전트 |
| **MMSearch-R1** | 멀티모달 검색 (이미지+텍스트) |
| **ZeroSearch** | 실제 검색 없이 검색 능력 학습 |
| **SimpleTIR** | 다중 턴 도구 사용으로 확장 |

---

## 13. 실무 시사점

### RAG 시스템 구축 시 Search-R1이 의미하는 것

```
기존:  검색기 설계 → 프롬프트 설계 → LLM 연결 (수동 파이프라인)

Search-R1 패러다임:
  1. 검색 엔진(API) 준비
  2. 학습 데이터: (질의, 정답) 쌍만 필요 (검색 라벨 불필요!)
  3. RL 학습 (8× H100, 500 스텝)
  4. 모델이 스스로 최적의 검색 전략을 학습
```

**가장 큰 장점**: 도메인별로 "언제 검색해야 하는지", "어떤 쿼리를 써야 하는지"를 **수동으로 설계할 필요가 없다**. 정답만 주면 모델이 알아서 학습한다.

---

## 14. 한계

1. **검색 엔진 품질 의존**: 검색 엔진이 좋지 않으면 학습 효과 제한
2. **계산 비용**: 8× H100 GPU 필요 (PPO + 롤아웃 + 검색 서버)
3. **검색 횟수 제한**: 최대 4회로 제한 — 극히 복잡한 질의에 부족할 수 있음
4. **복잡한 질의 분해 실패**: 멀티홉 질의를 하위 질문으로 나누지 못하는 경우 존재
5. **도메인 외 일반화**: NQ+HotpotQA로 학습 → 다른 도메인으로의 전이 미검증

---

## 15. RAG 학습 방법론 계보에서의 위치

```
프롬프팅 기반 (학습 없음)
  ├── RAG (고정 1회 검색)
  ├── IRCoT (교차 추론+검색, 프롬프트)
  └── ReAct (추론+행동, 프롬프트)

지도 학습 기반
  ├── Self-RAG (반성 토큰 SFT)
  ├── CRAG (T5 평가기 SFT)
  └── RAFT (문서 읽기 SFT)

★ 강화학습 기반 (라벨 불필요)
  └── Search-R1 (결과 보상만으로 검색 전략 학습) ← 여기
```

Search-R1은 RAG의 **"검색 전략을 사람이 설계"하는 패러다임**에서 **"모델이 스스로 학습"하는 패러다임**으로의 전환을 보여준다.

<!-- LEARNING-END -->
---

## 읽은 뒤 확인하고 다음으로

**확인 질문:** 검색 행동을 보상으로 학습하는 과정 따라가기를 목표로, 본문에서 다룬 입력·중간 과정·결과를 자기 말로 설명해 보자. 실험이나 사례가 있다면 어떤 조건에서 확인했는지도 덧붙여 보자.

**다음 글:** [\[논문 리뷰\] Cycle-Consistent Search — 정답 라벨 없이 검색 에이전트를 학습시키는 법]({{< relref "posts/cycle-consistent-search-review" >}}) — 검색 결과로 질문을 복원하는 간접 평가 이해하기.

[전체 학습 순서]({{< relref "learn" >}}) · [용어 사전]({{< relref "ai-glossary" >}})

<!-- LEARNING-END-END -->

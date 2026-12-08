---
title: "[논문 리뷰] NCM — 토큰 대신 거친 표현부터 생성하는 Next-Concept Modeling"
date: 2026-12-08T00:10:00+09:00
tags: ["논문리뷰", "NCM", "Next-Concept Modeling", "VQ-VAE", "비자기회귀", "LLM"]
categories: ["ML/AI"]
topics: ["모델 아키텍처", "추론·효율화", "학습법"]
fields: ["언어모델"]
paper_library: true
post_group: papers
summary: "Next-Concept Modeling의 계층적 잔차 양자화와 병렬 생성을 설명한다. 최대 31배 가속의 비교 조건, 번역·요약·Sudoku 결과, 현재 공개 코드와 논문 사이 차이도 짚는다."
math: true
toc: true
draft: false
---

NCM은 문장 전체를 여러 해상도의 이산 코드로 표현하고, 거친 수준부터 세부 수준까지 생성하는 언어 모델링 방법이다. **생성 순서와 표현 단위를 함께 바꿔 순차 실행 경로를 줄인다**는 점이 흥미롭다. ‘concept’은 학습한 코드가 담는 정보를 뜻하며 사람이 읽을 수 있는 개요나 사고 과정을 의미하지 않는다.

| 자료 | 확인 기준 |
| --- | --- |
| 논문 | [Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation](https://arxiv.org/abs/2610.14162), arXiv:2610.14162v1, 2026-10-09 공개 |
| 연구진 | Hermann Kumbong·Ishan S. Khare 외, Stanford·Together AI |
| 저자 해설 | [Hazy Research, 2026-10-12](https://hazyresearch.stanford.edu/blog/2026-10-12-ncm) |
| 공식 코드 | [HazyResearch/ncm](https://github.com/HazyResearch/ncm/tree/d1acbf2acbac25a790b6c178a9aad1a7e32580a4), 2026-12-08 확인 |
| 검증 범위 | 원문·설정·소스 정적 검토. 재학습과 GPU 속도 측정은 수행하지 않았다. |

학회 채택을 확인한 리뷰가 아니라 arXiv 프리프린트 리뷰다.

## 1. 어디에서 시간을 줄이는가

| 방식 | 순차적으로 진행하는 축 | 각 단계가 예측하는 것 |
| --- | --- | --- |
| 자기회귀(AR) | 출력 위치 | 다음 토큰 |
| 전체 시퀀스 디퓨전 | 반복 정제 단계 | 여러 위치의 토큰·표현 |
| NCM | 표현의 해상도 수준 | 해당 수준의 코드 전체 |

NCM은 수준 사이에는 순서가 있지만, 한 수준의 코드는 병렬 예측한다. 초기 수준은 코드 수도 적다. ‘모든 것을 한 번에 생성한다’고 이해하면 이후 수준이 이전 표현을 조건으로 받는 구조를 놓친다. [논문 §3](https://arxiv.org/html/2610.14162v1#S3)

예를 들어 다음은 **설명을 위한 가상 길이**다. 실제 설정은 과제마다 다르다.

```text
거친 코드       [■]
중간 코드       [■ ■ ■ ■]
세부 코드       [■ ■ ■ ■ ■ ■ ■ ■]
                    ↓ 누적 표현을 디코딩
최종 텍스트
```

중간 코드를 디코딩하면 대략적인 문장이 보일 수 있지만, 이것이 먼저 자연어 초안을 쓰고 문장 단위로 첨삭하는 알고리즘이라는 뜻은 아니다.

## 2. 토크나이저와 생성기를 따로 학습한다

먼저 다중 해상도 잔차 VQ-VAE가 텍스트를 코드 계층으로 바꾸고 복원하도록 학습한다. 뒤 수준은 앞 수준이 표현하지 못한 잔차를 보완한다. 이후 토크나이저를 고정하고, 생성기가 이전 수준의 누적 복원을 받아 다음 수준을 예측하도록 학습한다.

**Nested dropout**은 뒤 수준을 일부 버려 앞 수준만으로도 정보를 담게 만든다. **Conditioning corruption**은 생성기 학습에서 조건 코드를 일부 바꿔, 추론 중 자신의 오답을 조건으로 받는 상황에 대비한다. 정답 라벨은 유지한다. [저자 설명](https://hazyresearch.stanford.edu/blog/2026-10-12-ncm)

리뷰 관점에서 두 장치는 역할이 다르다. 하나는 표현의 정보 배분, 다른 하나는 학습과 추론의 조건 차이를 다룬다. 실제 구현을 읽을 때도 이 둘을 같은 dropout 옵션으로 취급하지 않는 것이 좋다.

## 3. ‘최대 31배’의 조건

저자들은 H100 SXM 80GB 한 장에서 정해진 배치·출력 조건으로 측정했다. 대표 가속 수치는 **강한 디퓨전 기준 모델과의 비교**다. LM1B 21배, OpenWebText 10배, XSum 31배를 보고한다. 훈련 토큰 노출량도 토크나이저·생성기를 합쳐 비교한다. [저자 해설의 효율 측정](https://hazyresearch.stanford.edu/blog/2026-10-12-ncm)

이 결과로 상용 챗봇의 응답 시간이 같은 배율로 줄어든다고 말할 수는 없다. 실제 비교에서는 아래 조건을 맞춰야 한다.

- 출력 품질과 다양성
- 토크나이저·디코더를 포함하는 측정 구간
- 배치 크기와 출력 길이
- 첫 유용한 출력이 보이는 시점과 최종 완료 시간
- 모델 로딩·컴파일·워밍업 포함 여부

특히 NFE는 생성기 호출 횟수다. 한 호출이 처리하는 위치 수와 별도 디코딩 비용까지 같은 것은 아니므로, NFE 감소율을 그대로 속도 향상률로 바꾸면 안 된다.

## 4. 논문 결과에서 확인할 강점과 약점

아래는 v1의 조건부 생성·Sudoku 표를 발췌했다. 서로 다른 과제의 점수는 비교하지 않는다.

| 과제·지표 | 기준 모델 | NCM | 해석 |
| --- | --- | --- | --- |
| WMT14 BLEU | AR 25.2, E2D2 24.8 | 22.6 / 11 NFE | 기본 설정의 번역 품질은 뒤처진다 |
| XSum ROUGE-L | AURORA-LM 26.6 / 128 NFE | 28.0 / 8 NFE | 적은 호출로 좋은 요약 점수 |
| Hard Sudoku 완전 해결률 | FMLM+ 81.3% / 16 NFE | 86.1% / 12 NFE | 해당 퍼즐 설정에서 강점 |

NCM의 WMT14 MBR 결과는 25.2 BLEU지만 132 NFE다. 기본 설정의 속도와 후보 선택 후의 품질을 한 결과처럼 합치면 안 된다. [논문 Tables 2–3](https://arxiv.org/html/2610.14162v1#S4)

Sudoku 성과는 전체 제약을 함께 다루는 생성 방식의 가능성을 보여준다. 이를 일반적인 수학·코딩·대화 추론의 우위로 확대하려면 별도 실험이 필요하다.

## 5. 현재 공개 구현에서 보이는 것

### 수준별 생성 루프와 prefix 캐시

[models/next_concept.py](https://github.com/HazyResearch/ncm/blob/d1acbf2acbac25a790b6c178a9aad1a7e32580a4/models/next_concept.py)의 생성 루프는 수준별 코드를 만들고 누적 잠재 표현을 갱신한다. 조건부 입력의 prefix K/V를 캐시하는 경로도 있다.

이 캐시는 일반적인 AR 모델의 ‘이미 출력한 모든 토큰에 대한 캐시’와 구분해서 읽어야 한다. 저장하는 대상과 다음 수준이 사용하는 입력이 다르기 때문이다.

### 토큰 복원에 앞서 잔차 코드를 합친다

[models/quant.py](https://github.com/HazyResearch/ncm/blob/d1acbf2acbac25a790b6c178a9aad1a7e32580a4/models/quant.py)의 `MultiscaleResidualVectorQuantizer`는 수준별 코드북을 갖고, 잔차를 낮은 해상도로 바꿔 양자화한 뒤 전체 길이의 기여로 복원한다. 코드북 EMA 갱신과 미세 수준 dropout 관련 설정도 확인할 수 있다.

**해석:** 생성기만 교체하는 문제로 접근하면 토크나이저의 복원 오류와 코드북 사용률을 놓친다. 정확한 이름·숫자·코드를 출력해야 하는 작업에서는 이 단계의 오류를 별도로 측정해야 한다.

### soft decisions는 별도 실행 조건이다

생성 코드에는 `soft_decisions` 옵션이 있다. 이 경로는 단일 선택 코드의 임베딩 대신, 코드 확률과 코드북으로 계산한 기대 임베딩을 다음 수준의 조건으로 활용한다. [생성 구현](https://github.com/HazyResearch/ncm/blob/d1acbf2acbac25a790b6c178a9aad1a7e32580a4/models/next_concept.py)

리뷰 시점의 [XSum 평가 설정](https://github.com/HazyResearch/ncm/blob/d1acbf2acbac25a790b6c178a9aad1a7e32580a4/config/eval/xsum.yaml)은 이를 켜고, 코드 길이도 `4, 6, 10, 14, 20, 26, 32, 40, 48`의 9수준으로 둔다. 논문 표의 8 NFE와 현재 설정을 동일한 것으로 취급하지 않았다.

## 6. 논문과 저장소의 점수가 다를 때

공식 README는 현재 공개 체크포인트의 별도 평가 결과로 XSum ROUGE-L 29.57, WMT14 cased BLEU 25.27 등을 제시한다. 논문 v1 기본 결과와 값이 다르고, README에는 soft decisions 등의 실행 조건이 명시돼 있다. [공식 README](https://github.com/HazyResearch/ncm/blob/d1acbf2acbac25a790b6c178a9aad1a7e32580a4/README.md)

이 차이는 재현 실패나 개선 성공이라고 바로 판정할 수 없다. 체크포인트·코드·디코딩 설정·평가 도구 버전을 맞춰야 한다. 이 리뷰에서는 **논문 보고값과 현재 저장소 보고값을 구분**했고, 어느 쪽도 직접 재측정했다고 주장하지 않는다.

원본 코드의 실행 흐름은 다음 자료부터 따라가면 된다.

| 보고 싶은 것 | 시작점 |
| --- | --- |
| 생성 샘플과 수준별 변화 | `generate.py`, `configs/generation/` |
| 공개 모델의 평가 조건 | `evaluate.py`, `config/eval/` |
| 시간 측정 범위 | `benchmark.py`, README의 Benchmarking |
| 계층 생성 | `models/next_concept.py` |
| 잔차 양자화 | `models/quant.py` |

## 7. 다음으로 검증할 문제

**제 판단으로**, 연구의 다음 가치는 더 넓은 작업과 실제 서비스 조건에서 같은 이득이 유지되는지에 달려 있다.

- **정확 복원:** 토큰 단위 평균뿐 아니라 이름·수치·코드의 전체 일치율을 확인한다.
- **긴 출력:** 요약처럼 짧고 길이가 제한된 출력에서 얻은 이득이 긴 대화에도 이어지는지 본다.
- **고정 계산량:** 쉬운 입력에서도 모든 수준을 거쳐야 하는 비용을 측정한다.
- **전체 자원:** 생성기 파라미터 수 외에 토크나이저·디코더와 메모리까지 포함한다.
- **지연과 처리량:** 작은 배치의 완료 시간과 큰 배치의 처리량을 따로 비교한다.

‘concept’이라는 이름보다 **압축된 표현으로 병렬 생성을 조직하는 방법**에 초점을 두고 읽는 편이 유용하다.

## 8. 기존 리뷰와 연결해서 읽기

[VQ-VAE 서베이]({{< relref "posts/vqvae-survey" >}})에서 이산 잠재 표현을 먼저 익히고, [H-Net]({{< relref "posts/hnet-review" >}})과 [연속 의미 공간의 언어 모델]({{< relref "posts/continuous-vector-language-models" >}})로 표현 단위의 차이를 비교하면 좋다. 반복 정제와의 차이는 [디퓨전 언어모델 서베이]({{< relref "posts/diffusion-language-models-survey" >}})와 함께 볼 수 있다.

[논문리뷰 모음]({{< relref "papers" >}})에서는 **LLM → 모델 아키텍처·추론·효율화**에서 찾을 수 있다.

**평가:** 짧은 순차 경로와 표현 학습을 함께 설계한 흥미로운 접근이다. 디퓨전 대비 효율 결과는 주목할 만하며, 범용 LLM으로의 확장성과 실제 서비스 이득은 추가 검증이 필요하다.

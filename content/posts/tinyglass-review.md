---
title: "[논문 리뷰] TinyGLASS — 센서 안에서 20 FPS로 실행하는 경량 비전 이상치 탐지"
date: 2026-12-07T00:10:00+09:00
tags: ["논문리뷰", "TinyGLASS", "이상치탐지", "비전", "TinyML", "INT8"]
categories: ["ML/AI"]
topics: ["경량화·배포", "모델 아키텍처", "학습법"]
fields: ["비전"]
paper_library: true
summary: "GLASS를 IMX500에 맞춘 TinyGLASS를 읽는다. 구조 변경, INT8 정확도 손실, 20 FPS의 범위와 공개 코드의 평가 분리 문제를 함께 확인한다."
math: true
toc: true
draft: false
post_group: papers
---

**읽고 난 판단:** TinyGLASS의 가치는 정확도 최고 기록보다, 시각 이상치 탐지를 작은 센서에서 실제로 실행한 데 있다. 배포 제약이 연구 설계를 어떻게 바꾸는지 공부하기에 좋은 사례다. 공장 도입을 결정하려면 결함별 미검출과 평가 데이터 분리를 추가로 검증해야 한다.

| 자료 | 확인 기준 |
| --- | --- |
| 논문 | [arXiv:2603.16451v3](https://arxiv.org/html/2603.16451v3), 2026-07-18 개정판 · AICAS 2026 채택 표기 |
| 저자 | Pietro Bonazzi, Rafael Sutter, Luigi Capogrosso, Mischa Buob, Michele Magno |
| 공식 구현 | [ETH-PBL/TinyGLASS](https://github.com/ETH-PBL/TinyGLASS/tree/14bf04ac4d29bb96fdbde928f33318f4c6ea3572), 2026-12-07 확인 |
| 이 리뷰의 검증 | 원문·공개 소스 정적 검토. 재학습·IMX500 실측은 수행하지 않음 |

## 먼저 구분할 개념

- **이미지 탐지:** 이 제품에 결함이 있는가?
- **위치 탐지:** 어느 영역이 이상한가?
- **AUROC:** 임계값을 움직였을 때 정상과 이상 점수를 얼마나 잘 구분하는가? 특정 임계값에서의 불량 검출률과 다르다.
- **INT8 양자화:** 가중치와 중간 표현을 더 적은 비트로 표현한다. 메모리를 줄일 수 있지만 작은 점수 차이가 사라질 수 있다.
- **센서 내 추론:** 촬영 장치의 가속기에서 신경망을 실행한다. 결과 표시·판정까지 호스트 작업이 전혀 없다는 뜻은 아니다.

## 논문이 바꾼 것

정상 이미지로 학습하는 GLASS를 경량화한다. WideResNet-50 대신 ResNet-18의 중간 특징을 쓰고, 특징 추출 hook을 직접 forward로 바꾼다. 4차원 텐서·Conv2D 중심의 정적 그래프로 정리한 뒤 INT8로 변환한다. 학습은 BCE와 Focal Loss를 결합한다. 센서는 패치 점수를 출력하고 이미지 점수 집계는 호스트에서 처리한다. [논문 §III](https://arxiv.org/html/2603.16451v3#S3)

```text
이미지
  → layer2·layer3 특징
  → 크기 정렬·결합 → 특징 변환 → 판별기
  → 패치 이상 점수 맵 → 호스트의 이미지 점수·화면 표시
```

핵심은 학습 과정의 유연한 Python 코드와 배포할 계산 그래프를 나누어 생각하는 것이다. 모델 크기만 줄여도 변환기가 지원하지 않는 연산이 남으면 센서에서 실행할 수 없다.

## 정확도와 실행 비용을 같이 읽기

아래는 논문의 MVTec-AD 평균이다. 단위는 AUROC %, 감소폭은 **퍼센트포인트(%p)**다.

| 모델 | Image AUROC | Pixel AUROC |
| --- | ---: | ---: |
| GLASS FP32 | 99.1 | 98.3 |
| TinyGLASS FP32 | 94.6 | 92.9 |
| TinyGLASS INT8 | 94.2 | 90.9 |

논문은 유효 추론 파라미터 약 2.9M, 8.6배 압축, 메모리 5.41MB, IMX500에서 약 20 FPS·추론당 4.0mJ를 보고한다. GLASS 대비 INT8의 손실은 이미지 4.9%p, 픽셀 7.4%p다. [Table II·§IV](https://arxiv.org/html/2603.16451v3#S4)

**해석:** 경량화에서 이미지 탐지 손실 대부분이 발생하고, 추가 INT8 변환은 위치 점수에 더 크게 영향을 준다. 평균 이미지 점수만 보면 미세 결함 위치 추정의 비용을 놓칠 수 있다. 20 FPS를 모든 CPU·카메라에 적용할 수도 없다. 전력 비교에는 카메라·호스트를 포함한 측정 경계를 맞춰야 한다.

## 공개 코드에서 확인한 배포상의 선택

### 1. 패치 추출도 지원 연산으로 바꾼다

[model.py의 PatchMaker](https://github.com/ETH-PBL/TinyGLASS/blob/14bf04ac4d29bb96fdbde928f33318f4c6ea3572/model.py)는 패치 추출을 고정 one-hot 가중치의 grouped convolution으로 구성한다. 주석에는 Unfold가 변환 과정에서 만든 Gather 패턴을 IMX500 변환기가 처리하지 못한다는 이유가 적혀 있다.

**리뷰 관점:** 수학적으로 비슷한 계산이라도 배포 도구가 읽는 연산자는 다르다. 모델을 고를 때 FLOPs뿐 아니라 변환 성공 여부와 실행 그래프를 봐야 하는 이유다.

### 2. 논문의 요약과 현재 코드 경로를 구분한다

같은 파일의 Projection·Discriminator는 1×1 Conv2D를 쓰지만 출력부에는 flatten도 있다. 따라서 “모든 reshape·flatten을 제거했다”라고 일반화하면 부정확하다. 필요한 것은 특정 변환 경로에서 지원되는 정적 형태다. 공개 코드가 논문 발표 후 바뀔 수 있어 이 리뷰는 위 커밋을 기준으로 읽었다. [model.py](https://github.com/ETH-PBL/TinyGLASS/blob/14bf04ac4d29bb96fdbde928f33318f4c6ea3572/model.py)

### 3. 히트맵의 큰 값이 실제 판정으로 이어진다

[센서 데모](https://github.com/ETH-PBL/TinyGLASS/blob/14bf04ac4d29bb96fdbde928f33318f4c6ea3572/demo_anomaly_imx500.py)는 출력 맵의 최댓값을 임계값과 비교한다. 맵 표시·확대와 사용자 임계값 조정은 호스트 코드에서 수행한다.

**리뷰 관점:** 최대 점수 하나로 판정하면 국소적인 잡음에도 반응할 수 있다. 실제 검사에서는 조명 변화·오염·초점 이탈을 넣고 정상 제품의 오탐 빈도를 확인해야 한다. 이 부분은 논문의 측정 결과가 아니라 적용 전 확인할 항목이다.

## 그대로 재현하기 전에 확인할 평가 문제

공개 저장소에는 논문과 다른 시점의 체크포인트 결과도 있다. [README](https://github.com/ETH-PBL/TinyGLASS/blob/14bf04ac4d29bb96fdbde928f33318f4c6ea3572/README.md)의 재현 표는 MVTec 평균 94.13/91.48을 제시한다. 이를 논문의 INT8 94.2/90.9와 같은 실험으로 합치면 안 된다. 체크포인트·전처리·수치 형식·분할을 맞춰 비교해야 한다.

더 중요한 것은 **보정과 최종 평가의 분리**다.

[mct_pt_full.py](https://github.com/ETH-PBL/TinyGLASS/blob/14bf04ac4d29bb96fdbde928f33318f4c6ea3572/mct_pt_full.py)의 `get_dataloaders`는 TEST split을 만들고 같은 데이터셋을 validation과 testing에 연결한다. 이 validation loader가 양자화용 대표 데이터 생성에도 사용된다.

```python
# 해당 함수에서 확인한 두 대입
test_ds = full_test
val_ds = full_test
```

[README의 영상 생성 설명](https://github.com/ETH-PBL/TinyGLASS/blob/14bf04ac4d29bb96fdbde928f33318f4c6ea3572/README.md)도 클래스별 테스트셋에서 best-F1 임계값을 고른다고 명시한다.

**해석의 범위:** 현재 공개 스크립트를 그대로 실행하면 보정·임계값 선택과 독립 최종 평가가 분리되지 않는 경로가 있다. 이것만으로 논문의 모든 실험이 같은 방식이었다고 단정할 수는 없다. 다만 독립 재현에서는 보정용·검증용·최종 테스트용 데이터를 나눠 다시 측정해야 한다. best-F1 임계값 선택은 판정 성능에 영향을 주지만, 그 사실만으로 임계값과 무관한 AUROC까지 같은 방식으로 왜곡됐다고 주장해서도 안 된다.

## 이 모델을 우선 검토할 상황

| 상황 | 판단 |
| --- | --- |
| 비전 센서 안에서 추론해야 함 | 배포 구현을 살펴볼 가치가 큼 |
| 정상 이미지는 모으기 쉽고 결함 라벨은 부족함 | 정상 기반 탐지의 후보 |
| 극소 결함 위치를 정확하게 찾아야 함 | 픽셀 지표·결함 크기별 미검출을 우선 검증 |
| 시계열·재무 표의 이상치 탐지 | 이 논문의 실험 범위 밖 |
| 경량 학습까지 필요함 | 추론 경량성과 별도 확인 필요 |

재현을 시작한다면 원문 평균을 바로 목표로 삼기보다, 독립 테스트셋에서 FP32와 INT8을 비교하겠다. 같은 오탐 예산에서의 결함 검출률, 결함 종류·크기별 누락, 카메라가 바뀔 때의 점수 이동을 함께 남기면 실제 선택에 더 도움이 된다.

## 함께 읽기

[분야별 논문 모음]({{< relref "papers" >}})에서 **비전 × 경량화·배포**로 모아볼 수 있다. 표현 학습의 큰 흐름은 [JEPA 서베이]({{< relref "posts/jepa-complete-survey" >}}), 압축 방법 전반은 [모델 경량화 서베이]({{< relref "posts/model-compression-survey-2026" >}})와 연결해서 읽으면 좋다.

**최종 평가:** 센서 배포 연구로서 흥미롭다. 공개 구현은 배포 연산을 배우는 데 유용하지만, 실무 정확도 판단에는 평가 분리를 보강한 재현이 필요하다.


# AI를 위한 수학 — 실습 코드

학습 사이트 「AI를 위한 수학 — 벡터에서 역전파까지」의 실습 노트북과 파이썬 파일입니다.
벡터 · 미분 · 확률 · 신경망의 식을 작은 숫자로 풀고, 같은 계산을 넘파이로 다시 확인합니다.

- 이론과 그림: https://ai-math.jobability.co.kr
- 구성: 4부 28교시, 교시마다 노트북 하나와 같은 내용의 파이썬 파일
- 필요한 것: 넘파이와 맷플롯립. 따로 받을 자료 파일은 없습니다.

## 코랩으로 열기 — 설치 없음

아래 목록의 [코랩에서 열기]를 누르면 브라우저에서 노트북이 열립니다.
맨 위 칸부터 Shift + Enter 로 차례차례 실행하세요.
넘파이와 맷플롯립은 코랩에 이미 들어 있습니다.

주소는 이런 꼴입니다. `d1s1` 은 1부 1교시라는 뜻이고, 숫자만 바꾸면 다른 교시가 열립니다.

```
https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d1s1.ipynb
```

## 교시 목록

파일이 둘인 교시는 두 번째가 확장 실습입니다. 노트북 하나에는 두 코드가 함께 들어 있습니다.

### 1부 — 벡터와 행렬 — 숫자를 묶어 한꺼번에 계산하기

| 교시 | 제목 | 노트북 | 파일 |
|---|---|---|---|
| 1-1 | [식을 읽는 법 — 기호 · 지수 · 로그 · 시그마](https://ai-math.jobability.co.kr/#/day/1/1) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d1s1.ipynb) | `d1s1_notation.py`<br>`d1s1_log_product.py` |
| 1-2 | [벡터 — 숫자를 나란히 놓은 화살표](https://ai-math.jobability.co.kr/#/day/1/2) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d1s2.ipynb) | `d1s2_vectors.py` |
| 1-3 | [내적과 코사인 유사도 — 얼마나 닮았나](https://ai-math.jobability.co.kr/#/day/1/3) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d1s3.ipynb) | `d1s3_dot_cosine.py`<br>`d1s3_taste_search.py` |
| 1-4 | [행렬과 행렬곱 — 한꺼번에 계산하기](https://ai-math.jobability.co.kr/#/day/1/4) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d1s4.ipynb) | `d1s4_matmul.py` |
| 1-5 | [연립방정식 · 역행렬 · 랭크](https://ai-math.jobability.co.kr/#/day/1/5) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d1s5.ipynb) | `d1s5_solve_inverse.py` |
| 1-6 | [거리 · 투영 · 최소제곱](https://ai-math.jobability.co.kr/#/day/1/6) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d1s6.ipynb) | `d1s6_least_squares.py`<br>`d1s6_four_points.py` |
| 1-7 | [고유값 · SVD · PCA — 자료의 주된 방향](https://ai-math.jobability.co.kr/#/day/1/7) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d1s7.ipynb) | `d1s7_eigen_pca.py`<br>`d1s7_centering.py` |

### 2부 — 미분과 최적화 — 기울기를 따라 내려가기

| 교시 | 제목 | 노트북 | 파일 |
|---|---|---|---|
| 2-1 | [변화율과 미분 — 순간의 기울기](https://ai-math.jobability.co.kr/#/day/2/1) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d2s1.ipynb) | `d2s1_slope.py` |
| 2-2 | [미분 규칙과 연쇄법칙](https://ai-math.jobability.co.kr/#/day/2/2) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d2s2.ipynb) | `d2s2_chain_rule.py` |
| 2-3 | [편미분과 기울기 벡터](https://ai-math.jobability.co.kr/#/day/2/3) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d2s3.ipynb) | `d2s3_gradient.py` |
| 2-4 | [경사하강법 — 골짜기를 내려가기](https://ai-math.jobability.co.kr/#/day/2/4) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d2s4.ipynb) | `d2s4_gradient_descent.py` |
| 2-5 | [학습률 · 모멘텀 · Adam](https://ai-math.jobability.co.kr/#/day/2/5) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d2s5.ipynb) | `d2s5_optimizers.py`<br>`d2s5_minibatch.py` |
| 2-6 | [야코비안 · 헤시안 · 볼록성](https://ai-math.jobability.co.kr/#/day/2/6) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d2s6.ipynb) | `d2s6_jacobian_hessian.py`<br>`d2s6_saddle_valleys.py` |
| 2-7 | [2부 종합 — 선형회귀를 경사하강으로](https://ai-math.jobability.co.kr/#/day/2/7) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d2s7.ipynb) | `d2s7_linear_regression_gd.py` |

### 3부 — 확률과 통계 — 불확실한 것을 숫자로 다루기

| 교시 | 제목 | 노트북 | 파일 |
|---|---|---|---|
| 3-1 | [확률 · 조건부확률 · 베이즈 정리](https://ai-math.jobability.co.kr/#/day/3/1) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d3s1.ipynb) | `d3s1_bayes.py` |
| 3-2 | [기댓값 · 분산 · 공분산](https://ai-math.jobability.co.kr/#/day/3/2) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d3s2.ipynb) | `d3s2_expectation_variance.py` |
| 3-3 | [분포 — 베르누이에서 정규분포까지](https://ai-math.jobability.co.kr/#/day/3/3) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d3s3.ipynb) | `d3s3_distributions.py` |
| 3-4 | [표본 · 큰 수의 법칙 · 중심극한정리](https://ai-math.jobability.co.kr/#/day/3/4) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d3s4.ipynb) | `d3s4_sampling_clt.py`<br>`d3s4_coin_gap.py` |
| 3-5 | [최대가능도 추정 — 자료가 가장 그럴듯한 값](https://ai-math.jobability.co.kr/#/day/3/5) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d3s5.ipynb) | `d3s5_mle.py` |
| 3-6 | [엔트로피 · 교차 엔트로피 · KL 발산](https://ai-math.jobability.co.kr/#/day/3/6) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d3s6.ipynb) | `d3s6_entropy.py` |
| 3-7 | [3부 종합 — 가설검정과 A/B 비교](https://ai-math.jobability.co.kr/#/day/3/7) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d3s7.ipynb) | `d3s7_hypothesis_test.py`<br>`d3s7_effect_size.py` |

### 4부 — 신경망 속의 수학 — 식을 이어 학습하는 기계로

| 교시 | 제목 | 노트북 | 파일 |
|---|---|---|---|
| 4-1 | [퍼셉트론과 활성화 함수](https://ai-math.jobability.co.kr/#/day/4/1) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d4s1.ipynb) | `d4s1_perceptron.py` |
| 4-2 | [소프트맥스와 교차 엔트로피 손실](https://ai-math.jobability.co.kr/#/day/4/2) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d4s2.ipynb) | `d4s2_softmax_ce.py` |
| 4-3 | [역전파 — 연쇄법칙을 거꾸로](https://ai-math.jobability.co.kr/#/day/4/3) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d4s3.ipynb) | `d4s3_backprop.py`<br>`d4s3_tiny_graph.py` |
| 4-4 | [2층 신경망을 넘파이로](https://ai-math.jobability.co.kr/#/day/4/4) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d4s4.ipynb) | `d4s4_two_layer_net.py`<br>`d4s4_broken_gradient.py` |
| 4-5 | [초기화 · 정규화 · 규제](https://ai-math.jobability.co.kr/#/day/4/5) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d4s5.ipynb) | `d4s5_init_norm_reg.py` |
| 4-6 | [합성곱과 어텐션의 행렬 계산](https://ai-math.jobability.co.kr/#/day/4/6) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d4s6.ipynb) | `d4s6_conv_attention.py`<br>`d4s6_order_heads.py` |
| 4-7 | [4부 종합 — 작은 분류기를 처음부터](https://ai-math.jobability.co.kr/#/day/4/7) | [코랩에서 열기](https://colab.research.google.com/github/dreamitbiz/ai-math-lab/blob/main/d4s7.ipynb) | `d4s7_classifier_from_scratch.py`<br>`d4s7_regularize.py` |

## 내 컴퓨터에서 실행하기

macOS · Linux

```bash
git clone https://github.com/dreamitbiz/ai-math-lab.git
cd ai-math-lab
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy matplotlib
python d1s1_notation.py
```

Windows (PowerShell)

```powershell
git clone https://github.com/dreamitbiz/ai-math-lab.git
cd ai-math-lab
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install numpy matplotlib
python d1s1_notation.py
```

git 이 없으면 이 화면의 Code > Download ZIP 으로 받아 압축을 풉니다.
그림을 그리는 파일은 그림 창을 닫아야 다음 줄로 넘어갑니다.

## 알아 둘 것

- 코드는 2026-12-26 에 파이썬 3.11 · 넘파이 2.4 · 맷플롯립 3.11 에서 실행해 확인했습니다.
- 난수는 씨앗을 정해 두었습니다. 넘파이의 판이 다르면 끝자리가 본문과 조금 다를 수 있습니다.
- 고유벡터의 부호는 컴퓨터마다 반대로 나올 수 있습니다. 틀린 것이 아닙니다.
- 그림 안의 글자는 영어입니다. 맷플롯립의 기본 글꼴에 한글이 없기 때문입니다.
- 예제의 회사 「늘봄상사」와 카페 「볕뉘」의 자료는 모두 학습용으로 지어낸 것입니다.

## 이어서 볼 것

- 파이토치 입문 — https://pytorch.jobability.co.kr
- 컴퓨터 비전 — https://vision.jobability.co.kr

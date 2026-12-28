# 1부 1교시 — 식의 기호를 하나씩 파이썬으로 옮겨 읽기
# 「늘봄상사」의 카페 자료는 모두 학습용으로 지어낸 것입니다.
import numpy as np

np.set_printoptions(precision=4, suppress=True)

# (나) 12일의 아이스 음료 판매(잔)
SALES = [35, 41, 42, 50, 51, 60, 59, 68, 71, 72, 80, 81]

# ① 첨자 — 식은 1번부터, 파이썬은 0번부터 셉니다.
print('[1] 첨자')
x = np.array([1.0, 2.0, 3.0, 4.0])
print('x₁ =', x[0], ' x₄ =', x[3], ' 개수 n =', len(x))

# ② 시그마 — for 문으로 먼저 쓰고, 넘파이 한 줄로 다시 씁니다.
print('[2] 시그마')
total = 0.0
for xi in x:              # Σᵢ xᵢ : 하나씩 꺼내어 더합니다
    total = total + xi
print('for 문의 합   :', total)
print('np.sum 의 합  :', np.sum(x))

# 제곱한 뒤 더하기와 더한 뒤 제곱하기는 다른 계산입니다.
print('Σ xᵢ²  =', np.sum(x ** 2))      # 먼저 제곱, 나중에 합
print('(Σ xᵢ)² =', np.sum(x) ** 2)     # 먼저 합, 나중에 제곱
print('Π xᵢ   =', np.prod(x))          # 모두 곱하기

# 평균도 시그마 하나로 씁니다: x̄ = (1/n) Σᵢ xᵢ
sales = np.array(SALES, dtype=float)
n = len(sales)
print('12일 판매의 합 =', np.sum(sales), ' 평균 =', round(np.sum(sales) / n, 4))

# ③ 지수와 로그 — 서로 되돌리는 짝입니다.
print('[3] 지수와 로그')
print('2³ · 2² =', 2.0 ** 3 * 2.0 ** 2, ' 2⁵ =', 2.0 ** 5)
print('2⁰ =', 2.0 ** 0, ' 2⁻¹ =', 2.0 ** -1)
print('log₂ 8 = {:.4f}'.format(np.log2(8)))
print('ln 8   = {:.4f}'.format(np.log(8)))
print('ln 8 / ln 2 = {:.4f}'.format(np.log(8) / np.log(2)))     # 밑 바꾸기
print('exp(ln 8)   = {:.4f}'.format(np.exp(np.log(8))))         # 갔다가 되돌아오기

# ④ 로그는 곱셈을 덧셈으로 바꿉니다: ln(ab) = ln a + ln b
print('[4] 로그의 규칙')
print('ln 6        = {:.4f}'.format(np.log(6)))
print('ln 2 + ln 3 = {:.4f}'.format(np.log(2) + np.log(3)))
print('ln(2 + 3)   = {:.4f}  ← 다른 값입니다'.format(np.log(2 + 3)))

# ⑤ 함수 — 넣는 값마다 나오는 값이 하나씩 정해집니다.
print('[5] 함수의 표')
print('  x     2x+1     x²      eˣ')
for v in [-1.0, 0.0, 1.0, 2.0]:
    print('{:5.1f} {:7.4f} {:7.4f} {:7.4f}'.format(v, 2 * v + 1, v ** 2, np.exp(v)))

# ⑥ 배열의 모양과 축 — 2행 3열짜리 표
print('[6] 모양과 축')
A = np.arange(6).reshape(2, 3)
print(A)
print('모양', A.shape, ' 축의 수', A.ndim)
print('axis=0 의 합(열마다)', A.sum(axis=0), ' 모양', A.sum(axis=0).shape)
print('axis=1 의 합(행마다)', A.sum(axis=1), ' 모양', A.sum(axis=1).shape)

# ⑦ 그림 — 지수는 가파르게 오르고 로그는 천천히 오릅니다.
import matplotlib.pyplot as plt

t = np.linspace(-2, 2, 101)
s = np.linspace(0.1, 6, 101)      # 로그는 0 보다 큰 수에만 있습니다
fig, ax = plt.subplots(figsize=(5, 4), layout='constrained')
ax.plot(t, np.exp(t), label='exp(x)')
ax.plot(s, np.log(s), label='ln(x)')
ax.axhline(0, color='gray', lw=0.8)
ax.axvline(0, color='gray', lw=0.8)
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.legend()
plt.show()

print('확인: Σ xᵢ² 과 (Σ xᵢ)² 이 서로 다른지, ln 6 과 ln 2 + ln 3 이 같은지 보세요.')

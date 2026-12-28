# 3부 3교시 — 베르누이 · 이항 · 균등 · 정규분포를 식으로 쓰고 난수로 확인합니다
# 쿠폰 자료는 가상의 카페 「볕뉘」의 지어낸 숫자입니다.
import math
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np

np.set_printoptions(precision=4, suppress=True)

# (1) 베르누이: 1 이 나올 확률 p, 0 이 나올 확률 1 − p. 평균 p, 분산 p(1−p)
COUPON = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1])
p = COUPON.mean()
print('1. 쿠폰을 쓴 사람 {}명 / {}명, p = {:.2f}'.format(COUPON.sum(), len(COUPON), p))
print('p(1−p) = {:.4f}   자료의 분산(ddof=0) = {:.4f}'.format(p * (1 - p), COUPON.var(ddof=0)))


# (2) 이항: n번 가운데 k번 성공. P(k) = C(n,k)·pᵏ·(1−p)ⁿ⁻ᵏ
def binom_pmf(k, n, p):
    return math.comb(n, k) * p ** k * (1 - p) ** (n - k)


pmf = np.array([binom_pmf(k, 10, 0.5) for k in range(11)])
# 평균과 분산을 정의대로 더해, 식 np · np(1−p) 와 비교합니다.
k = np.arange(11)
mean = np.sum(k * pmf)
print()
print('2. 이항(10, 0.5)')
print(pmf)
print('확률의 합 {:.4f}   P(5) = {:.4f}'.format(pmf.sum(), pmf[5]))
print('평균 {:.4f} (np = 5)   분산 {:.4f} (np(1−p) = 2.5)'.format(mean, np.sum((k - mean) ** 2 * pmf)))


# (3) 정규분포의 밀도: f(x) = 1/√(2πσ²) · exp(−(x−μ)²/(2σ²))
def normal_pdf(x, mu, sigma):
    return np.exp(-(x - mu) ** 2 / (2 * sigma ** 2)) / np.sqrt(2 * np.pi * sigma ** 2)


# 넓이 = 잘게 자른 직사각형(높이 × 폭)의 합. 가운데 높이를 씁니다.
def area(mu, sigma, a, b, pieces=20000):
    width = (b - a) / pieces
    mid = a + width * (np.arange(pieces) + 0.5)
    return np.sum(normal_pdf(mid, mu, sigma) * width)


# σ 가 작으면 좁은 대신 높아집니다. 높이는 1 을 넘어도 넓이는 1 입니다.
print()
print('3. 정규분포: 높이와 넓이')
print('σ = 1   가운데 높이 {:.4f}   전체 넓이 {:.4f}'.format(normal_pdf(0.0, 0, 1), area(0, 1, -8, 8)))
print('σ = 0.1 가운데 높이 {:.4f}   전체 넓이 {:.4f}'.format(normal_pdf(0.0, 0, 0.1), area(0, 0.1, -0.8, 0.8)))
for m in [1, 2, 3]:
    print('평균 ± {}σ 안의 넓이 {:.4f}'.format(m, area(0, 1, -m, m)))
print('가운데 95% 의 경계 ±{:.4f}σ'.format(NormalDist().inv_cdf(0.975)))

# (4) 표준화: z = (x − μ) / σ — 평균에서 표준편차 몇 개만큼 떨어졌나
z = (85 - 70) / 10
print()
print('4. 평균 70, 표준편차 10 에서 85 는 z = {:.2f}, 그 아래의 넓이 {:.4f}'.format(z, NormalDist().cdf(z)))
SALES = np.array([35, 41, 42, 50, 51, 60, 59, 68, 71, 72, 80, 81], dtype=float)
zs = (SALES - SALES.mean()) / SALES.std(ddof=0)
print('판매 12일을 표준화:', zs)
print('표준화한 뒤 평균 {:.4f}, 표준편차 {:.4f}'.format(round(zs.mean(), 4) + 0.0, zs.std(ddof=0)))

# (5) 난수로 뽑아 봅니다. normal 의 둘째 인자는 분산이 아니라 표준편차입니다.
rng = np.random.default_rng(7)
size = 50000
u = rng.uniform(0, 6, size)             # 균등[0, 6]: 평균 3, 분산 36/12 = 3
g = rng.normal(70, 10, size)            # 정규(평균 70, 표준편차 10)
print()
print('5. 난수 {}개씩'.format(size))
print('균등[0, 6]  평균 {:.2f} · 분산 {:.2f}'.format(u.mean(), u.var(ddof=0)))
print('정규(70, 10) 평균 {:.1f} · 표준편차 {:.1f}'.format(g.mean(), g.std(ddof=0)))
# 평균에서 m·σ 보다 가까운 값의 비율을 셉니다.
for m in [1, 2, 3]:
    print('평균 ± {}σ 안에 든 비율 {:.3f}'.format(m, np.mean(np.abs(g - 70) < m * 10)))

# (6) density=True 인 히스토그램은 높이가 아니라 넓이의 합이 1 입니다.
height, edges = np.histogram(g, bins=40, density=True)
print('막대 넓이의 합 {:.4f}'.format(np.sum(height * np.diff(edges))))
print('확인: 68 · 95 · 99.7 이 식의 넓이와 난수의 비율 양쪽에서 보입니다')

# (7) 히스토그램 위에 밀도 곡선을 겹칩니다.
fig, ax = plt.subplots(figsize=(6, 3.5), layout='constrained')
ax.hist(g, bins=40, density=True, alpha=0.5, label='samples')
grid = np.linspace(30, 110, 200)
ax.plot(grid, normal_pdf(grid, 70, 10), label='density f(x)')
ax.set_xlabel('x')
ax.set_ylabel('density')
ax.legend()
plt.show()

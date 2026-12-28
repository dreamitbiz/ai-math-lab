# 3부 7교시 확장 — 차이의 크기와 표본의 크기가 p 값을 어떻게 바꾸나
from statistics import NormalDist

import numpy as np

np.set_printoptions(precision=4, suppress=True)
std = NormalDist()        # 평균 0, 표준편차 1 인 정규분포


# (1) 표준편차 σ 를 아는 경우의 양쪽 p 값
#     z = (관찰한 차이) / (σ/√n),  p = 2 · P(Z ≥ |z|)
def p_value(effect, n):
    z = effect * np.sqrt(n)          # effect 는 표준편차의 몇 배인지
    return 2 * (1 - std.cdf(abs(z)))


print('1. 같은 크기의 차이, 다른 표본')
for effect, n in [(0.02, 25), (0.02, 10000), (0.5, 25)]:
    print('차이 {:.2f}σ, n = {:>5} → p = {:.4f}'.format(effect, n, p_value(effect, n)))


# (2) 검정력 1 − β: 효과가 정말 있을 때 유의하게 나올 확률
#     |z| 가 1.96 을 넘어야 기각합니다. 실제 효과만큼 z 의 가운데가 옮겨 갑니다.
def power(effect, n):
    shift = effect * np.sqrt(n)
    c = std.inv_cdf(0.975)
    return (1 - std.cdf(c - shift)) + std.cdf(-c - shift)


print()
print('2. 실제 효과가 0.5σ 일 때의 검정력')
for n in [10, 25, 50]:
    print('n = {:>2} → 검정력 {:.2f}, 2종 오류 {:.2f}'.format(n, power(0.5, n), 1 - power(0.5, n)))

# (3) H₀ 가 참일 때 p 값은 0 ~ 1 에 고르게 퍼집니다.
rng = np.random.default_rng(7)
z = rng.standard_normal(10000)       # 효과가 없으면 z 는 표준정규분포를 따릅니다
p = np.array([2 * (1 - std.cdf(abs(v))) for v in z])
counts, _ = np.histogram(p, bins=5, range=(0, 1))
print()
print('3. 효과가 없는 검정 1만 번')
print('p 값을 다섯 칸으로 나눈 비율', np.round(counts / len(p), 2))
print('p ≤ 0.05 인 비율 {:.2f}'.format(np.mean(p <= 0.05)))
print('확인: 아주 작은 차이도 표본이 크면 유의해지고, 효과가 없어도 20번에 한 번쯤은 걸립니다')

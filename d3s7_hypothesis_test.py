# 3부 7교시 — 순열 검정으로 쿠폰 문구 A/B 를 비교합니다
# 쿠폰 문구 자료는 지어낸 숫자입니다.
from itertools import combinations
from math import comb

import matplotlib.pyplot as plt
import numpy as np

np.set_printoptions(precision=4, suppress=True)

# (1) 동전 20번에 앞면 16번: H₀(공정한 동전)이 참일 때 이만큼 치우칠 확률
upper = sum(comb(20, k) for k in range(16, 21)) / 2 ** 20
print('1. 동전 20번 중 앞면 16번 이상 {:.4f}, 양쪽 p 값 {:.4f}'.format(upper, 2 * upper))

# (2) 작은 순열 검정: 10개를 5개씩 나누는 252가지를 모두 셉니다(난수 없음).
a = np.array([12, 14, 15, 16, 18])
b = np.array([15, 17, 18, 20, 21])
pool = np.concatenate([a, b])
observed = abs(b.mean() - a.mean())
diffs = []
for pick in combinations(range(10), 5):         # A 로 부를 5개의 자리
    mask = np.zeros(10, dtype=bool)
    mask[list(pick)] = True
    diffs.append(abs(pool[~mask].mean() - pool[mask].mean()))
diffs = np.array(diffs)
hit = np.sum(diffs >= observed - 1e-9)          # 반올림 오차만큼 여유를 둡니다
print('2. 차이 {:.1f}   {}가지 중 {}가지가 이만큼 이상 → p = {:.4f}'.format(observed, len(diffs), hit, hit / len(diffs)))

# (3) 쿠폰 문구 A/B: 200명씩 보내 A 는 40명, B 는 60명이 썼습니다.
A = np.concatenate([np.ones(40), np.zeros(160)])
B = np.concatenate([np.ones(60), np.zeros(140)])
gap = B.mean() - A.mean()
print()
print('3. 사용률 A {:.3f}, B {:.3f}, 차이 {:.3f}'.format(A.mean(), B.mean(), gap))


# H₀: 문구는 상관없다 → 이름표를 마구 섞어도 차이의 분포가 같아야 합니다.
def permutation_test(A, B, repeat, rng):
    pool = np.concatenate([A, B])
    out = np.empty(repeat)
    for i in range(repeat):
        mixed = rng.permutation(pool)           # 이름표 섞기
        out[i] = mixed[len(A):].mean() - mixed[:len(A)].mean()
    return out


rng = np.random.default_rng(7)
null = permutation_test(A, B, 10000, rng)
extreme = np.sum(np.abs(null) >= abs(gap) - 1e-9)   # 양쪽: 절댓값으로 비교
p = extreme / len(null)
print('섞은 1만 번의 차이: 평균 {:.3f}, 표준편차 {:.3f}'.format(round(null.mean(), 3) + 0.0, null.std(ddof=0)))
print('p 값 약 {:.2f} → 5% 수준에서 {}'.format(p, '기각' if p <= 0.05 else '기각하지 못함'))

# (4) 같은 비율, 작은 표본: 20명씩 4명과 6명이면?
small = permutation_test(np.repeat([1.0, 0.0], [4, 16]), np.repeat([1.0, 0.0], [6, 14]), 10000, rng)
ps = np.mean(np.abs(small) >= 0.1 - 1e-9)
print('20명씩이면 같은 차이 0.100 의 p 값 약 {:.1f}'.format(ps))

# (5) 유의하다 ≠ 크다, 그리고 여러 번 검정의 함정
print()
print('4. 효과가 없는데 20번 검정해 한 번 이상 유의할 확률 {:.4f}'.format(1 - 0.95 ** 20))
# H₀ 가 참이면 p 값은 0 ~ 1 에 고르게 퍼집니다 → 균등 난수로 흉내 냅니다.
fake = rng.random((10000, 20))
print('   난수로 1만 번: {:.2f}'.format(np.mean((fake <= 0.05).any(axis=1))))

# (6) 유의한 것 가운데 헛것의 비율 — 3부 1교시의 베이즈와 같은 계산
real, power, alpha = 0.10, 0.80, 0.05
true_hit = real * power                         # 효과가 있고 찾아냄
false_hit = (1 - real) * alpha                  # 효과가 없는데 유의(1종 오류)
print('5. 유의한 결과 가운데 실제로는 효과가 없는 비율 {:.2f}'.format(false_hit / (true_hit + false_hit)))
print('확인: p 값은 섞었을 때 관찰한 차이만큼 벌어지는 비율입니다')

# (7) H₀ 가 참일 때의 분포 위에 관찰한 차이를 표시합니다.
fig, ax = plt.subplots(figsize=(6, 3.5), layout='constrained')
ax.hist(null, bins=31)
ax.axvline(gap, color='red', label='observed')
ax.axvline(-gap, color='red', linestyle='--')
ax.set_xlabel('difference (B - A) after shuffling')
ax.set_ylabel('count')
ax.legend()
plt.show()

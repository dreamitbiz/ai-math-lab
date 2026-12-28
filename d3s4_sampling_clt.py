# 3부 4교시 — 표본평균은 얼마나 흔들리나: 큰 수의 법칙과 중심극한정리
import matplotlib.pyplot as plt
import numpy as np

np.set_printoptions(precision=4, suppress=True)

MU = 3.5                          # 주사위의 모평균
SIGMA = np.sqrt(35 / 12)          # 주사위의 모표준편차

# (1) 난수 없이: 주사위 두 개의 평균은 36가지. 표준편차가 σ/√2 인지 확인합니다.
a, b = np.meshgrid(np.arange(1, 7), np.arange(1, 7))
two = (a + b).ravel() / 2
print('1. 주사위 두 개의 평균 36가지')
print('평균 {:.4f}   표준편차 {:.4f}   σ/√2 = {:.4f}'.format(two.mean(), two.std(ddof=0), SIGMA / np.sqrt(2)))
values, counts = np.unique(two, return_counts=True)
print('평균 값', values)
print('가짓수 ', counts)

# (2) 큰 수의 법칙: 던진 횟수가 늘면 표본평균이 3.5 에 가까워집니다.
rng = np.random.default_rng(7)
rolls = rng.integers(1, 7, 100000)         # 1 이상 7 미만의 정수
running = np.cumsum(rolls) / np.arange(1, len(rolls) + 1)   # 여기까지의 평균
print()
print('2. 큰 수의 법칙')
for n in [10, 100, 1000, 10000, 100000]:
    print('{:>6}번까지의 평균 {:.3f}   표준오차 σ/√n = {:.4f}'.format(n, running[n - 1], SIGMA / np.sqrt(n)))


# 치우친 정도(왜도): 좌우가 같으면 0, 오른쪽 꼬리가 길면 양수
def skew(v):
    z = (v - v.mean()) / v.std(ddof=0)
    return np.mean(z ** 3)


# (3) 중심극한정리: 한쪽으로 치우친 분포(지수분포)에서 n개씩 뽑아 평균을 냅니다.
#     평균 하나를 얻는 일을 2만 번 되풀이해 「평균들의 분포」를 봅니다.
REPEAT = 20000
print()
print('3. 지수분포(평균 1, 표준편차 1)의 표본평균 2만 개')
means = {}
for n in [1, 5, 30]:
    sample = rng.exponential(1.0, (REPEAT, n))     # 행이 되풀이, 열이 표본
    means[n] = sample.mean(axis=1)
    print('n = {:>2}   표준편차 {:.2f} (이론 {:.2f})   왜도 {:.1f}'.format(
        n, means[n].std(ddof=0), 1 / np.sqrt(n), skew(means[n])))

# (4) 95% 신뢰구간: 9명, 평균 50, 표준편차 6 — t 값 2.306 은 자유도 8 의 값입니다.
n, xbar, s, t8 = 9, 50.0, 6.0, 2.306
se = s / np.sqrt(n)                                # 표준오차 s/√n
print()
print('4. 표준오차 {:.2f}, 95% 신뢰구간 ({:.2f}, {:.2f})'.format(se, xbar - t8 * se, xbar + t8 * se))

# (5) 신뢰구간의 뜻: 구간을 2만 번 만들어, 참값을 덮은 비율을 셉니다.
n = 9
sample = rng.normal(50, 6, (REPEAT, n))
xbar = sample.mean(axis=1)
se = sample.std(axis=1, ddof=1) / np.sqrt(n)
for name, c in [('t = 2.306', 2.306), ('1.96     ', 1.96)]:
    cover = np.mean((xbar - c * se < 50) & (50 < xbar + c * se))
    print('{} 로 만든 구간이 참값 50 을 덮은 비율 {:.2f}'.format(name, cover))

# (6) 표준오차를 절반으로 줄이려면 표본이 4배 필요합니다.
print()
print('5. 표준오차: n = 25 → {:.2f}, n = 100 → {:.2f}'.format(10 / np.sqrt(25), 10 / np.sqrt(100)))
# 정확도도 0 과 1 의 평균이므로 표준오차가 있습니다: √(p(1−p)/n)
print('정확도 0.7, 문항 100개의 표준오차 {:.3f}'.format(np.sqrt(0.7 * 0.3 / 100)))
print('확인: n 이 커질수록 표준편차는 1/√n 으로 줄고 왜도는 0 에 가까워집니다')

# (7) 표본평균의 분포가 좁아지며 좌우가 같아지는 모습
fig, axes = plt.subplots(1, 3, figsize=(9, 3), layout='constrained')
for ax, n in zip(axes, [1, 5, 30]):
    ax.hist(means[n], bins=50, density=True)
    ax.set_title('mean of n = ' + str(n))
    ax.set_xlim(0, 4)
plt.show()

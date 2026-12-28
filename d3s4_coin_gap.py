# 3부 4교시 확장 — 앞면이 많이 나왔으면 이제 뒷면이 나올 차례일까요?
import numpy as np

np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(7)

# (1) 동전 n번 던지기를 1,000번 되풀이합니다. 1 이 앞면, 0 이 뒷면입니다.
#     개수의 차이 |앞면 − n/2| 와 비율의 차이 |앞면/n − 1/2| 를 나란히 봅니다.
REPEAT = 1000
print('1. 절반에서 벗어난 정도(1,000번 되풀이한 평균)')
print('던진 횟수   개수의 차이   비율의 차이')
gaps = []
ratios = []
for n in [100, 1000, 10000]:
    heads = rng.integers(0, 2, (REPEAT, n)).sum(axis=1)
    gap = np.mean(np.abs(heads - n / 2))
    gaps.append(gap)
    ratios.append(gap / n)
    print('{:>8}   {:>10.0f}   {:>10.3f}'.format(n, gap, gap / n))

# 개수의 차이는 커지는데 비율의 차이는 작아집니다.
print('개수의 차이는 커지는가', bool(np.all(np.diff(gaps) > 0)))
print('비율의 차이는 줄어드는가', bool(np.all(np.diff(ratios) < 0)))

# (2) 앞면이 다섯 번 이어진 바로 다음 한 번만 모아 앞면의 비율을 셉니다.
#     동전이 앞의 결과를 기억한다면 0.5 보다 작아야 합니다.
flips = rng.integers(0, 2, 200000)
streak = np.ones(len(flips) - 5, dtype=bool)
for back in range(5):
    streak &= flips[back:back + len(streak)] == 1
after = flips[5:][streak]
print()
print('2. 앞면 다섯 번 뒤에 다시 앞면이 나온 비율 {:.2f}'.format(after.mean()))
print('확인: 모자란 뒷면을 채워 주는 것이 아니라, 많이 던질수록 차이가 묽어집니다')

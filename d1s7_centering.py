# 확장 — 중심화를 빠뜨리거나 단위를 바꾸면 첫 방향이 어떻게 달라지는가
import numpy as np

np.set_printoptions(precision=4, suppress=True)


def first_direction(M):
    """SVD 로 첫 방향을 구하고, 첫 성분이 양수가 되게 부호를 맞춥니다."""
    vec = np.linalg.svd(M, full_matrices=False)[2][0]      # Vh 의 첫 행
    return vec if vec[0] >= 0 else -vec


# ① 중심화를 빠뜨린 경우 — 평균이 원점에서 먼 점 다섯 개
P = np.array([[10, 1], [11, 0], [9, 2], [12, -1], [8, 3]], dtype=float)
mean = P.mean(axis=0)
print('평균 =', mean)
print('중심화한 첫 방향    =', first_direction(P - mean))
print('중심화하지 않은 것  =', first_direction(P))
# 중심화하지 않으면 「원점에서 평균을 바라보는 방향」에 끌려갑니다.
print('평균 쪽을 보는 방향 =', mean / np.linalg.norm(mean))

# ② 단위를 바꾼 경우 — 금액을 천 원에서 원으로 적으면 숫자가 1000배가 됩니다.
VISITS = [2, 4, 5, 7, 8, 10, 11, 13, 15, 16]
SPEND = [4.0, 4.5, 5.5, 5.0, 6.5, 6.0, 7.5, 7.0, 8.5, 9.0]
X = np.column_stack([VISITS, SPEND]).astype(float)
Xc = X - X.mean(axis=0)
print('천 원 단위의 첫 방향 =', first_direction(Xc))
print('원 단위의 첫 방향    =', first_direction(Xc * np.array([1.0, 1000.0])))

# ③ 표준화 — 특징마다 표준편차(ddof=1)로 나누면 단위의 영향이 사라집니다.
Zc = Xc / Xc.std(axis=0, ddof=1)
print('표준화한 첫 방향     =', first_direction(Zc))

print('확인: 중심화 앞뒤의 방향이 전혀 다른지, 원 단위에서는 금액 쪽으로 쏠리는지 보세요.')

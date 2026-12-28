# 확장 — 점 네 개로 정규방정식을 손으로 풀어 보기
import numpy as np

np.set_printoptions(precision=4, suppress=True)

# 점 (0, 1), (1, 3), (2, 4), (3, 8) — 손 계산이 되도록 고른 작은 수입니다.
x = np.array([0.0, 1.0, 2.0, 3.0])
y = np.array([1.0, 3.0, 4.0, 8.0])
X = np.column_stack([np.ones(4), x])

# ① XᵀX 와 Xᵀy 의 원소는 모두 간단한 합입니다.
n, sx, sxx = len(x), np.sum(x), np.sum(x ** 2)
sy, sxy = np.sum(y), np.sum(x * y)
print('n = {}  Σx = {:.0f}  Σx² = {:.0f}  Σy = {:.0f}  Σxy = {:.0f}'.format(n, sx, sxx, sy, sxy))
print('XᵀX =')
print(X.T @ X)
print('Xᵀy =', X.T @ y)

# ② 2×2 라서 역행렬 공식으로 풀 수 있습니다.
det = n * sxx - sx * sx                       # ad − bc
intercept = (sxx * sy - sx * sxy) / det
slope = (n * sxy - sx * sy) / det
print('행렬식 {:.0f}  절편 {:.4f}  기울기 {:.4f}'.format(det, intercept, slope))
print('lstsq 의 답  ', np.linalg.lstsq(X, y, rcond=None)[0])

# ③ 예측 · 잔차 · 잔차제곱합
pred = intercept + slope * x
res = y - pred
print('예측 =', pred)
print('잔차 =', res)
print('잔차의 합이 0 인가:', bool(np.isclose(np.sum(res), 0.0)))
print('잔차제곱합 {:.4f}  평균 {:.4f}'.format(np.sum(res ** 2), np.mean(res ** 2)))

# ④ 그림자의 넓은 뜻 — 투영행렬 H = X (XᵀX)⁻¹ Xᵀ 가 y 를 예측으로 보냅니다.
H = X @ np.linalg.inv(X.T @ X) @ X.T
print('H @ y =', H @ y)
print('두 번 투영해도 그대로인가(H H = H):', bool(np.allclose(H @ H, H)))

print('확인: 손으로 푼 절편 0.7 · 기울기 2.2 가 lstsq 의 답과 같은지 보세요.')

# 1부 6교시 — 거리 · 투영을 거쳐 12일 자료에 직선 맞추기
# 기온과 판매 자료는 학습용으로 지어낸 것입니다.
import numpy as np

np.set_printoptions(precision=4, suppress=True)

# (나) 12일의 낮 기온(℃)과 아이스 음료 판매(잔)
TEMP = [18, 20, 21, 23, 24, 26, 27, 29, 30, 31, 33, 34]
SALES = [35, 41, 42, 50, 51, 60, 59, 68, 71, 72, 80, 81]

# ① 노름과 거리 — L1 은 칸을 따라 걷기, L2 는 곧장 가기입니다.
print('[1] 노름과 거리')
v = np.array([3.0, -4.0])
print('L1 = Σ|vᵢ|    :', np.sum(np.abs(v)), np.linalg.norm(v, 1))
print('L2 = √(Σvᵢ²) :', np.sqrt(np.sum(v ** 2)), np.linalg.norm(v))
latte = np.array([3.0, 5.0, 1.0, 7.0])       # 카페라테 [단맛, 쓴맛, 신맛, 우유]
vanilla = np.array([7.0, 4.0, 1.0, 7.0])     # 바닐라라테
print('두 라테의 거리 L1 {:.4f}  L2 {:.4f}'.format(
    np.linalg.norm(latte - vanilla, 1), np.linalg.norm(latte - vanilla)))

# ② 투영 — b 가 a 방향에 드리운 그림자: p = (a·b)/(a·a) · a
print('[2] 투영')
a = np.array([1.0, 1.0])
b = np.array([2.0, 3.0])
p = (a @ b) / (a @ a) * a
r = b - p                                     # 잔차 — 그림자로 설명하지 못한 나머지
print('그림자 p =', p, ' 잔차 r =', r, ' r · a =', r @ a)

# ③ 최소제곱 — 방정식 12개, 미지수 2개. X 의 열은 [1, 기온] 입니다.
print('[3] 정규방정식')
t = np.array(TEMP, dtype=float)
y = np.array(SALES, dtype=float)
X = np.column_stack([np.ones(len(t)), t])     # 모양 (12, 2)
XtX = X.T @ X
Xty = X.T @ y
print('X 의 모양', X.shape)
print('XᵀX =')
print(XtX)
print('Xᵀy =', Xty)
# 2×2 라서 손으로도 풀립니다: 기울기 = (n Σty − Σt Σy) / (n Σt² − (Σt)²)
top = XtX[0, 0] * Xty[1] - XtX[0, 1] * Xty[0]
bottom = XtX[0, 0] * XtX[1, 1] - XtX[0, 1] ** 2
print('손 계산: {:.0f} / {:.0f} = {:.4f}'.format(top, bottom, top / bottom))
theta = np.linalg.solve(XtX, Xty)             # XᵀX θ = Xᵀy
print('절편 {:.4f}  기울기 {:.4f}'.format(theta[0], theta[1]))

# ④ 같은 답을 np.linalg.lstsq 로 — 실제로는 이쪽을 씁니다.
print('[4] np.linalg.lstsq')
sol, rss, rank, sv = np.linalg.lstsq(X, y, rcond=None)
print('절편 {:.4f}  기울기 {:.4f}'.format(sol[0], sol[1]))
print('잔차제곱합 {:.4f}  랭크 {}'.format(rss[0], rank))
print('조건수: X {:.1f}  XᵀX {:.1f}'.format(np.linalg.cond(X), np.linalg.cond(XtX)))

# ⑤ 잔차 — 실제 판매와 직선의 세로 차이
print('[5] 잔차')
pred = X @ sol
res = y - pred
for ti, yi, pi, ri in zip(TEMP, SALES, pred, res):
    print('{}도  실제 {}  직선 {:.2f}  차이 {:+.2f}'.format(ti, yi, pi, ri))
# 투영의 성질 그대로 잔차는 X 의 모든 열과 직교합니다: Xᵀr = 0
print('Xᵀr 가 모두 0 인가:', bool(np.allclose(X.T @ res, 0.0, atol=1e-8)))
print('평균제곱오차 {:.4f}'.format(np.mean(res ** 2)))

# ⑥ 정말 가장 작은가 — 기울기를 조금 바꿔 봅니다.
print('[6] 기울기를 흔들어 보기')
for dw in [-0.1, -0.01, 0.0, 0.01, 0.1]:
    trial = y - (sol[0] + (sol[1] + dw) * t)
    print('기울기 {:.4f} → 잔차제곱합 {:.4f}'.format(sol[1] + dw, np.sum(trial ** 2)))
print('28도일 때 직선의 값 {:.2f}잔'.format(sol[0] + sol[1] * 28))

# ⑦ 그림 — 점과 직선, 세로 선이 잔차입니다.
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(5, 3.6), layout='constrained')
ax.scatter(t, y, label='data')
ax.plot(t, pred, color='C1', label='least squares line')
ax.vlines(t, pred, y, color='gray', lw=1)
ax.set_xlabel('temperature')
ax.set_ylabel('sales')
ax.legend()
plt.show()

print('확인: 정규방정식과 lstsq 의 절편 · 기울기가 같은지, 가운데 줄의 잔차제곱합이 가장 작은지 보세요.')

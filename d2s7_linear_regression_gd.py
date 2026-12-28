# 2부 종합 — 선형회귀를 경사하강으로
# 손실 L(w) = (1/n) ‖Xw − y‖²,  기울기 ∇L = (2/n) Xᵀ(Xw − y)
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=4, suppress=True)

# 지어낸 자료: 12일의 낮 기온(℃)과 아이스 음료 판매(잔)
TEMP = np.array([18, 20, 21, 23, 24, 26, 27, 29, 30, 31, 33, 34], dtype=float)
SALES = np.array([35, 41, 42, 50, 51, 60, 59, 68, 71, 72, 80, 81], dtype=float)


def loss(w, X, y):
    # 평균제곱오차 (1/n) Σ (예측 − 정답)²
    return np.mean((X @ w - y) ** 2)


def grad(w, X, y):
    # (2/n) Xᵀ(Xw − y) — 결과의 모양은 w 와 같다
    return 2 / len(y) * X.T @ (X @ w - y)


def numerical_gradient(w, X, y, h=1e-5):
    # 검산용: 매개변수를 하나씩 ±h 움직인다
    g = np.zeros_like(w)
    for i in range(len(w)):
        step = np.zeros_like(w)
        step[i] = h
        g[i] = (loss(w + step, X, y) - loss(w - step, X, y)) / (2 * h)
    return g


def descend(X, y, eta, steps):
    # 모든 매개변수를 한 번에 갱신한다: w ← w − η∇L
    w = np.zeros(X.shape[1])
    path = [w]
    for _ in range(steps):
        w = w - eta * grad(w, X, y)
        path.append(w)
    return np.array(path)


# (1) 손으로 따라 하는 네 점: (0, 1), (1, 3), (2, 4), (3, 8)
X4 = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])   # 열: 1, x
y4 = np.array([1.0, 3.0, 4.0, 8.0])
w0 = np.zeros(2)
g_sum = np.zeros(2)
for x_i, y_i in zip(X4, y4):                 # Σ 를 for 문으로
    g_sum = g_sum + 2 * (x_i @ w0 - y_i) * x_i
print('(1) 네 점, 시작 (절편, 기울기) = (0, 0)')
print('for 문의 기울기 벡터', g_sum / 4, '· 행렬 꼴', grad(w0, X4, y4))
print(f'수치 미분과의 최대 차이 {np.max(np.abs(grad(w0, X4, y4) - numerical_gradient(w0, X4, y4))):.7f}')
path4 = descend(X4, y4, 0.1, 100)
for k in [0, 1, 2, 10, 100]:
    print(f'{k:3d}걸음  w = {path4[k]}  손실 {loss(path4[k], X4, y4):.4f}')

# (2) 12일 자료: 최소제곱의 답을 먼저 구해 둔다
X = np.column_stack([np.ones(12), TEMP])
w_ls = np.linalg.lstsq(X, SALES, rcond=None)[0]
print()
print(f'(2) 최소제곱: 절편 {w_ls[0]:.4f}, 기울기 {w_ls[1]:.4f}, 손실 {loss(w_ls, X, SALES):.4f}')

# (3) 기온을 그대로 쓰면 굽은 정도가 크게 다른 골짜기가 된다
lam = np.linalg.eigh(2 / 12 * X.T @ X).eigenvalues
print()
print(f'(3) 그대로: 헤시안 고유값 {lam[0]:.4f}, {lam[1]:.2f} → 학습률의 한계 {2 / lam[1]:.5f}')
# 한계보다 작은 0.001 로 아주 오래 걸어 본다
path_raw = descend(X, SALES, 0.001, 100000)
for k in [10, 1000, 10000, 100000]:
    w = path_raw[k]
    print(f'{k:6d}걸음  절편 {w[0]:9.4f}  기울기 {w[1]:.4f}  손실 {loss(w, X, SALES):.4f}')

# (4) 표준화: z = (기온 − 평균) / 표준편차 (ddof=0)
mu, sigma = TEMP.mean(), TEMP.std(ddof=0)
Z = np.column_stack([np.ones(12), (TEMP - mu) / sigma])
lam_z = np.linalg.eigh(2 / 12 * Z.T @ Z).eigenvalues
print()
print(f'(4) 표준화: 평균 {mu:.4f}, 표준편차 {sigma:.4f}, 헤시안 고유값 {np.round(lam_z, 4)}')
# 두 방향의 굽은 정도가 같아져 학습률 0.1 을 쓸 수 있다
path_std = descend(Z, SALES, 0.1, 100)
for k in [0, 1, 10, 50, 100]:
    print(f'{k:6d}걸음  손실 {loss(path_std[k], Z, SALES):.4f}')

# (5) 원래 단위로 되돌리기: 기울기 = v₁/σ, 절편 = v₀ − 기울기·평균
v = path_std[-1]
slope = v[1] / sigma
intercept = v[0] - slope * mu
print()
print(f'(5) 표준화한 자료의 답 {v}')
print(f'되돌린 직선: 절편 {intercept:.4f}, 기울기 {slope:.4f}')
print(f'최소제곱과의 최대 차이 {max(abs(intercept - w_ls[0]), abs(slope - w_ls[1])):.6f}')
print(f'28℃ 인 날의 예측 {intercept + slope * 28:.1f}잔')

print()
print('확인: 100걸음 만에 최소제곱의 답과 넷째 자리까지 같아진다')

# 그림: 왼쪽은 손실이 줄어드는 모습, 오른쪽은 맞춘 직선
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.5), layout='constrained')
ax1.plot([loss(p, X, SALES) for p in path_raw[:101]], label='raw')
ax1.plot([loss(p, Z, SALES) for p in path_std], label='standardized')
ax1.set_yscale('log')
ax1.set_xlabel('step')
ax1.set_ylabel('loss')
ax1.legend()
ax2.scatter(TEMP, SALES)
ax2.plot(TEMP, intercept + slope * TEMP, color='tab:red')
ax2.set_xlabel('temperature')
ax2.set_ylabel('cups sold')
plt.show()

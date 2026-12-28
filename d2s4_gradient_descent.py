# 경사하강법 — 기울기의 반대쪽으로 한 걸음씩
# 갱신식: w ← w − η · dL/dw
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=4, suppress=True)

# 지어낸 자료: 12일의 낮 기온(℃)과 아이스 음료 판매(잔)
TEMP = np.array([18, 20, 21, 23, 24, 26, 27, 29, 30, 31, 33, 34], dtype=float)
SALES = np.array([35, 41, 42, 50, 51, 60, 59, 68, 71, 72, 80, 81], dtype=float)

# (1) 손으로 따라 하는 예: L(w) = (w − 3)², dL/dw = 2(w − 3)
print('(1) L(w) = (w − 3)², 시작 0, η = 0.1')
w, eta = 0.0, 0.1
for k in range(1, 6):
    grad = 2 * (w - 3)
    w_new = w - eta * grad        # w ← w − η · dL/dw
    print(f'{k}걸음: 기울기 {grad:7.4f}  w {w:.4f} → {w_new:.4f}')
    w = w_new
for k in range(6, 51):
    w = w - eta * 2 * (w - 3)
print(f'50걸음 뒤 w = {w:.5f}')

# (2) 자료에서 평균을 빼 두면 직선 s = w·t 의 기울기 w 하나만 남는다
t = TEMP - TEMP.mean()
s = SALES - SALES.mean()
print()
print(f'(2) 평균 기온 {TEMP.mean():.4f}, 평균 판매 {SALES.mean():.4f} 을 뺐다')


def loss(w):
    # L(w) = (1/n) Σ (w·tᵢ − sᵢ)²
    return np.mean((w * t - s) ** 2)


def grad_loss(w):
    # dL/dw = (2/n) Σ tᵢ (w·tᵢ − sᵢ)
    return 2 * np.mean(t * (w * t - s))


num = (loss(1 + 1e-5) - loss(1 - 1e-5)) / 2e-5
print(f'w = 1 의 기울기: 손 {grad_loss(1.0):.4f} · 수치 {num:.4f} · 차이 {abs(grad_loss(1.0) - num):.6f}')


def descend(eta, w=0.0, max_steps=200, tol=1e-6):
    # 멈추는 조건 두 가지: 기울기가 tol 보다 작아지거나, 걸음 수를 다 쓰거나
    history = [w]
    for step in range(max_steps):
        g = grad_loss(w)
        if abs(g) < tol:
            break
        w = w - eta * g
        history.append(w)
    return w, history


# (3) 알맞은 학습률로 내려가기
print()
print('(3) η = 0.005 로 내려가기')
w_gd, hist = descend(0.005)
for k in [0, 1, 2, 3, 5, 10, 20]:
    print(f'{k:3d}걸음  w = {hist[k]:.4f}  손실 {loss(hist[k]):9.4f}')
print(f'{len(hist) - 1}걸음에서 멈춤: w = {w_gd:.4f}, 손실 {loss(w_gd):.4f}')

# (4) 같은 답을 공식으로: 기울기가 0 이 되는 w = Σ t·s / Σ t²
w_exact = (t @ s) / (t @ t)
b = SALES.mean() - w_gd * TEMP.mean()
print()
print(f'(4) 공식의 답 {w_exact:.4f} · 경사하강의 답 {w_gd:.4f}')
print(f'원래 자료의 직선: 판매 = {w_gd:.4f} × 기온 + ({b:.4f})')

# (5) 학습률을 바꾸면: 넘나들며 수렴 → 발산
curve = 2 * np.mean(t ** 2)       # 손실 곡선의 굽은 정도 d²L/dw²
print()
print(f'(5) 학습률의 한계 2 / {curve:.4f} = {2 / curve:.4f}')
for eta in [0.0005, 0.005, 0.03, 0.041]:
    w_end, h = descend(eta, max_steps=20)
    head = ', '.join(f'{v:.2f}' for v in h[1:5])
    print(f'η = {eta:.4f}  처음 네 걸음 {head}  → 20걸음 뒤 {w_end:.4f}')

print()
print('확인: 경사하강의 답과 공식의 답이 넷째 자리까지 같다')

# 그림: 손실 곡선 위를 내려가는 점
grid = np.linspace(-0.5, 6.5, 100)
fig, ax = plt.subplots(figsize=(5, 3.5), layout='constrained')
ax.plot(grid, [loss(v) for v in grid], label='loss L(w)')
ax.plot(hist[:12], [loss(v) for v in hist[:12]], 'o-', label='eta = 0.005')
ax.set_xlabel('w')
ax.set_ylabel('loss')
ax.legend()
plt.show()

# 학습률 · 모멘텀 · Adam — 같은 골짜기를 내려가는 세 가지 걸음
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=4, suppress=True)


def grad_1d(w):
    # L(w) = (w − 3)² 의 기울기 2(w − 3)
    return 2 * (w - 3)


# (1) 학습률의 모습: 남은 오차가 한 걸음마다 (1 − 2η) 배
print('(1) L(w) = (w − 3)² 에서 학습률 바꾸기 (시작 0, 6걸음)')
for eta in [0.01, 0.1, 0.5, 0.9, 1.0, 1.1]:
    # 지나온 자리를 path 에 모아 한 줄로 찍는다
    w, path = 0.0, []
    for _ in range(6):
        w = w - eta * grad_1d(w)
        path.append(w)
    print(f'η = {eta:4.2f}  배율 {1 - 2 * eta + 0.0:5.2f}  ' + ' '.join(f'{v:7.4f}' for v in path))

# (2) 모멘텀: v ← μv − η∇L,  w ← w + v
print()
print('(2) 모멘텀 μ = 0.9, η = 0.1')
w, v, mu, eta = 0.0, 0.0, 0.9, 0.1
for k in range(1, 7):
    v = mu * v - eta * grad_1d(w)     # 지난 속도를 조금 남기고 새 내리막을 더한다
    w = w + v
    print(f'{k}걸음  속도 {v:7.4f}  w {w:.4f}')


# (3) Adam — Kingma 와 Ba 의 2014년 논문, 알고리즘 1 (모두 원소별 계산)
def adam_steps(grad, w, steps, alpha=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
    m, v = np.zeros_like(w), np.zeros_like(w)
    path = [w]
    for t in range(1, steps + 1):
        g = grad(w)
        m = beta1 * m + (1 - beta1) * g           # 기울기의 이동평균
        v = beta2 * v + (1 - beta2) * g ** 2      # 기울기 제곱의 이동평균
        m_hat = m / (1 - beta1 ** t)              # 0 에서 시작한 치우침 보정
        v_hat = v / (1 - beta2 ** t)
        w = w - alpha * m_hat / (np.sqrt(v_hat) + eps)
        path.append(w)
    return np.array(path)


print()
print('(3) Adam')
path = adam_steps(grad_1d, np.array([0.0]), 5, alpha=0.1)
print('α = 0.1 의 다섯 걸음', path[1:, 0])
# 기본값 α = 0.001 에서 기울기의 크기만 1,000배 다르게 준다
for size in [6.0, 0.006]:
    first = adam_steps(lambda w: np.array([-size]), np.array([0.0]), 1)
    print(f'기울기의 크기가 {size} 일 때 첫 걸음의 크기 {first[1, 0]:.6f}')

# (4) 길쭉한 골짜기 f(x, y) = ½(x² + 25y²), 기울기 (x, 25y), 시작 (10, 1)
CURVE = np.array([1.0, 25.0])
START = np.array([10.0, 1.0])


def valley(p):
    # y 쪽이 x 쪽보다 25배 급하게 굽은 그릇
    return 0.5 * np.sum(CURVE * p ** 2)


def grad_valley(p):
    # 원소별로 (1·x, 25·y)
    return CURVE * p


def gd(eta, steps=100, mu=0.0):
    # mu = 0 이면 보통의 경사하강, 0 보다 크면 모멘텀
    p, v = START.copy(), np.zeros(2)
    path = [p]
    for _ in range(steps):
        # v ← μv − η∇f,  p ← p + v
        v = mu * v - eta * grad_valley(p)
        p = p + v
        path.append(p)
    return np.array(path)


print()
print('(4) 골짜기에서 100걸음 뒤의 손실 (시작 손실 ' + f'{valley(START):.1f})')
# 같은 출발점에서 방법과 학습률만 바꾼다
runs = {
    'GD eta=0.04': gd(0.04),
    'GD eta=0.07': gd(0.07),
    'Momentum eta=0.04': gd(0.04, mu=0.9),
    'Adam alpha=0.3': adam_steps(grad_valley, START, 100, alpha=0.3),
}
# 10걸음과 100걸음의 순위가 다른 것을 본다
for name, path in runs.items():
    print(f'{name:18s} 10걸음 {valley(path[10]):9.4f}   100걸음 {valley(path[100]):.6f}')
print(f'GD eta=0.081 은 100걸음 뒤 {valley(gd(0.081)[100]):.0f} (발산)')
print('GD eta=0.07 의 y 좌표 처음 다섯 걸음', gd(0.07)[1:6, 1])

print()
print('확인: 순위는 학습률에 따라 바뀐다 — 어느 방법이 언제나 앞서는 것은 아니다')

# 그림: 등고선 위의 세 길 (앞의 30걸음)
# 가로 80칸 × 세로 60칸 격자의 모든 점의 x 좌표 표와 y 좌표 표
gx, gy = np.meshgrid(np.linspace(-8, 11, 80), np.linspace(-1.6, 1.6, 60))
fig, ax = plt.subplots(figsize=(7, 3.5), layout='constrained')
ax.contour(gx, gy, 0.5 * (gx ** 2 + 25 * gy ** 2), levels=[1, 5, 15, 30, 50])
for name in ['GD eta=0.07', 'Momentum eta=0.04', 'Adam alpha=0.3']:
    ax.plot(runs[name][:30, 0], runs[name][:30, 1], '.-', label=name)
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.legend()
plt.show()

# 확장 — 일부러 틀린 역전파를 기울기 검사가 잡아내는지 보기
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
Y = np.eye(2)[[0, 1, 1, 0]]
rng = np.random.default_rng(7)
# 검사만 하므로 학습하지 않은 난수 가중치면 충분합니다.
W1 = rng.standard_normal((2, 3))
W2 = rng.standard_normal((3, 2))


def forward(W1):
    """편향을 뺀 작은 2층 망의 순전파"""
    H = np.tanh(X @ W1)
    Z = H @ W2
    e = np.exp(Z - Z.max(axis=1, keepdims=True))
    return H, e / e.sum(axis=1, keepdims=True)


def loss(W1):
    """L = 평균( −Σ y log p )"""
    return -(Y * np.log(forward(W1)[1])).sum(axis=1).mean()


# 세 가지 역전파 — 첫째만 맞습니다.
# 순전파의 중간값 H 와 확률 P 를 얻습니다.
H, P = forward(W1)
d2 = (P - Y) / len(X)
right = X.T @ ((d2 @ W2.T) * (1 - H ** 2))
no_slope = X.T @ (d2 @ W2.T)                         # 활성화의 도함수를 빠뜨림
no_mean = X.T @ (((P - Y) @ W2.T) * (1 - H ** 2))    # 표본 수로 나누지 않음

# 수치 기울기는 손실 함수만 있으면 구할 수 있습니다.
num = np.zeros_like(W1)
for i in np.ndindex(W1.shape):
    up, down = W1.copy(), W1.copy()
    up[i] += 1e-5
    down[i] -= 1e-5
    num[i] = (loss(up) - loss(down)) / 2e-5


def relative(g):
    """상대 오차 ‖g − 수치‖ / (‖g‖ + ‖수치‖)"""
    return np.linalg.norm(g - num) / (np.linalg.norm(g) + np.linalg.norm(num))


# 기준은 교시 코드와 같은 1e-7 입니다.
for name, g in [('바른 식', right), ('도함수를 빠뜨림', no_slope), ('평균을 빠뜨림', no_mean)]:
    print('모양 {}  통과 {!s:5}  상대 오차 {:.2f}  {}'.format(
        g.shape, bool(relative(g) < 1e-7), relative(g), name))

print('확인: 세 식의 모양은 모두 같은데 첫 줄만 통과하는지 보세요.')

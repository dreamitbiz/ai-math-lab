# 4부 5교시 — 시작값 · 배치 정규화 · 규제를 숫자로 확인하기
import numpy as np

np.set_printoptions(precision=4, suppress=True)

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
Y = np.eye(2)[[0, 1, 1, 0]]


def train(W1, W2, steps=2000, eta=0.5):
    """4부 4교시의 2층 망(은닉 tanh)을 학습하고 마지막 손실과 W₁ 을 돌려줍니다."""
    b1, b2 = np.zeros(W1.shape[1]), np.zeros(W2.shape[1])
    for _ in range(steps + 1):
        # 순전파
        H = np.tanh(X @ W1 + b1)
        Z = H @ W2 + b2
        e = np.exp(Z - Z.max(axis=1, keepdims=True))
        P = e / e.sum(axis=1, keepdims=True)
        loss = -(Y * np.log(P)).sum(axis=1).mean()
        # 역전파와 갱신 — 기울기를 모두 구한 뒤에 바꿉니다.
        d2 = (P - Y) / len(X)
        d1 = (d2 @ W2.T) * (1 - H ** 2)
        W1, b1 = W1 - eta * X.T @ d1, b1 - eta * d1.sum(axis=0)
        W2, b2 = W2 - eta * H.T @ d2, b2 - eta * d2.sum(axis=0)
    return loss, W1


# ① 대칭 — 은닉 칸이 똑같이 시작하면 끝까지 똑같습니다.
print('[1] 시작값과 대칭')
loss, W1 = train(np.zeros((2, 3)), np.zeros((3, 2)))
print('모두 0 으로 시작 : 손실 {:.4f} (ln 2 = {:.4f})'.format(loss, np.log(2)))
# 은닉 세 칸이 같은 값에서 시작 — W₁ 의 세 열이 같습니다.
loss, W1 = train(np.array([[0.5] * 3, [-0.3] * 3]), np.array([[0.2, -0.4]] * 3))
same = bool(np.allclose(W1[:, 0], W1[:, 1]) and np.allclose(W1[:, 0], W1[:, 2]))
print('같은 값으로 시작 : 은닉 세 칸이 끝까지 같은가', same)
rng = np.random.default_rng(7)
loss, W1 = train(rng.standard_normal((2, 8)), rng.standard_normal((8, 2)))
print('난수로 시작      : 손실이 0.01 보다 작은가', bool(loss < 0.01))

# ② 신호의 크기 — 256칸 층을 10개 지나며 표준편차가 어떻게 변하는지
print('[2] 층을 지나는 신호의 표준편차 (1층 · 5층 · 10층)')
n_in = n_out = 256
xavier = np.sqrt(2 / (n_in + n_out))                 # Var(w) = 2 / (n_in + n_out)
he = np.sqrt(2 / n_in)                               # Var(w) = 2 / n_in
print('Xavier 표준편차 {:.4f}   He 표준편차 {:.4f}'.format(xavier, he))


def signal(scale, act):
    """표준편차 scale 로 채운 층 10개를 지나는 신호의 표준편차"""
    rng = np.random.default_rng(7)
    # 표본 500개, 특징 256개인 입력(표준편차 1)
    A = rng.standard_normal((500, n_in))
    stds = []
    for _ in range(10):
        A = act(A @ (scale * rng.standard_normal((n_in, n_out))))
        stds.append(A.std())
    return [stds[0], stds[4], stds[9]]


def relu(z):
    """max(0, z)"""
    return np.maximum(0.0, z)


# 왼쪽은 tanh, 오른쪽은 ReLU 를 쓴 망입니다.
for label, scale in [('0.01', 0.01), ('1', 1.0), ('Xavier', xavier), ('He', he)]:
    a, r = signal(scale, np.tanh), signal(scale, relu)
    print('{:7s} tanh'.format(label), ' '.join('{:8.1e}'.format(v) for v in a),
          '  ReLU', ' '.join('{:8.1e}'.format(v) for v in r))
print('시그모이드의 가장 큰 기울기를 열 번 곱하면 {:.1e}'.format(0.25 ** 10))

# ③ 배치 정규화 — 특징 하나, 표본 네 개. 분산은 m 으로 나눕니다(ddof=0).
print('[3] 배치 정규화')
v = np.array([1.0, 2.0, 3.0, 6.0])
mu, var = v.mean(), v.var(ddof=0)
v_hat = (v - mu) / np.sqrt(var + 1e-5)               # x̂ = (x − μ) / √(σ² + ε)
print('μ = {:.1f}, σ² = {:.1f}, x̂ ='.format(mu, var), v_hat + 0.0)
# γ 와 β 는 학습으로 정하는 수입니다. 여기서는 직접 넣어 봅니다.
gamma, beta = 2.0, 1.0
print('γ = 2, β = 1 이면 y =', gamma * v_hat + beta)

# ④ L2 규제 — 기울기에 λw 를 더하는 것과 가중치를 먼저 줄이는 것
print('[4] L2 규제')
# w 는 가중치, g 는 손실의 기울기, λ 는 벌점의 세기입니다.
w, g, eta, lam = np.array([2.0, -1.0]), np.array([0.5, 0.5]), 0.1, 0.01
print('w − η(g + λw)   =', w - eta * (g + lam * w))
print('(1 − ηλ)w − ηg =', (1 - eta * lam) * w - eta * g)

# ⑤ 드롭아웃 — 남길 확률 0.8. 남긴 값은 1 / 0.8 배 합니다.
print('[5] 드롭아웃')
rng = np.random.default_rng(7)
keep = 0.8
h = np.ones(100000)
mask = rng.random(h.size) < keep                     # True 인 칸만 남깁니다
print('그대로 끄면 평균   {:.2f}'.format((h * mask).mean()))
print('1/0.8 배 하면 평균 {:.2f}'.format((h * mask / keep).mean()))

print('확인: 0 으로 시작한 손실이 ln 2 그대로인지, 10층까지 신호가 살아남은 줄이 어느 것인지 보세요.')

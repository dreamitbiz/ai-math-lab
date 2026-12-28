# 4부 4교시 — 2층 신경망을 넘파이로 만들어 XOR 풀기
import numpy as np

np.set_printoptions(precision=4, suppress=True)

# XOR 네 점 — 행이 표본, 열이 특징
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
labels = np.array([0, 1, 1, 0])
Y = np.eye(2)[labels]                                # 원핫 (4, 2)


def init(n_in, n_hidden, n_out, seed):
    """가중치는 난수로, 편향은 0 으로 시작합니다."""
    rng = np.random.default_rng(seed)
    return {'W1': rng.standard_normal((n_in, n_hidden)), 'b1': np.zeros(n_hidden),
            'W2': rng.standard_normal((n_hidden, n_out)), 'b2': np.zeros(n_out)}


def forward(net, X):
    """순전파: H = tanh(X W₁ + b₁), Z = H W₂ + b₂, P = softmax(Z)"""
    # 활성화가 두 층 사이에 있어 한 층으로 합쳐지지 않습니다.
    H = np.tanh(X @ net['W1'] + net['b1'])
    Z = H @ net['W2'] + net['b2']
    e = np.exp(Z - Z.max(axis=1, keepdims=True))
    return H, Z, e / e.sum(axis=1, keepdims=True)


def loss_of(net, X, Y):
    """L = 평균( −Σ y log p )"""
    P = forward(net, X)[2]
    return -(Y * np.log(P)).sum(axis=1).mean()


def backward(net, X, Y):
    """역전파: 뒤에서부터 네 매개변수의 기울기를 구합니다."""
    # 앞으로 한 번 계산해 중간값을 얻습니다.
    H, Z, P = forward(net, X)
    d2 = (P - Y) / len(X)                            # ∂L/∂Z           (n, 출력)
    d1 = (d2 @ net['W2'].T) * (1 - H ** 2)           # ∂L/∂(X W₁ + b₁) (n, 은닉)
    return {'W1': X.T @ d1, 'b1': d1.sum(axis=0),
            'W2': H.T @ d2, 'b2': d2.sum(axis=0)}


def grad_check(net, X, Y, h=1e-5):
    """매개변수마다 역전파의 기울기와 수치 기울기의 상대 오차를 구합니다."""
    # 비교할 답 — 역전파로 구한 기울기
    grads = backward(net, X, Y)
    result = {}
    for name, value in net.items():
        num = np.zeros_like(value)
        for i in np.ndindex(value.shape):
            keep = value[i]
            value[i] = keep + h
            up = loss_of(net, X, Y)
            value[i] = keep - h
            down = loss_of(net, X, Y)
            value[i] = keep                          # 원래 값으로 되돌리기
            num[i] = (up - down) / (2 * h)
        # ‖역전파 − 수치‖ / (‖역전파‖ + ‖수치‖)
        size = np.linalg.norm(grads[name]) + np.linalg.norm(num)
        result[name] = np.linalg.norm(grads[name] - num) / size
    return result


# ① 모양 따라가기 — 은닉 3칸짜리로 봅니다.
print('[1] 모양')
net = init(2, 3, 2, seed=7)
# 첫째 수(표본 수)는 그대로이고 둘째 수만 바뀝니다.
H, Z, P = forward(net, X)
print('X', X.shape, '→ H', H.shape, '→ Z', Z.shape, '→ P', P.shape)
grads = backward(net, X, Y)
for name in net:
    print(name, '매개변수', net[name].shape, ' 기울기', grads[name].shape)

# ② 기울기 검사 — 학습하기 전에 식이 맞는지 확인합니다.
print('[2] 기울기 검사')
for name, error in grad_check(net, X, Y).items():
    print(name, '상대 오차가 1e-7 보다 작은가:', bool(error < 1e-7))

# ③ 학습 — 순전파 · 손실 · 역전파 · 갱신을 되풀이합니다.
print('[3] 학습')
# 은닉 칸을 8개로 늘려 새로 시작합니다.
net = init(2, 8, 2, seed=7)
eta = 0.5
history = [loss_of(net, X, Y)]
for t in range(1, 2001):
    grads = backward(net, X, Y)
    for name in net:
        net[name] = net[name] - eta * grads[name]    # w ← w − η · ∂L/∂w
    history.append(loss_of(net, X, Y))
for t in [0, 10, 100, 500, 2000]:
    print('걸음 {:4d}  손실 {:.3f}'.format(t, history[t]))
# 확률이 가장 큰 갈래의 번호가 예측입니다.
P = forward(net, X)[2]
print('예측 =', P.argmax(axis=1), ' 정답 =', labels)
print('정답에 준 확률이 모두 0.99 를 넘는가:', bool((P[np.arange(4), labels] > 0.99).all()))
print('기준: 반반으로 찍을 때의 손실 ln 2 = {:.4f}'.format(np.log(2)))

# ④ 다른 씨앗으로도 풀리는지 확인합니다.
print('[4] 씨앗 다섯 가지')
for seed in range(5):
    other = init(2, 8, 2, seed)
    for t in range(2000):
        grads = backward(other, X, Y)
        for name in other:
            other[name] = other[name] - eta * grads[name]
    # 출발점이 달라도 같은 답에 이르는지 봅니다.
    print('씨앗', seed, '예측', forward(other, X)[2].argmax(axis=1))

# ⑤ 그림 — 손실 곡선
import matplotlib.pyplot as plt

# 손실이 1000배 가까이 줄어드므로 세로축을 로그 눈금으로 그립니다.
fig, ax = plt.subplots(figsize=(5, 3.2), layout='constrained')
ax.plot(history)
ax.axhline(np.log(2), color='gray', ls='--', label='ln 2')
ax.set_yscale('log')
ax.set_xlabel('step')
ax.set_ylabel('loss')
ax.legend()
plt.show()

print('확인: 기울기 검사 네 줄이 모두 True 이고, 예측이 정답 [0 1 1 0] 과 같은지 보세요.')

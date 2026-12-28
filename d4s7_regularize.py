# 확장 — 같은 자료에 L2 규제를 걸고, 한 층짜리 망과도 비교하기
import numpy as np

# 교시 코드와 같은 자료 · 같은 나누기
rng = np.random.default_rng(7)
X = np.vstack([rng.normal([0.0, 0.0], 1.0, (40, 2)), rng.normal([2.0, 1.5], 1.0, (40, 2))])
labels = np.repeat([0, 1], 40)
order = rng.permutation(80)
# 56개로 배우고 24개로 확인합니다. 표준화는 학습 자료 기준입니다.
tr, va = order[:56], order[56:]
X = (X - X[tr].mean(axis=0)) / X[tr].std(axis=0, ddof=0)
Y = np.eye(2)[labels]


def softmax(Z):
    """행마다 확률로"""
    e = np.exp(Z - Z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def report(name, predict):
    """학습 · 검증의 손실과 정확도를 한 줄로"""
    row = []
    # 학습과 검증을 같은 방법으로 평가합니다.
    for part in (tr, va):
        P = predict(X[part])
        row.append(-(Y[part] * np.log(P)).sum(axis=1).mean())
        row.append((P.argmax(axis=1) == labels[part]).mean())
    print('학습 손실 {:.2f} · 정확도 {:.2f}   검증 손실 {:.2f} · 정확도 {:.2f}   {}'.format(*row, name))


def two_layer(lam, steps=10000, eta=0.5):
    """은닉 16칸. 손실에 (λ/2)‖W‖² 를 더하면 기울기에 λW 가 더해집니다(편향은 뺍니다)."""
    r = np.random.default_rng(7)
    # Xavier 초기화: n_in + n_out = 2 + 16 = 18
    W1, b1 = np.sqrt(2 / 18) * r.standard_normal((2, 16)), np.zeros(16)
    W2, b2 = np.sqrt(2 / 18) * r.standard_normal((16, 2)), np.zeros(2)
    for _ in range(steps):
        H = np.tanh(X[tr] @ W1 + b1)
        d2 = (softmax(H @ W2 + b2) - Y[tr]) / len(tr)
        d1 = (d2 @ W2.T) * (1 - H ** 2)
        W1, b1 = W1 - eta * (X[tr].T @ d1 + lam * W1), b1 - eta * d1.sum(axis=0)
        W2, b2 = W2 - eta * (H.T @ d2 + lam * W2), b2 - eta * d2.sum(axis=0)
    return lambda A: softmax(np.tanh(A @ W1 + b1) @ W2 + b2)


# ① 규제의 세기 λ 를 바꿔 봅니다.
for lam in [0.0, 0.01, 0.1]:
    report('두 층, λ = ' + str(lam), two_layer(lam))

# ② 은닉층이 없는 망 — 결정 경계가 직선 하나입니다.
# 한 층이면 0 에서 시작해도 됩니다. 은닉 칸이 없어 대칭 문제가 없습니다.
W, b = np.zeros((2, 2)), np.zeros(2)
for _ in range(2000):
    d = (softmax(X[tr] @ W + b) - Y[tr]) / len(tr)
    W, b = W - 0.5 * X[tr].T @ d, b - 0.5 * d.sum(axis=0)
report('한 층(직선 경계)', lambda A: softmax(A @ W + b))

print('확인: λ 를 키우면 학습 손실은 커지는데 검증 손실은 어떻게 되는지 보세요.')

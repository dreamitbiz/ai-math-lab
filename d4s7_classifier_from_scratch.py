# 4부 7교시 — 자료 만들기에서 손실 곡선까지, 작은 분류기를 처음부터
import numpy as np

np.set_printoptions(precision=4, suppress=True)

# ① 자료 — 지어낸 두 무리, 무리마다 40개. 일부러 조금 겹치게 만듭니다.
rng = np.random.default_rng(7)
group0 = rng.normal([0.0, 0.0], 1.0, (40, 2))
group1 = rng.normal([2.0, 1.5], 1.0, (40, 2))
# 두 무리를 위아래로 쌓고 0 과 1 로 정답을 붙입니다.
X = np.vstack([group0, group1])
labels = np.repeat([0, 1], 40)

# ② 나누기 — 섞은 뒤 학습 56개, 검증 24개
order = rng.permutation(80)
tr, va = order[:56], order[56:]
# 표준화의 평균과 표준편차는 학습 자료에서만 구합니다.
mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0, ddof=0)
X = (X - mu) / sd
Y = np.eye(2)[labels]                                # 원핫
print('[1] 자료')
# bincount 는 번호 0, 1 이 몇 번씩 나왔는지 센다
print('학습', X[tr].shape, ' 검증', X[va].shape, ' 갈래마다', np.bincount(labels))


def init(n_in, n_hidden, n_out, seed=7):
    """tanh 층이므로 Xavier 초기화: Var(w) = 2 / (n_in + n_out)"""
    r = np.random.default_rng(seed)
    return [np.sqrt(2 / (n_in + n_hidden)) * r.standard_normal((n_in, n_hidden)), np.zeros(n_hidden),
            np.sqrt(2 / (n_hidden + n_out)) * r.standard_normal((n_hidden, n_out)), np.zeros(n_out)]


def forward(net, X):
    """순전파 — 은닉값 H 와 확률 P"""
    # H = tanh(X W₁ + b₁), Z = H W₂ + b₂, P = softmax(Z)
    W1, b1, W2, b2 = net
    H = np.tanh(X @ W1 + b1)
    Z = H @ W2 + b2
    e = np.exp(Z - Z.max(axis=1, keepdims=True))
    return H, e / e.sum(axis=1, keepdims=True)


def loss_of(net, X, Y):
    """교차 엔트로피 손실의 평균"""
    return -(Y * np.log(forward(net, X)[1])).sum(axis=1).mean()


def backward(net, X, Y):
    """역전파 — 기울기를 net 과 같은 순서로"""
    # d₂ = (P − Y) / n 에서 출발해 뒤로 갑니다.
    H, P = forward(net, X)
    d2 = (P - Y) / len(X)
    d1 = (d2 @ net[2].T) * (1 - H ** 2)
    return [X.T @ d1, d1.sum(axis=0), H.T @ d2, d2.sum(axis=0)]


def accuracy(net, X, labels):
    """맞힌 비율"""
    return (forward(net, X)[1].argmax(axis=1) == labels).mean()


# ③ 기울기 검사 — 학습하기 전에 한 번
# 은닉 16칸 — 자료보다 숫자가 많은, 외울 힘이 넉넉한 망입니다.
net = init(2, 16, 2)
grads = backward(net, X[tr], Y[tr])
gap = 0.0
for value, g in zip(net, grads):
    for i in np.ndindex(value.shape):
        keep = value[i]
        value[i] = keep + 1e-5
        up = loss_of(net, X[tr], Y[tr])
        value[i] = keep - 1e-5
        down = loss_of(net, X[tr], Y[tr])
        value[i] = keep
        gap = max(gap, abs((up - down) / 2e-5 - g[i]))
print('[2] 기울기 검사')
print('매개변수 {}개, 수치 미분과의 최대 차이 {:.6f}'.format(sum(v.size for v in net), gap))

# ④ 학습 — 학습 자료로만 갱신하고, 검증 손실은 적어 두기만 합니다.
eta, steps, patience = 0.5, 10000, 100
curve = []                                           # (학습 손실, 검증 손실)
best_loss, best_t, best_net, stop_t = np.inf, 0, net, None
for t in range(steps + 1):
    curve.append((loss_of(net, X[tr], Y[tr]), loss_of(net, X[va], Y[va])))
    if curve[-1][1] < best_loss:                     # 검증 손실이 가장 작은 때의 망을 간직
        best_loss, best_t, best_net = curve[-1][1], t, net
    if stop_t is None and t - best_t >= patience:    # 100걸음 동안 더 줄지 않으면
        stop_t = t                                   # 여기서 멈추면 됩니다(비교하려고 계속 갑니다)
        stopped = best_net
    grads = backward(net, X[tr], Y[tr])
    net = [v - eta * g for v, g in zip(net, grads)]  # w ← w − η · ∂L/∂w
# (걸음 수, 2) 모양의 표로 바꿔 세로로 읽습니다.
curve = np.array(curve)

print('[3] 손실 곡선')
for t in [0, 10, 100, 1000, 10000]:
    print('걸음 {:5d}  학습 손실 {:.2f}  검증 손실 {:.2f}'.format(t, *curve[t]))
print('멈추라는 신호가 나온 걸음', stop_t)

# ⑤ 두 망의 비교
print('[4] 일찍 멈춘 망과 끝까지 간 망')
# 정확도 · 검증 손실 · 매개변수의 크기를 나란히 놓습니다.
for name, m in [('일찍 멈춘 망', stopped), ('끝까지 간 망', net)]:
    size = np.sqrt(sum((v ** 2).sum() for v in m))   # 매개변수 전체의 L2 노름
    print('{} : 정확도 학습 {:.2f} · 검증 {:.2f}   검증 손실 {:.2f}   매개변수의 크기 {:.1f}'.format(
        name, accuracy(m, X[tr], labels[tr]), accuracy(m, X[va], labels[va]), loss_of(m, X[va], Y[va]), size))

# ⑥ 그림 — 두 손실 곡선
import matplotlib.pyplot as plt

# 걸음 수의 범위가 넓어 가로축은 로그에 가까운 눈금을 씁니다.
fig, ax = plt.subplots(figsize=(5, 3.2), layout='constrained')
ax.plot(curve[:, 0], label='train')
ax.plot(curve[:, 1], label='validation')
ax.axvline(stop_t, color='gray', ls='--', label='stop here')
ax.set_xscale('symlog')
ax.set_xlabel('step')
ax.set_ylabel('loss')
ax.legend()
plt.show()

print('확인: 학습 손실은 끝까지 줄어드는데 검증 손실은 다시 커지는지 보세요.')

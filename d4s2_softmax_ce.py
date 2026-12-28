# 4부 2교시 — 로짓을 확률로 바꾸고, 손실과 기울기 p − y 를 확인하기
import numpy as np

np.set_printoptions(precision=4, suppress=True)


def softmax(z):
    """pᵢ = exp(zᵢ) / Σⱼ exp(zⱼ). 행마다 따로 계산합니다."""
    z = z - z.max(axis=-1, keepdims=True)            # 가장 큰 값을 0 으로 — 넘침 막기
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def log_softmax(z):
    """log pᵢ = zᵢ − log Σⱼ exp(zⱼ). 확률을 거치지 않고 바로 구합니다."""
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def cross_entropy(Z, Y):
    """L = 평균( −Σ y log p ). Y 는 원핫입니다."""
    return -(Y * log_softmax(Z)).sum(axis=-1).mean()


def numeric_grad(f, Z, h=1e-5):
    """원소를 하나씩 조금 움직여 보는 중심차분"""
    G = np.zeros_like(Z)
    for i in np.ndindex(Z.shape):                    # 배열의 모든 칸 번호를 (행, 열) 꼴로 하나씩
        up, down = Z.copy(), Z.copy()
        up[i] += h
        down[i] -= h
        G[i] = (f(up) - f(down)) / (2 * h)
    return G


# ① 로짓 → 확률
print('[1] 소프트맥스')
z = np.array([2.0, 1.0, 0.1])
# 먼저 지수를 취해 모두 양수로 만들고, 합으로 나눕니다.
e = np.exp(z)
print('exp(z) =', e, ' 합 {:.4f}'.format(e.sum()))
p = softmax(z)
print('p      =', p, ' 합 {:.4f}'.format(p.sum()))

# ② 모두에 같은 수를 더하면 그대로, 곱하면 달라집니다.
print('[2] 더하기와 곱하기')
# 2배는 온도 0.5 로, 0.5배는 온도 2 로 나눈 것과 같습니다.
print('z + 100 :', softmax(z + 100))
print('z × 2   :', softmax(z * 2))
print('z × 0.5 :', softmax(z * 0.5))

# ③ 큰 로짓 — 그대로 지수를 취하면 넘칩니다. 값 대신 넘쳤는지만 찍습니다.
print('[3] 넘침')
big = np.array([1000.0, 1001.0, 1002.0])
with np.errstate(over='ignore'):                     # 넘침 경고를 잠시 끕니다
    print('exp 가 넘쳤는가 :', np.isinf(np.exp(big)))
print('최댓값을 뺀 뒤  :', softmax(big))
print('(0, 1, 2) 의 답 :', softmax(np.array([0.0, 1.0, 2.0])))

# ④ 손실 — 정답 자리의 −log p
print('[4] 교차 엔트로피 손실')
print('예측 (0.2, 0.7, 0.1), 정답 둘째 : {:.4f}'.format(-np.log(0.7)))
y = np.array([1.0, 0.0, 0.0])                        # 원핫 — 정답은 첫째 갈래
print('로짓 (2, 1, 0.1), 정답 첫째     : {:.4f}'.format(-np.log(p[0])))
print('로짓에서 바로 구한 손실         : {:.4f}'.format(cross_entropy(z, y)))
for k in (1, 2):
    print('정답이 {}번째였다면              : {:.4f}'.format(k + 1, -np.log(p[k])))
print('고르게 찍을 때: ln 2 = {:.4f}, ln 3 = {:.4f}, ln 10 = {:.4f}'.format(*np.log([2, 3, 10])))

# ⑤ 기울기 — ∂L/∂z = p − y
print('[5] 기울기 p − y')
# 정답 자리에서만 1 을 뺍니다.
grad = p - y
num = numeric_grad(lambda v: cross_entropy(v, y), z)
print('p − y     =', grad, ' 합 {:.4f}'.format(abs(grad.sum())))
print('수치 미분 =', num)
print('최대 차이 {:.6f}'.format(np.abs(grad - num).max()))
# 야코비안 diag(p) − p pᵀ 를 거쳐도 같은 답입니다.
J = np.diag(p) - np.outer(p, p)
print('야코비안을 거친 값 =', J @ (-y / p))

# ⑥ 표본 여러 개 — 손실은 평균, 기울기는 (P − Y) / n
print('[6] 배치')
# 행이 표본, 열이 갈래입니다. 셋째 표본은 로짓이 모두 같습니다.
Z = np.array([[2.0, 1.0, 0.1], [0.5, 2.5, 0.0], [1.0, 1.0, 1.0]])
labels = np.array([0, 1, 2])
Y = np.eye(3)[labels]                                # 번호 → 원핫
# 행마다 합이 1 인 확률표가 됩니다.
P = softmax(Z)
print('P')
print(P)
# 행 번호와 정답 번호를 짝지어 정답 자리의 확률만 꺼냅니다.
print('표본마다의 손실 =', -np.log(P[np.arange(3), labels]))
print('평균 손실 = {:.4f}'.format(cross_entropy(Z, Y)))
G = (P - Y) / len(Z)
print('(P − Y) / n')
print(G)
num = numeric_grad(lambda v: cross_entropy(v, Y), Z)
print('수치 미분과의 최대 차이 {:.6f}'.format(np.abs(G - num).max()))

# ⑦ 갈래가 둘이면 시그모이드와 같습니다. σ(z) = softmax(z, 0) 의 첫째
print('[7] 시그모이드와의 관계')
print('σ(1.3) = {:.4f}   softmax(1.3, 0) ='.format(1 / (1 + np.exp(-1.3))), softmax(np.array([1.3, 0.0])))

print('확인: p − y 와 수치 미분의 두 줄이 같은지, 기울기의 합이 0 인지 보세요.')

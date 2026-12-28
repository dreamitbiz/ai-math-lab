# 4부 3교시 — 계산 그래프를 앞으로 한 번, 뒤로 한 번
import numpy as np

np.set_printoptions(precision=4, suppress=True)


def slope(f, v, h=1e-5):
    """숫자 하나를 움직여 보는 중심차분 — 검산용"""
    return (f(v + h) - f(v - h)) / (2 * h)


def sigmoid(z):
    """σ(z) = 1 / (1 + e⁻ᶻ)"""
    return 1 / (1 + np.exp(-z))


# ① 가장 작은 그래프: L = (w x + b − t)²
print('[1] L = (wx + b - t)²')
# 손으로 따라 할 수 있는 작은 정수입니다.
w, x, b, t = 2.0, 3.0, 1.0, 5.0
# 앞으로 — 중간값을 모두 남겨 둡니다.
m = w * x            # 곱하기 마디
z = m + b            # 더하기 마디
e = z - t            # 빼기 마디
L = e ** 2           # 제곱 마디
print('앞으로: wx = {:.0f}, +b = {:.0f}, -t = {:.0f}, 제곱 = {:.0f}'.format(m, z, e, L))
# 뒤로 — (뒤에서 온 기울기) × (이 마디의 기울기)
dL = 1.0             # 출발은 언제나 1
de = dL * 2 * e      # 제곱: 2e 를 곱합니다
dz = de * 1.0        # 빼기: 그대로 전달
dm = dz * 1.0        # 더하기: 그대로 전달
db = dz * 1.0
dw = dm * x          # 곱하기: 상대편 값을 곱합니다
dx = dm * w
print('뒤로  : dL/de = {:.0f}, dL/db = {:.0f}, dL/dw = {:.0f}, dL/dx = {:.0f}'.format(de, db, dw, dx))
# 숫자 하나만 움직여 본 값과 같은지 봅니다.
print('수치 미분 dL/dw = {:.4f}, dL/db = {:.4f}'.format(
    slope(lambda v: (v * x + b - t) ** 2, w), slope(lambda v: (w * x + v - t) ** 2, b)))

# ② 갈라진 값 — 돌아온 기울기를 더합니다. f = x · x + x
print('[2] 갈라지는 자리')
x = 3.0
from_left, from_right, from_plus = x, x, 1.0         # 세 갈래로 돌아온 기울기
print('세 갈래의 합 {:.0f}, 수치 미분 {:.4f}'.format(
    from_left + from_right + from_plus, slope(lambda v: v * v + v, x)))

# ③ 2부 2교시의 뉴런 하나: 입력 2, 정답 1, w = 0.5, b = −1
print('[3] 뉴런 하나')
x, w, b = 2.0, 0.5, -1.0
a = sigmoid(w * x + b)                               # 앞으로
# 손실 (a − y)² 의 도함수에서 출발해 뒤로 갑니다.
d_a = 2 * (a - 1.0)                                  # ∂L/∂a
d_z = d_a * a * (1 - a)                              # 활성화 마디: σ′ = σ(1 − σ)
print('a = {:.2f}, L = {:.2f}, dL/dw = {:.2f}, dL/db = {:.2f}'.format(a, (a - 1) ** 2, d_z * x, d_z))

# ④ 그 뒤에 뉴런을 하나 더 잇기: h = σ(w₁x + b₁), ŷ = w₂h + b₂, L = (ŷ − t)²
print('[4] 뉴런 두 개')
t = 2.0
theta = np.array([0.5, -1.0, 4.0, 1.0])              # w₁, b₁, w₂, b₂


def forward(theta):
    """앞으로 계산하며 중간값까지 돌려줍니다."""
    w1, b1, w2, b2 = theta
    h = sigmoid(w1 * x + b1)
    y_hat = w2 * h + b2
    return h, y_hat, (y_hat - t) ** 2


# 앞으로 한 번 — 중간값 h 와 ŷ 를 받아 둡니다.
h, y_hat, L = forward(theta)
print('앞으로: h = {:.2f}, ŷ = {:.2f}, L = {:.2f}'.format(h, y_hat, L))
d_y = 2 * (y_hat - t)            # ∂L/∂ŷ
d_w2, d_b2 = d_y * h, d_y        # 곱하기 마디는 상대편 값 h, 더하기 마디는 그대로
d_h = d_y * theta[2]             # 곱하기 마디: 상대편 값 w₂
d_z = d_h * h * (1 - h)          # 활성화 마디
d_w1, d_b1 = d_z * x, d_z
print('뒤로  : ∂L/∂ŷ = {:.0f}, ∂L/∂h = {:.0f}, ∂L/∂z = {:.0f}'.format(d_y, d_h, d_z))
# 뒤에서부터 구한 네 기울기를 theta 와 같은 순서로 모읍니다.
hand = np.array([d_w1, d_b1, d_w2, d_b2])
num = np.zeros(4)
for i in range(4):               # 수치 미분은 매개변수마다 앞으로 두 번씩 계산합니다
    move = np.zeros(4)
    move[i] = 1e-5
    num[i] = (forward(theta + move)[2] - forward(theta - move)[2]) / 2e-5
print('[w₁, b₁, w₂, b₂] 의 기울기 =', hand)
print('수치 미분과의 최대 차이 {:.6f}'.format(np.abs(hand - num).max()))
# 한 걸음 내려가 봅니다. w ← w − η · ∂L/∂w
print('η = 0.01 로 한 걸음: 손실 {:.4f} → {:.4f}'.format(L, forward(theta - 0.01 * hand)[2]))

# ⑤ 행렬 마디: Z = X W + b, L = ΣZ. 뒤에서 온 기울기 G 는 모두 1 입니다.
print('[5] 행렬 마디')
X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])   # 표본 3개, 특징 2개
W = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])     # 입력 2, 출력 3
bias = np.zeros(3)
# 표본 3개를 한꺼번에 앞으로 보냅니다.
Z = X @ W + bias
G = np.ones_like(Z)              # ∂L/∂Z
dW = X.T @ G                     # ∂L/∂W = Xᵀ G
dbias = G.sum(axis=0)            # ∂L/∂b = G 를 표본 쪽으로 합
dX = G @ W.T                     # ∂L/∂X = G Wᵀ
# 기울기의 모양이 매개변수의 모양과 같은지 확인합니다.
print('모양: X', X.shape, ' W', W.shape, ' G', G.shape)
print('Xᵀ G', dW.shape)
print(dW)
print('∂L/∂b =', dbias)
print('G Wᵀ', dX.shape)
print(dX)
# W 의 원소마다 수치 미분을 구해 비교합니다.
num = np.zeros_like(W)
for i in np.ndindex(W.shape):
    up, down = W.copy(), W.copy()
    up[i] += 1e-5
    down[i] -= 1e-5
    num[i] = ((X @ up + bias).sum() - (X @ down + bias).sum()) / 2e-5
print('수치 미분과의 최대 차이 {:.6f}'.format(np.abs(dW - num).max()))

print('확인: 손으로 구한 기울기와 수치 미분의 차이가 모두 0.000000 인지 보세요.')

# 4부 1교시 — 뉴런 하나로 할 수 있는 일과 할 수 없는 일
# 음료의 맛 점수와 손님의 취향 점수는 학습용으로 지어낸 것입니다.
import numpy as np

np.set_printoptions(precision=4, suppress=True)

# (가) 음료의 맛 벡터 — [단맛, 쓴맛, 신맛, 우유] 0 ~ 9
DRINKS = {'아메리카노': [1, 8, 3, 0], '카페라테': [3, 5, 1, 7], '바닐라라테': [7, 4, 1, 7],
          '레몬에이드': [6, 0, 8, 0], '초코라테': [9, 2, 0, 6]}


# 활성화 함수 — 점수 z 를 받아 뉴런의 출력으로 바꿉니다. (tanh 는 np.tanh 를 씁니다)
def step(z):
    """계단: z > 0 이면 1, 아니면 0"""
    return np.where(z > 0, 1, 0)


def sigmoid(z):
    """σ(z) = 1 / (1 + e⁻ᶻ)"""
    return 1.0 / (1.0 + np.exp(-z))


def relu(z):
    """ReLU(z) = max(0, z)"""
    return np.maximum(0.0, z)


# ① 뉴런 하나 — 내적 + 편향 + 활성화. 1부 4교시의 첫째 손님 취향을 그대로 씁니다.
print('[1] 뉴런 하나')
w = np.array([1.0, -1.0, 0.0, 0.5])
b = 1.0
for name, taste in DRINKS.items():
    z = np.array(taste, dtype=float) @ w + b         # z = w · x + b
    print('z = {:5.1f}  계단 {}  시그모이드 {:.4f}  {}'.format(z, step(z), sigmoid(z), name))

# ② AND 와 OR — 가중치는 같고 편향만 다릅니다.
print('[2] AND 와 OR')
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
w = np.array([1.0, 1.0])
print('AND (b = -1.5) :', step(X @ w - 1.5))
print('OR  (b = -0.5) :', step(X @ w - 0.5))

# ③ XOR — w₁, w₂, b 를 -2 ~ 2 에서 0.1 간격으로 모두 시험합니다.
print('[3] 뉴런 하나로 XOR')
y_xor = np.array([0, 1, 1, 0])
grid = np.linspace(-2, 2, 41)
# 세 배열을 겹치면 (w₁, w₂, b) 의 모든 짝이 한 자리씩 놓입니다.
W1, W2, B = np.meshgrid(grid, grid, grid)            # 가능한 조합 전부
right = np.zeros(W1.shape)
for (x1, x2), y in zip(X, y_xor):
    right += (W1 * x1 + W2 * x2 + B > 0) == (y == 1)  # 맞힌 문제에 1 을 더합니다
print('시험한 조합 {}개, 가장 많이 맞힌 수 {:.0f} / 4'.format(W1.size, right.max()))

# ④ 뉴런 세 개로 XOR — OR 와 NAND 를 구한 뒤 둘을 AND 로 묶습니다.
print('[4] 두 층으로 XOR')
h1 = step(X @ np.array([1.0, 1.0]) - 0.5)            # OR
h2 = step(X @ np.array([-1.0, -1.0]) + 1.5)          # NAND = AND 의 반대
H = np.column_stack([h1, h2])
print('은닉층 (OR, NAND)')
print(H)
print('출력 =', step(H @ np.array([1.0, 1.0]) - 1.5), ' 정답 =', y_xor)

# ⑤ 활성화가 없으면 두 층은 한 층과 같습니다. (x W₁) W₂ = x (W₁ W₂)
print('[5] 활성화를 뺀 두 층')
A1 = np.array([[1.0, 2.0], [3.0, -1.0]])
A2 = np.array([[2.0], [1.0]])
# 두 줄의 답이 같으면, 두 층을 한 층으로 합칠 수 있다는 뜻입니다.
print('두 층 :', ((X @ A1) @ A2).ravel())
print('한 층 :', (X @ (A1 @ A2)).ravel(), ' 합친 가중치', (A1 @ A2).ravel())

# ⑥ 활성화 함수의 값과 도함수
print('[6] 값과 도함수')
z = np.array([-2.0, 0.0, 2.0])
s = sigmoid(z)
ds = s * (1 - s)                                     # σ′ = σ(1 − σ)
dt = 1 - np.tanh(z) ** 2                             # tanh′ = 1 − tanh²
dr = np.where(z > 0, 1.0, 0.0)                       # ReLU′ : 0 에서는 0 으로 약속
print('z      ', z)
print('σ      ', s)
print('σ′     ', ds)
print('tanh   ', np.tanh(z))
print('tanh′  ', dt)
print('ReLU   ', relu(z))
print('ReLU′  ', dr)
# 수치 미분으로 검산합니다(중심차분). ReLU 는 꺾인 0 을 빼고 비교합니다.
# z 를 양쪽으로 움직여 보는 폭입니다.
h = 1e-5
gap = max(np.abs((sigmoid(z + h) - sigmoid(z - h)) / (2 * h) - ds).max(),
          np.abs((np.tanh(z + h) - np.tanh(z - h)) / (2 * h) - dt).max(),
          np.abs((relu(z + h) - relu(z - h)) / (2 * h) - dr)[[0, 2]].max())
print('수치 미분과의 최대 차이 {:.6f}'.format(gap))
print('ReLU 의 0 에서 중심차분 {:.4f}'.format((relu(h) - relu(-h)) / (2 * h)))

# ⑦ 그림 — 네 점과 AND · OR 의 결정 경계
import matplotlib.pyplot as plt

# x₂ = 0.5 − x₁ 처럼 x₂ 에 대해 풀면 직선을 그릴 수 있습니다.
fig, ax = plt.subplots(figsize=(4.4, 4), layout='constrained')
ax.scatter(X[:, 0], X[:, 1], c=y_xor, cmap='coolwarm', s=90, zorder=3)
line = np.array([-0.5, 2.0])
ax.plot(line, 0.5 - line, label='OR boundary')       # x₁ + x₂ = 0.5
ax.plot(line, 1.5 - line, label='AND boundary')      # x₁ + x₂ = 1.5
ax.set_xlim(-0.5, 1.8)
ax.set_ylim(-0.5, 1.8)
ax.set_xlabel('x1')
ax.set_ylabel('x2')
ax.set_title('XOR points: one line is not enough')
ax.legend()
plt.show()

print('확인: 뉴런 하나의 XOR 은 3 / 4 에서 멈추고, 두 층의 출력은 정답과 같은지 보세요.')

# 4부 6교시 — 합성곱과 어텐션을 내적과 행렬곱으로 풀어 보기
# 음료의 맛 점수는 학습용으로 지어낸 것입니다.
import numpy as np

np.set_printoptions(precision=4, suppress=True)


def softmax(z):
    """행마다 확률로 — 가장 큰 값을 빼고 지수를 취합니다."""
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


# ① 출력 크기 — o = ⌊(i + 2p − k) / s⌋ + 1
print('[1] 합성곱의 출력 크기')
for i, k, p, s in [(5, 3, 0, 1), (5, 3, 1, 1), (28, 5, 0, 1), (32, 3, 1, 2), (6, 3, 0, 2)]:
    print('입력 {:2d}  커널 {}  덧대기 {}  보폭 {}  →  {}'.format(i, k, p, s, (i + 2 * p - k) // s + 1))

# ② 세로 경계 찾기 — 창을 옮기며 내적합니다.
print('[2] 세로 경계 커널')
# 0 은 어두운 칸, 1 은 밝은 칸입니다.
image = np.zeros((5, 5))
image[:, 3:] = 1.0                                   # 오른쪽 두 열만 밝습니다
kernel = np.array([[-1.0, 0.0, 1.0]] * 3)
out = np.zeros((3, 3))
for r in range(3):
    for c in range(3):
        window = image[r:r + 3, c:c + 3]             # 3×3 창
        out[r, c] = np.sum(window * kernel)          # 같은 자리끼리 곱해 더하기 = 내적
print(out)

# ③ 합성곱은 행렬곱이기도 합니다. 같은 수가 자리를 옮겨 되풀이됩니다.
print('[3] 행렬로 쓴 1차원 합성곱')
x = np.array([1.0, 2.0, 3.0, 4.0])
C = np.array([[1.0, 0.0, -1.0, 0.0],
              [0.0, 1.0, 0.0, -1.0]])
print('C x =', C @ x)
# np.convolve 는 커널을 뒤집습니다. 딥러닝의 합성곱은 뒤집지 않는 np.correlate 쪽입니다.
print('np.correlate :', np.correlate(x, [1.0, 0.0, -1.0], 'valid'))
print('np.convolve  :', np.convolve(x, [1.0, 0.0, -1.0], 'valid'))
print('3채널 → 16채널, 3×3 커널의 매개변수', 16 * (3 * 3 * 3 + 1))

# ④ 어텐션 — softmax(Q Kᵀ / √d_k) V. 맛 벡터의 길이를 1 로 맞춰 Q 와 K 로 씁니다.
print('[4] 맛 벡터의 작은 어텐션')
DRINKS = {'아메리카노': [1, 8, 3, 0], '카페라테': [3, 5, 1, 7], '바닐라라테': [7, 4, 1, 7],
          '레몬에이드': [6, 0, 8, 0], '초코라테': [9, 2, 0, 6]}
names = list(DRINKS)
V = np.array(list(DRINKS.values()), dtype=float)
U = V / np.linalg.norm(V, axis=1, keepdims=True)     # 행마다 길이 1


def attention(Q, K, V, mask=None):
    """가중치 (n, m) 과 출력 (n, d_v) 를 돌려줍니다."""
    S = Q @ K.T / np.sqrt(K.shape[1])                # 점수: 내적을 √d_k 로 나눔
    if mask is not None:
        S = np.where(mask, S, -np.inf)               # 못 보는 자리는 −∞ → 가중치 0
    A = softmax(S)                                   # 행마다 합이 1
    return A, A @ V                                  # 가중합


# 길이가 1 이므로 Q Kᵀ 의 원소가 곧 코사인 유사도입니다.
A, mixed = attention(U, U, V)
print('모양: Q', U.shape, ' K', U.shape, ' V', V.shape, ' → A', A.shape, ' 출력', mixed.shape)
row = names.index('카페라테')
for name, cos, weight in zip(names, U[row] @ U.T, A[row]):
    print('코사인 {:.4f}  가중치 {:.4f}  {}'.format(cos, weight, name))
print('카페라테의 새 벡터 =', mixed[row], ' 가중치의 합 {:.4f}'.format(A[row].sum()))

# ⑤ 길이를 맞추지 않으면 내적이 커져 거의 하나만 봅니다.
print('[5] 내적이 크면')
# 이번에는 맛 벡터를 줄이지 않고 그대로 씁니다.
A_raw, _ = attention(V, V, V)
print('카페라테의 내적   =', V[row] @ V.T)
print('카페라테의 가중치 =', A_raw[row])

# ⑥ √d_k 로 나누는 까닭 — 칸이 많을수록 내적이 크게 흩어집니다.
print('[6] 내적의 분산')
rng = np.random.default_rng(7)
for d in [4, 64, 512]:
    dots = (rng.standard_normal((20000, d)) * rng.standard_normal((20000, d))).sum(axis=1)
    print('d_k = {:3d}  내적의 분산 / d_k = {:.2f}   √d_k 로 나눈 뒤의 분산 {:.2f}'.format(
        d, dots.var(ddof=0) / d, (dots / np.sqrt(d)).var(ddof=0)))

# ⑦ 앞만 보기 — 자기보다 뒤의 자리는 가립니다.
print('[7] 앞만 보기')
# 토큰(글을 나눈 조각) 세 개 — 손으로 따라 할 수 있는 작은 값입니다.
Q = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
values = np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 3.0]])
A, mixed = attention(Q, Q, values)
print('가리지 않은 가중치')
print(A)
print('출력')
print(mixed)
see = np.tril(np.ones((3, 3), dtype=bool))           # 아래 삼각형만 True
print('앞만 보는 가중치')
print(attention(Q, Q, values, see)[0])

print('확인: [2] 의 3 이 밝기가 바뀌는 곳에 나오는지, [4] 의 가중치 순서가 코사인 순서와 같은지 보세요.')

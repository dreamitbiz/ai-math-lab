# 야코비안 · 헤시안 · 볼록성 — 미분을 표로 모으기
# 야코비안 Jᵢⱼ = ∂Fᵢ/∂xⱼ,  헤시안 Hᵢⱼ = ∂²f/∂xᵢ∂xⱼ
import numpy as np

np.set_printoptions(precision=4, suppress=True)

# 지어낸 자료: 12일의 낮 기온(℃) — (5) 에서 쓴다
TEMP = np.array([18, 20, 21, 23, 24, 26, 27, 29, 30, 31, 33, 34], dtype=float)


def jacobian(F, p, h=1e-5):
    # 열 j = 입력 j 만 ±h 움직였을 때 모든 출력의 변화율
    cols = []
    for j in range(len(p)):
        step = np.zeros_like(p)
        step[j] = h
        cols.append((F(p + step) - F(p - step)) / (2 * h))
    return np.stack(cols, axis=1)        # 모양 (출력 수, 입력 수)


def show(A):
    # 반올림하고 −0 을 없애 찍기 좋게 만든다
    return np.round(A, 4) + 0.0


# (1) F(x, y) = (x²y, 5x + sin y)
def F(p):
    x, y = p
    return np.array([x ** 2 * y, 5 * x + np.sin(y)])


p = np.array([1.0, 0.0])
J_hand = np.array([[2 * p[0] * p[1], p[0] ** 2],
                   [5.0, np.cos(p[1])]])
J_num = jacobian(F, p)
print('(1) 점 (1, 0) 의 야코비안')
print(show(J_num))
print(f'손으로 구한 표와의 최대 차이 {np.max(np.abs(J_hand - J_num)):.7f}')

# (2) 조금 움직일 때 F(p + d) ≈ F(p) + J d
d = np.array([0.01, 0.02])
print()
print('(2) d = (0.01, 0.02) 만큼 움직이면')
print('실제 변화  ', np.round(F(p + d) - F(p), 4))
print('J @ d      ', np.round(J_hand @ d, 4))

# (3) 층 하나 z = W x + b 의 야코비안은 W 그대로다
W = np.array([[1.0, 2.0], [0.0, -1.0], [3.0, 1.0]])
b = np.array([0.5, 0.0, -1.0])
J_layer = jacobian(lambda x: W @ x + b, np.array([0.3, -0.7]))
print()
print('(3) 입력 2개 → 출력 3개인 층의 야코비안, 모양', J_layer.shape)
print(show(J_layer))
print(f'W 와의 최대 차이 {np.max(np.abs(J_layer - W)):.7f}')

# (4) 헤시안 = 기울기 벡터의 야코비안. 고유값의 부호가 굽은 모양을 말해 준다
SHAPES = [
    ('x² + xy + y²', lambda p: np.array([2 * p[0] + p[1], p[0] + 2 * p[1]])),
    ('x² − y²', lambda p: np.array([2 * p[0], -2 * p[1]])),
    ('−x² − y²', lambda p: np.array([-2 * p[0], -2 * p[1]])),
]
print()
print('(4) 기울기가 0 인 점 (0, 0) 의 헤시안과 고유값')
for name, grad in SHAPES:
    H = show(jacobian(grad, np.zeros(2)))
    lam = np.linalg.eigh(H).eigenvalues       # 대칭 행렬이므로 eigh
    # 부호만 보고 땅의 모양을 정한다
    if np.all(lam > 0):
        kind = '극소'
    elif np.all(lam < 0):
        kind = '극대'
    elif np.any(lam > 0) and np.any(lam < 0):
        kind = '안장점'
    else:
        kind = '판단 못 함(고유값에 0 이 있음)'
    print(f'{name}: H = {H.tolist()}, 고유값 {show(lam)} → {kind}')

# (5) 직선 맞추기의 손실은 볼록하다: H = (2/n) XᵀX 의 고유값이 모두 0 이상
X = np.column_stack([np.ones(12), TEMP])      # 열: 1(절편 몫), 기온
H = 2 / 12 * X.T @ X
lam = np.linalg.eigh(H).eigenvalues
print()
print('(5) 12일 자료의 평균제곱오차 헤시안')
print(show(H))
print(f'고유값 {lam[0]:.4f}, {lam[1]:.2f} — 둘 다 양수')

# (6) 볼록 부등식 f(λa + (1−λ)b) ≤ λf(a) + (1−λ)f(b)
print()
print('(6) x² 에서 a = 0, b = 4, λ = 0.25')
# 왼쪽은 곡선의 높이, 오른쪽은 두 점을 이은 줄의 높이
a, c, lam_ = 0.0, 4.0, 0.25
curve = (lam_ * a + (1 - lam_) * c) ** 2
chord = lam_ * a ** 2 + (1 - lam_) * c ** 2
print(f'곡선의 높이 {curve:.0f} ≤ 이은 선의 높이 {chord:.0f}')

print()
print('확인: 고유값이 모두 양수면 극소, 부호가 섞이면 안장점이다')

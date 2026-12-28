# 1부 4교시 — 행렬곱을 세 가지 눈으로 읽고 층 하나를 계산하기
# 음료의 맛 점수와 손님의 취향 점수는 학습용으로 지어낸 것입니다.
import numpy as np

np.set_printoptions(precision=4, suppress=True)

# ① 행렬곱 — (AB)ᵢⱼ = Σₖ Aᵢₖ Bₖⱼ. 앞의 행과 뒤의 열을 내적합니다.
print('[1] 행렬곱')
A = np.array([[1.0, 2.0], [3.0, 4.0]])
B = np.array([[0.0, 1.0], [1.0, 0.0]])
C = np.zeros((2, 2))
for i in range(2):                 # 앞 행렬의 행
    for j in range(2):             # 뒤 행렬의 열
        for k in range(2):         # 짝을 맞춰 곱하고 더하기
            C[i, j] += A[i, k] * B[k, j]
print('for 문 세 겹의 AB')
print(C)
print('A @ B 와 같은가:', bool(np.allclose(C, A @ B)))
# 순서를 바꾸면 다른 표가 됩니다. * 는 행렬곱이 아니라 자리끼리의 곱입니다.
print('B @ A')
print(B @ A)
print('A * B (같은 자리끼리의 곱)')
print(A * B)

# ② 행렬 × 벡터 — 두 가지로 읽어도 답이 같습니다.
print('[2] 행렬 × 벡터')
x = np.array([5.0, 6.0])
by_row = np.array([A[0] @ x, A[1] @ x])        # 행마다 내적
by_col = x[0] * A[:, 0] + x[1] * A[:, 1]       # 열의 가중합
print('행마다 내적 :', by_row)
print('열의 가중합 :', by_col)
print('A @ x       :', A @ x)

# ③ 변환 — 90도 돌리기 R 과 늘리기 S 는 순서를 바꾸면 결과가 다릅니다.
print('[3] 변환')
R = np.array([[0.0, -1.0], [1.0, 0.0]])
S = np.array([[2.0, 0.0], [0.0, 3.0]])
p = np.array([1.0, 1.0])
print('R (2, 1)       =', R @ np.array([2.0, 1.0]))
print('늘린 뒤 돌리기 =', R @ S @ p)            # 오른쪽의 S 가 먼저입니다
print('돌린 뒤 늘리기 =', S @ R @ p)

# ④ 전치 — 행과 열을 맞바꿉니다. (AB)ᵀ = BᵀAᵀ
print('[4] 전치')
M = np.arange(6).reshape(2, 3)
print('M 의 모양', M.shape, ' M.T 의 모양', M.T.shape)
print('M.T')
print(M.T)
# reshape 는 숫자를 차례로 다시 채울 뿐, 행과 열을 맞바꾸지 않습니다.
print('M.reshape(3, 2) — 모양은 같아도 내용이 다릅니다')
print(M.reshape(3, 2))
print('(AB)ᵀ = BᵀAᵀ 인가:', bool(np.allclose((A @ B).T, B.T @ A.T)))

# ⑤ 층 하나 — 음료 5개를 한꺼번에 점수 2개로 바꿉니다. Z = X @ W + b
print('[5] 층 하나')
X = np.array([[1, 8, 3, 0], [3, 5, 1, 7], [7, 4, 1, 7], [6, 0, 8, 0], [9, 2, 0, 6]], dtype=float)
# W 의 열 하나가 손님 한 명의 취향입니다. 행은 [단맛, 쓴맛, 신맛, 우유] 순서입니다.
W = np.array([[1.0, -0.5],
              [-1.0, 1.0],
              [0.0, 0.5],
              [0.5, -0.5]])
b = np.array([1.0, 2.0])                       # 편향 — 손님마다 더해 주는 기본 점수
Z = X @ W + b
print('모양', X.shape, '@', W.shape, '+', b.shape, '→', Z.shape)
print(Z)
print('카페라테 한 잔만 따로:', X[1] @ W + b)

# ⑥ 모양이 맞지 않으면 넘파이가 멈춥니다.
print('[6] 모양 오류')
try:
    W @ X                                      # (4, 2) @ (5, 4) : 안쪽 2 와 5 가 다릅니다
except ValueError as error:
    print('오류 종류:', type(error).__name__)

print('확인: for 문의 AB 와 A @ B 가 같은지, Z 의 둘째 줄과 카페라테만 따로 계산한 값이 같은지 보세요.')

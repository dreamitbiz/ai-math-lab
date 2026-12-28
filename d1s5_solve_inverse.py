# 1부 5교시 — 연립방정식을 Ax = b 로 풀고, 풀 수 없는 경우를 가려내기
# 기온과 판매 자료는 학습용으로 지어낸 것입니다.
import numpy as np

np.set_printoptions(precision=4, suppress=True)

# (나) 12일의 낮 기온(℃)과 아이스 음료 판매(잔)
TEMP = [18, 20, 21, 23, 24, 26, 27, 29, 30, 31, 33, 34]
SALES = [35, 41, 42, 50, 51, 60, 59, 68, 71, 72, 80, 81]

# ① x + 2y = 5, 3x + 4y = 11 을 A x = b 로 적습니다.
print('[1] 연립방정식')
A = np.array([[1.0, 2.0], [3.0, 4.0]])
b = np.array([5.0, 11.0])
x = np.linalg.solve(A, b)
print('해 =', x)
print('A @ x =', A @ x, ' (b 와 같아야 합니다)')

# ② 역행렬 — A⁻¹ = 1/(ad − bc) · [[d, −b], [−c, a]]
print('[2] 역행렬과 행렬식')
det = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]          # ad − bc
inv = np.array([[A[1, 1], -A[0, 1]], [-A[1, 0], A[0, 0]]]) / det
print('행렬식 ad - bc = {:.4f}'.format(det))
print('손으로 구한 역행렬')
print(inv)
print('np.linalg.inv 와 같은가:', bool(np.allclose(inv, np.linalg.inv(A))))
print('A @ A⁻¹ 가 항등행렬인가:', bool(np.allclose(A @ inv, np.eye(2))))
print('A⁻¹ @ b =', inv @ b)

# ③ 랭크 — 서로 다른 방향이 몇 개 남았는지 셉니다.
print('[3] 찌그러진 행렬')
Z = np.array([[1.0, 2.0], [2.0, 4.0]])               # 둘째 줄이 첫째 줄의 2배
print('A 의 랭크', np.linalg.matrix_rank(A), ' Z 의 랭크', np.linalg.matrix_rank(Z))
print('Z 의 행렬식 {:.4f}'.format(np.linalg.det(Z) + 0.0))
for point in [[1.0, 0.0], [0.0, 1.0], [2.0, -1.0]]:
    print('Z 가 옮긴 자리:', point, '→', Z @ np.array(point))


def judge(M, rhs):
    """랭크를 비교해 해가 없는지 · 하나인지 · 무수히 많은지 판정합니다."""
    rank_m = np.linalg.matrix_rank(M)
    rank_wide = np.linalg.matrix_rank(np.column_stack([M, rhs]))    # [A | b]
    if rank_m < rank_wide:
        return '해가 없음'
    return '해가 하나' if rank_m == M.shape[1] else '해가 무수히 많음'


# ④ 풀 수 있는지부터 판정합니다.
print('[4] 판정')
print('A, b = (5, 11) :', judge(A, b))
print('Z, b = (3, 7)  :', judge(Z, np.array([3.0, 7.0])))
print('Z, b = (3, 6)  :', judge(Z, np.array([3.0, 6.0])))
try:
    np.linalg.solve(Z, np.array([3.0, 7.0]))
except np.linalg.LinAlgError as error:
    print('solve 의 대답  :', type(error).__name__, '-', error)

# ⑤ 행렬식이 작다고 풀기 어려운 것은 아닙니다. 조건수로 봅니다.
print('[5] 행렬식과 조건수')
tiny = 0.01 * np.eye(4)
print('0.01·I 의 행렬식 {:.1e}  랭크 {}  조건수 {:.1f}'.format(
    np.linalg.det(tiny), np.linalg.matrix_rank(tiny), np.linalg.cond(tiny)))

# ⑥ 두 날의 자료로 직선 찾기 — 판매 = w · 기온 + c 에 두 점을 넣습니다.
print('[6] 두 날로 찾은 직선')
for i, j in [(0, 11), (0, 1), (5, 6)]:
    T = np.array([[1.0, TEMP[i]], [1.0, TEMP[j]]])    # 첫 열은 1, 미지수는 [c, w]
    c, w = np.linalg.solve(T, np.array([SALES[i], SALES[j]], dtype=float))
    print('{:2d}일째 · {:2d}일째 → 기울기 {:.4f}  절편 {:.4f}'.format(i + 1, j + 1, w, c))

print('확인: 어느 두 날을 고르느냐에 따라 직선이 크게 달라집니다. 열두 날을 모두 쓰는 법은 다음 교시에 있습니다.')

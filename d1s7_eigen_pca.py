# 1부 7교시 — 고유벡터에서 PCA 까지, 손님 자료의 주된 방향 찾기
# 손님 10명의 자료는 학습용으로 지어낸 것입니다.
import numpy as np

np.set_printoptions(precision=4, suppress=True)

# (다) 손님 10명의 한 달 방문 횟수와 한 번에 쓰는 금액(천 원)
VISITS = [2, 4, 5, 7, 8, 10, 11, 13, 15, 16]
SPEND = [4.0, 4.5, 5.5, 5.0, 6.5, 6.0, 7.5, 7.0, 8.5, 9.0]


def fix_sign(vec):
    """부호는 정해지지 않으므로 첫 성분이 양수가 되게 맞춥니다."""
    return vec if vec[0] >= 0 else -vec


# ① 고유벡터 — A v = λ v : 곱해도 방향이 그대로이고 길이만 λ 배
print('[1] 고유값과 고유벡터')
C = np.array([[2.0, 1.0], [1.0, 2.0]])
print('C (1, 1)  =', C @ np.array([1.0, 1.0]), ' → 3배')
print('C (1, -1) =', C @ np.array([1.0, -1.0]), ' → 1배')
print('C (1, 0)  =', C @ np.array([1.0, 0.0]), ' → 방향이 바뀜')
lam, V = np.linalg.eigh(C)                  # 대칭 행렬 전용, 고유값은 작은 것부터
print('eigh 의 고유값 =', lam)
# 고유벡터는 V 의 열입니다. k번째 고유값의 짝은 V[:, k] 입니다.
for k in range(2):
    print('고유값 {:.1f} 의 고유벡터(열) ='.format(lam[k]), fix_sign(V[:, k]))
print('합 {:.4f} = 대각합 {:.4f}   곱 {:.4f} = 행렬식 {:.4f}'.format(
    lam.sum(), np.trace(C), lam.prod(), np.linalg.det(C)))

# ② SVD — A = U Σ Vᵀ. 셋째로 나오는 것은 이미 전치된 Vh 입니다.
print('[2] 특이값 분해')
Q = np.array([[1.0, 2.0], [3.0, 4.0]])
U, s, Vh = np.linalg.svd(Q, full_matrices=False)
print('특이값 =', s)
print('U Σ Vh 로 되돌아오는가    :', bool(np.allclose(U @ np.diag(s) @ Vh, Q)))
print('Vh 를 또 전치하면 되는가 :', bool(np.allclose(U @ np.diag(s) @ Vh.T, Q)))

# ③ 중심화와 공분산 — 행이 손님, 열이 특징입니다.
print('[3] 중심화와 공분산')
X = np.column_stack([VISITS, SPEND]).astype(float)
n = len(X)
mean = X.mean(axis=0)
Xc = X - mean                               # 평균을 빼서 가운데를 원점으로
cov = Xc.T @ Xc / (n - 1)                   # C = X_cᵀ X_c / (n − 1), ddof=1
print('평균 =', mean)
print('공분산 행렬')
print(cov)
print('np.cov 와 같은가:', bool(np.allclose(cov, np.cov(X, rowvar=False))))

# ④ PCA — 공분산 행렬의 고유벡터를 큰 것부터 놓습니다.
print('[4] 주된 방향')
w, E = np.linalg.eigh(cov)
w, E = w[::-1], E[:, ::-1]                  # 큰 고유값이 먼저 오게 뒤집기
pc1 = fix_sign(E[:, 0])
print('방향마다의 분산 =', w)
print('설명 비율       =', w / w.sum())
print('첫 방향         =', pc1)

# 같은 답을 SVD 로: λ = σ² / (n − 1)
sv = np.linalg.svd(Xc, full_matrices=False)[1]
print('σ²/(n-1)        =', sv ** 2 / (n - 1))

# ⑤ 줄이기 — 손님마다 숫자 두 개를 하나로
print('[5] 한 숫자로 줄이기')
score = Xc @ pc1                            # 첫 방향으로 평균에서 떨어진 정도(반대쪽이면 음수)
print('점수 =', score)
# 되돌리기 — 점수만큼 첫 방향으로 간 다음 평균을 다시 더합니다.
back = mean + np.outer(score, pc1)
print('손님 1 : 실제', X[0], ' 되돌린 값', back[0])
print('되돌린 오차의 제곱합 {:.4f} = σ₂² {:.4f}'.format(np.sum((X - back) ** 2), sv[1] ** 2))

# ⑥ 그림 — 점들과 첫 방향
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(5, 3.6), layout='constrained')
ax.scatter(X[:, 0], X[:, 1], label='customers')
ax.plot(back[:, 0], back[:, 1], color='C1', label='first direction')
ax.set_xlabel('visits')
ax.set_ylabel('spend')
ax.set_aspect('equal')
ax.legend()
plt.show()

print('확인: 고유값과 σ²/(n-1) 이 같은지, 첫 방향의 설명 비율이 얼마인지 보세요.')

# 3부 6교시 — 놀람을 숫자로: 정보량 · 엔트로피 · 교차 엔트로피 · KL 발산
import numpy as np

np.set_printoptions(precision=4, suppress=True)

# (1) 정보량: I(x) = −log₂ p(x) — 드문 일일수록 큽니다. 밑이 2 이면 단위는 비트
print('1. 정보량(bit)')
for p in [1.0, 0.5, 0.25, 0.125]:
    print('p = {:.3f} → {:.4f}'.format(p, -np.log2(p) + 0.0))


# (2) 엔트로피: H(p) = −Σ p log p — 놀람의 평균. 0·log 0 은 0 으로 약속합니다.
def entropy(p, log=np.log):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]                         # 0 인 항은 빼고 더합니다
    return -np.sum(p * log(p)) + 0.0


print()
print('2. 엔트로피                    nat      bit')
for p in [[0.5, 0.5], [0.9, 0.1], [1.0, 0.0], [0.25, 0.25, 0.25, 0.25]]:
    print('{:<26} {:.4f}   {:.4f}'.format(str(p), entropy(p), entropy(p, np.log2)))
# bit = nat / ln 2
print('단위 바꾸기: 0.6931 nat / ln 2 = {:.4f} bit'.format(entropy([0.5, 0.5]) / np.log(2)))


# (3) 교차 엔트로피: H(p, q) = −Σ p log q — 정답 p 가 앞, 예측 q 가 로그 안
def cross_entropy(p, q):
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    keep = p > 0                         # p 가 0 인 자리는 더하지 않습니다
    return -np.sum(p[keep] * np.log(q[keep]))


# (4) KL 발산: KL(p‖q) = Σ p log(p/q) = H(p, q) − H(p)
def kl(p, q):
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    keep = p > 0
    return np.sum(p[keep] * np.log(p[keep] / q[keep]))


p, q = [0.5, 0.5], [0.9, 0.1]
print()
print('3. p = (0.5, 0.5), q = (0.9, 0.1), 단위 nat')
print('H(p, q) = {:.4f}   H(p) = {:.4f}   빼면 {:.4f}'.format(
    cross_entropy(p, q), entropy(p), cross_entropy(p, q) - entropy(p)))
print('KL(p‖q) = {:.4f}   KL(q‖p) = {:.4f}   KL(p‖p) = {:.4f}'.format(kl(p, q), kl(q, p), kl(p, p)))

# (5) 예측 q 를 바꿔 가며: 교차 엔트로피는 q = p 일 때 가장 작고, 그 값은 H(p) 입니다.
target = [0.7, 0.3]
grid = np.arange(1, 100) / 100
ce = np.array([cross_entropy(target, [g, 1 - g]) for g in grid])
best = np.argmin(ce)
print()
print('4. 정답 (0.7, 0.3): 교차 엔트로피가 가장 작은 예측은 {:.2f}, 값 {:.4f}, H(p) = {:.4f}'.format(
    grid[best], ce[best], entropy(target)))

# (6) 분류의 손실: 정답이 원핫이면 정답 자리의 −log q 하나만 남습니다.
print()
print('5. 정답이 둘째 칸 (0, 1, 0) 일 때')
for q in [[0.2, 0.7, 0.1], [0.05, 0.9, 0.05], [0.8, 0.1, 0.1]]:
    print('예측 {} → 손실 {:.4f}'.format(q, cross_entropy([0, 1, 0], q)))

# (7) 표본 네 개의 평균 손실 = 평균 음의 로그가능도 (3부 5교시)
Q = np.array([[0.7, 0.2, 0.1],
              [0.1, 0.8, 0.1],
              [0.2, 0.3, 0.5],
              [0.6, 0.3, 0.1]])          # 행이 표본, 열이 갈래(예측 확률)
y = np.array([0, 1, 2, 1])               # 정답의 번호
onehot = np.eye(3)[y]                    # 번호를 원핫으로
loss = np.mean([cross_entropy(t, r) for t, r in zip(onehot, Q)])
nll = -np.log(np.prod(Q[np.arange(4), y])) / 4    # 정답 자리만 꺼내 곱한 가능도
print()
print('6. 평균 교차 엔트로피 {:.4f}   평균 음의 로그가능도 {:.4f}'.format(loss, nll))

# (8) 아무것도 모르고 K개에 고르게 나눠 주면 손실은 ln K
print('7. 10갈래에 고르게: {:.4f}   ln 10 = {:.4f}'.format(
    cross_entropy(np.eye(10)[3], np.full(10, 0.1)), np.log(10)))
print('확인: KL 은 순서를 바꾸면 값이 다르고, 평균 교차 엔트로피와 평균 음의 로그가능도는 같습니다')

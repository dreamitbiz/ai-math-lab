# 확률적 경사하강 — 12일 자료를 네 날씩 나눠 기울기를 어림한다
# 미니배치 기울기: (2/m) Σ tᵢ (w·tᵢ − sᵢ)   (m 은 묶음의 크기)
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=4, suppress=True)

# 지어낸 자료: 12일의 낮 기온(℃)과 아이스 음료 판매(잔)
TEMP = np.array([18, 20, 21, 23, 24, 26, 27, 29, 30, 31, 33, 34], dtype=float)
SALES = np.array([35, 41, 42, 50, 51, 60, 59, 68, 71, 72, 80, 81], dtype=float)
t = TEMP - TEMP.mean()        # 평균을 빼서 직선의 기울기 w 하나만 남긴다
s = SALES - SALES.mean()


def grad(w, idx):
    # idx 에 든 날만 써서 기울기를 구한다
    return 2 * np.mean(t[idx] * (w * t[idx] - s[idx]))


# (1) 묶음마다 기울기는 다르지만, 크기가 같은 묶음의 평균은 전체 기울기와 같다
rng = np.random.default_rng(7)
order = rng.permutation(12)
batches = order.reshape(3, 4)       # 네 날씩 세 묶음
g_batch = np.array([grad(2.0, b) for b in batches])
print('(1) w = 2 에서의 기울기')
print('세 묶음의 기울기 ', np.round(g_batch, 2))
print(f'세 기울기의 평균 {g_batch.mean():.4f}')
print(f'전체 자료의 기울기 {grad(2.0, np.arange(12)):.4f}')

# (2) 한 에포크 = 자료를 한 바퀴 = 갱신 세 번
# 비교 기준: 전체 자료의 기울기가 0 이 되는 w = Σ t·s / Σ t²
w_exact = (t @ s) / (t @ t)
print()
print(f'(2) 공식의 답 {w_exact:.4f}')


def sgd(eta, epochs, decay=False):
    rng = np.random.default_rng(7)      # 비교할 때 같은 순서로 섞는다
    w, path = 0.0, []
    for epoch in range(epochs):
        rate = eta / (1 + epoch) if decay else eta     # 학습률을 점점 줄이기
        for b in rng.permutation(12).reshape(3, 4):    # 에포크마다 새로 섞는다
            w = w - rate * grad(w, b)
            path.append(w)
    return np.array(path)


# 학습률을 고정한 것과 점점 줄인 것을 나란히 돌린다
fixed = sgd(0.01, 40)
small = sgd(0.01, 40, decay=True)
print('걸음 수', len(fixed), '= 40 에포크 × 3 묶음')
# (3) 마지막 30걸음의 흔들림 폭(최댓값 − 최솟값)
print()
print('(3) 마지막 30걸음')
print(f'학습률 고정   : 평균 {fixed[-30:].mean():.2f}, 흔들림 폭 {np.ptp(fixed[-30:]):.3f}')
print(f'학습률 줄이기 : 평균 {small[-30:].mean():.2f}, 흔들림 폭 {np.ptp(small[-30:]):.3f}')

print()
print('확인: 묶음 기울기의 평균 = 전체 기울기, 학습률을 줄이면 흔들림이 작아진다')

# 그림: 걸음마다의 w
fig, ax = plt.subplots(figsize=(6, 3.5), layout='constrained')
ax.plot(fixed, label='fixed rate')
ax.plot(small, label='decayed rate')
ax.axhline(w_exact, color='k', linestyle=':', label='least squares')
ax.set_xlabel('step')
ax.set_ylabel('w')
ax.legend()
plt.show()

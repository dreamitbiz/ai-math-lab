# 볼록하지 않은 땅에서의 경사하강 — 골짜기가 둘인 함수와 안장점
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=4, suppress=True)


# (1) 골짜기가 둘: L(w) = w⁴ − 4w² + w
def L(w):
    # 네제곱 항이 양 끝을 올리고, −4w² 이 가운데를 솟게 한다
    return w ** 4 - 4 * w ** 2 + w


def dL(w):
    # dL/dw = 4w³ − 8w + 1
    return 4 * w ** 3 - 8 * w + 1


def d2L(w):
    # d²L/dw² = 12w² − 8  (양수면 위로 오목한 골짜기, 음수면 봉우리)
    return 12 * w ** 2 - 8


num = (L(0.7 + 1e-5) - L(0.7 - 1e-5)) / 2e-5
print(f'(1) w = 0.7 의 기울기: 손 {dL(0.7):.4f} · 수치 {num:.4f} · 차이 {abs(dL(0.7) - num):.6f}')
# 출발점만 바꾸고 학습률과 걸음 수는 같게 둔다
for start in [-2.0, 0.0, 0.3, 2.0]:
    w = start
    for _ in range(200):
        w = w - 0.02 * dL(w)          # w ← w − η · dL/dw
    print(f'시작 {start:4.1f} → 도착 {w:7.4f}, 손실 {L(w):7.4f}, 두 번 미분 {d2L(w):.2f}')


# (2) 안장점: f(x, y) = x² − y², 기울기 (2x, −2y)
def walk(p, steps=40, eta=0.1):
    # x 는 한 걸음마다 0.8배로 줄고, y 는 1.2배로 커진다
    path = [p]
    for _ in range(steps):
        p = p - eta * np.array([2 * p[0], -2 * p[1]])
        path.append(p)
    return np.array(path)


print()
print('(2) x² − y² 에서 두 출발점')
for start in [[1.0, 0.0], [1.0, 0.001]]:
    path = walk(np.array(start))
    print(f'시작 {start}: 20걸음 {np.round(path[20], 4)}, 40걸음 {np.round(path[40], 4)}')

print()
print('확인: 출발점에 따라 도착하는 골짜기가 다르고, 안장점은 아주 작은 어긋남으로도 벗어난다')

# 그림: 골짜기 둘과 도착점
grid = np.linspace(-2.2, 2.2, 200)
fig, ax = plt.subplots(figsize=(5, 3.5), layout='constrained')
ax.plot(grid, L(grid))
ax.plot([-1.4730, 1.3470], [L(-1.4730), L(1.3470)], 'o')
ax.set_xlabel('w')
ax.set_ylabel('L(w)')
ax.set_title('two valleys')
plt.show()

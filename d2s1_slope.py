# 변화율과 미분 — 평균 변화율에서 순간 변화율로
# 식: f′(x) = lim (f(x + h) − f(x)) / h   (h 를 0 에 가까이 보낸다)
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=4, suppress=True)

# 지어낸 자료: 12일의 낮 기온(℃)과 아이스 음료 판매(잔)
TEMP = [18, 20, 21, 23, 24, 26, 27, 29, 30, 31, 33, 34]
SALES = [35, 41, 42, 50, 51, 60, 59, 68, 71, 72, 80, 81]


def f(x):
    # 연습용 함수 f(x) = x²  (도함수는 2x)
    return x ** 2


def forward_diff(func, x, h):
    # 앞차분: (f(x + h) − f(x)) / h
    return (func(x + h) - func(x)) / h


def central_diff(func, x, h=1e-5):
    # 중심차분: (f(x + h) − f(x − h)) / (2h)
    return (func(x + h) - func(x - h)) / (2 * h)


# (1) 평균 변화율 = 세로로 변한 양 / 가로로 변한 양
print('(1) 기온이 1℃ 오를 때 판매는 평균 몇 잔 늘었나')
whole = (SALES[-1] - SALES[0]) / (TEMP[-1] - TEMP[0])
part = (SALES[3] - SALES[2]) / (TEMP[3] - TEMP[2])
print(f'18℃ → 34℃ 구간: {whole:.4f} 잔/℃')
print(f'21℃ → 23℃ 구간: {part:.4f} 잔/℃')

# (2) 구간의 폭 h 를 줄이면 평균 변화율이 한 값에 다가간다
print()
print('(2) f(x) = x², x = 3 에서 h 를 줄이기 (참값 6)')
print('     h      앞차분    중심차분')
for h in [1, 0.1, 0.01, 0.001]:
    print(f'{h:7.3f}  {forward_diff(f, 3, h):8.4f}  {central_diff(f, 3, h):8.4f}')

# (3) h 를 끝없이 줄이면? eˣ 의 x = 1 에서 참값은 e
print()
print('(3) f(x) = eˣ, x = 1 — 참값과의 차이')
print('     h     앞차분 오차  중심차분 오차')
for h in [1e-1, 1e-3, 1e-5, 1e-7, 1e-9, 1e-11, 1e-15]:
    e1 = abs(forward_diff(np.exp, 1.0, h) - np.e)
    e2 = abs(central_diff(np.exp, 1.0, h) - np.e)
    print(f'{h:8.0e}   {e1:9.1e}   {e2:9.1e}')

# (4) 여러 x 에서 한꺼번에 기울기를 구하면 도함수가 보인다
print()
print('(4) 도함수 — x 마다 접선의 기울기')
xs = np.array([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
slopes = central_diff(f, xs)
print('x        ', xs)
print('수치 미분', np.round(slopes, 4) + 0.0)
print('2x       ', 2 * xs)
print(f'최대 차이 {np.max(np.abs(slopes - 2 * xs)):.6f}')

# (5) 꺾인 곳: |x| 는 0 에서 양쪽 기울기가 다르다
print()
print('(5) |x| 의 x = 0')
right = (abs(0 + 1e-5) - abs(0)) / 1e-5
left = (abs(0) - abs(0 - 1e-5)) / 1e-5
print(f'오른쪽 {right:.1f} · 왼쪽 {left:.1f} · 중심차분 {central_diff(abs, 0.0):.1f}')

print()
print('확인: h 를 줄이면 6 에 다가가지만, 1e-15 처럼 너무 작으면 오차가 다시 커진다')

# 그림: 곡선 x² 과 x = 3 의 접선 y = 9 + 6(x − 3)
fig, ax = plt.subplots(figsize=(5, 3.5), layout='constrained')
grid = np.linspace(0, 5, 100)
ax.plot(grid, f(grid), label='f(x) = x^2')
ax.plot(grid, 9 + 6 * (grid - 3), '--', label='tangent, slope 6')
ax.plot([3, 4], [9, 16], 'o-', label='h = 1, slope 7')
ax.set_xlabel('x')
ax.set_ylabel('f(x)')
ax.legend()
plt.show()

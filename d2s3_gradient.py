# 편미분과 기울기 벡터 — 변수가 여럿일 때의 기울기
# 기울기 벡터: ∇f = (∂f/∂x₁, ∂f/∂x₂, …)
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=4, suppress=True)


def f(p):
    # f(x, y) = x²y + 3y
    x, y = p
    return x ** 2 * y + 3 * y


def grad_f(p):
    # ∂f/∂x = 2xy (y 는 상수로 본다),  ∂f/∂y = x² + 3 (x 는 상수로 본다)
    x, y = p
    return np.array([2 * x * y, x ** 2 + 3])


def numerical_gradient(func, p, h=1e-5):
    # 변수를 하나씩만 ±h 움직여 중심차분을 구한다
    grad = np.zeros_like(p)
    for i in range(len(p)):
        step = np.zeros_like(p)
        step[i] = h
        grad[i] = (func(p + step) - func(p - step)) / (2 * h)
    return grad


p = np.array([1.0, 2.0])

# (1) 한 변수만 0.1 움직여 보기
print('(1) 점 (1, 2) 에서 f =', f(p))
print(f'x 만 0.1 늘리면 {f(p + np.array([0.1, 0])) - f(p):.4f} 만큼 변한다')
print(f'y 만 0.1 늘리면 {f(p + np.array([0, 0.1])) - f(p):.4f} 만큼 변한다')

# (2) 손으로 구한 기울기 벡터와 수치 기울기
print()
g, g_num = grad_f(p), numerical_gradient(f, p)
print('(2) 손으로 구한 ∇f', g, '· 수치 기울기', g_num)
print(f'최대 차이 {np.max(np.abs(g - g_num)):.7f}')

# (3) 15도씩 돌며 단위벡터 u 방향의 변화율 ∇f · u 를 모두 본다
print()
print('(3) 방향마다의 변화율')
angles = np.arange(0, 360, 15)
rates = np.zeros(len(angles))
for i, deg in enumerate(angles):
    t = np.deg2rad(deg)
    u = np.array([np.cos(t), np.sin(t)])
    rates[i] = g @ u
    if deg % 45 == 0:
        print(f'{deg:3d}도  {rates[i]:z8.4f}')
print(f'가장 크게 오르는 방향 {angles[np.argmax(rates)]}도, 변화율 {rates.max():.4f}')
print(f'가장 크게 내리는 방향 {angles[np.argmin(rates)]}도, 변화율 {rates.min():.4f}')
print(f'기울기 벡터의 길이 ‖∇f‖ = {np.linalg.norm(g):.4f}')


# (4) 길쭉한 그릇 q(x, y) = x² + 4y² — 바닥은 (0, 0)
def q(p):
    return p[0] ** 2 + 4 * p[1] ** 2


def grad_q(p):
    # ∂q/∂x = 2x,  ∂q/∂y = 8y
    return np.array([2 * p[0], 8 * p[1]])


print()
print('(4) 내리막 방향은 바닥을 똑바로 가리키는가')
s = np.array([4.0, 1.0])
down = -grad_q(s)               # 가장 가파른 내리막
to_min = np.array([0.0, 0.0]) - s     # 바닥으로 가는 직선
# cos θ = a·b / (‖a‖‖b‖) 로 두 방향의 각도를 구한다
cos = down @ to_min / (np.linalg.norm(down) * np.linalg.norm(to_min))
print('점', s, '의 내리막', down, '· 바닥 쪽', to_min)
print(f'두 방향의 각도 {np.rad2deg(np.arccos(cos)):.1f}도')
print(f'수치 기울기와의 최대 차이 {np.max(np.abs(grad_q(s) - numerical_gradient(q, s))):.7f}')

# (5) 등고선을 따라가는 방향(기울기 벡터와 직교)으로는 거의 변하지 않는다
along = np.array([-down[1], down[0]]) / np.linalg.norm(down)
print()
print('(5) 0.01 만큼 움직였을 때 q 의 변화')
print(f'오르막 쪽 {q(s - 0.01 * down / np.linalg.norm(down)) - q(s):.4f}')
print(f'등고선 쪽 {q(s + 0.01 * along) - q(s):.4f}')

print()
print('확인: 가장 크게 오르는 방향의 변화율이 기울기 벡터의 길이와 같다')

# 그림: 등고선과 내리막 화살표 (가로세로 눈금을 같게 해야 직각이 직각으로 보인다)
# 가로 80칸 × 세로 60칸 격자의 모든 점의 x 좌표 표와 y 좌표 표
gx, gy = np.meshgrid(np.linspace(-5, 5, 80), np.linspace(-3, 3, 60))
fig, ax = plt.subplots(figsize=(6, 4), layout='constrained')
ax.contour(gx, gy, q([gx, gy]), levels=[2, 5, 10, 20, 30])
ax.quiver([4, 4], [1, 1], [down[0] / 4, -4], [down[1] / 4, -1], color=['tab:red', 'tab:gray'],
          angles='xy', scale_units='xy', scale=1)
ax.plot(0, 0, 'k*')
ax.set_title('red: -grad,  gray: to the minimum')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_aspect('equal')
plt.show()

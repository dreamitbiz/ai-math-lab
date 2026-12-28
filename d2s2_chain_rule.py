# 미분 규칙과 연쇄법칙 — 손으로 구한 도함수를 수치 미분으로 검산한다
# 연쇄법칙: y = f(g(x)) 이면 dy/dx = f′(g(x)) · g′(x)
import numpy as np

np.set_printoptions(precision=4, suppress=True)


def numeric(func, x, h=1e-5):
    # 중심차분 (f(x + h) − f(x − h)) / (2h)
    return (func(x + h) - func(x - h)) / (2 * h)


def sigmoid(z):
    # σ(z) = 1 / (1 + e⁻ᶻ)
    return 1 / (1 + np.exp(-z))


def d_sigmoid(z):
    # σ′(z) = σ(z) · (1 − σ(z))
    s = sigmoid(z)
    return s * (1 - s)


# (1) 규칙마다 [이름, 함수, 손으로 구한 도함수, 검산할 x]
RULES = [
    ('x³ → 3x²', lambda x: x ** 3, lambda x: 3 * x ** 2, 2.0),
    ('x² + 5x → 2x + 5', lambda x: x ** 2 + 5 * x, lambda x: 2 * x + 5, 3.0),
    ('eˣ → eˣ', np.exp, np.exp, 1.0),
    ('ln x → 1/x', np.log, lambda x: 1 / x, 2.0),
    ('2ˣ → 2ˣ ln 2', lambda x: 2 ** x, lambda x: 2 ** x * np.log(2), 3.0),
    ('x²eˣ → 2xeˣ + x²eˣ', lambda x: x ** 2 * np.exp(x),
     lambda x: 2 * x * np.exp(x) + x ** 2 * np.exp(x), 1.0),
    ('(2x+1)³ → 3(2x+1)²·2', lambda x: (2 * x + 1) ** 3,
     lambda x: 3 * (2 * x + 1) ** 2 * 2, 1.0),
    ('σ(x) → σ(1−σ)', sigmoid, d_sigmoid, 2.0),
    ('tanh x → 1 − tanh²x', np.tanh, lambda x: 1 - np.tanh(x) ** 2, 0.5),
]
print('(1) 규칙 검산')
# 손으로 구한 값과 수치 미분의 차이 가운데 가장 큰 것을 남긴다
worst = 0.0
for name, func, dfunc, x in RULES:
    hand, num = dfunc(x), numeric(func, x)
    worst = max(worst, abs(hand - num))
    print(f'x = {x}  손 {hand:8.4f}  수치 {num:8.4f}  {name}')
print(f'최대 차이 {worst:.7f}')

# (2) 톱니바퀴: y = u³, u = 2x + 1 을 두 조각으로 나눈다
print()
print('(2) (2x + 1)³ 을 x = 1 에서 조각내기')
x = 1.0
u = 2 * x + 1            # 안쪽 값
du_dx = 2                # 안쪽 톱니: x 가 1 돌 때 u 는 2 돈다
dy_du = 3 * u ** 2       # 바깥 톱니: 안쪽 값 u 에서 계산한다
print(f'u = {u:.0f}, du/dx = {du_dx}, dy/du = {dy_du:.0f}, 곱 = {dy_du * du_dx:.0f}')
wrong = 3 * x ** 2 * du_dx
print(f'바깥 도함수에 u 대신 x 를 넣으면 {wrong:.0f} (틀린 값)')

# (3) 곱의 미분은 미분끼리의 곱이 아니다
print()
print('(3) x²eˣ 을 x = 1 에서')
right = 2 * x * np.exp(x) + x ** 2 * np.exp(x)
print(f'바른 식 f′g + fg′ = {right:.4f},  잘못된 식 f′g′ = {2 * x * np.exp(x):.4f}')

# (4) 시그모이드의 기울기는 가운데에서 가장 크고 양 끝에서 0 에 가깝다
print()
print('(4) 시그모이드')
z = np.array([-6.0, -2.0, 0.0, 2.0, 6.0])
print('z    ', z)
print('σ(z) ', sigmoid(z))
print('σ′(z)', d_sigmoid(z))

# (5) 세 톱니: 뉴런 하나의 손실을 가중치 w 로 미분한다
#     z = w·x + b  →  a = σ(z)  →  L = (a − y)²
print()
print('(5) 뉴런 하나 — 입력 2, 정답 1, w = 0.5, b = −1')
x_in, y, w, b = 2.0, 1.0, 0.5, -1.0
z = w * x_in + b
a = sigmoid(z)
L = (a - y) ** 2
dL_da = 2 * (a - y)      # 바깥 톱니
da_dz = a * (1 - a)      # 가운데 톱니
dz_dw = x_in             # 안쪽 톱니
grad = dL_da * da_dz * dz_dw
print(f'앞으로: z = {z:.2f}, a = {a:.2f}, L = {L:.2f}')
print(f'기울기: {dL_da:.2f} × {da_dz:.2f} × {dz_dw:.2f} = {grad:.2f}')
# w 만 ±h 움직여 전체를 다시 계산한 값과 비교한다
num = numeric(lambda w_: (sigmoid(w_ * x_in + b) - y) ** 2, w)
print(f'수치 미분 {num:.4f} · 차이 {abs(grad - num):.7f}')

print()
print('확인: (1) 의 최대 차이가 0 에 가깝고, (5) 의 세 톱니의 곱이 수치 미분과 같다')

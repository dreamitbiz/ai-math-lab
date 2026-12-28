# 3부 5교시 — 최대가능도 추정: 자료가 가장 그럴듯해지는 값을 찾습니다
# 쿠폰 · 기온 · 판매 자료는 가상의 카페 「볕뉘」의 지어낸 숫자입니다.
import numpy as np

np.set_printoptions(precision=4, suppress=True)

COUPON = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1])
n = len(COUPON)
k = COUPON.sum()


# (1) 가능도: L(p) = Π P(xᵢ|p) = pᵏ(1−p)ⁿ⁻ᵏ — 자료는 고정, p 를 바꿉니다.
def likelihood(p):
    return np.prod(np.where(COUPON == 1, p, 1 - p))


# (2) 로그가능도: ℓ(p) = Σ log P(xᵢ|p) — 곱이 합으로 바뀝니다.
def loglik(p):
    return np.sum(np.where(COUPON == 1, np.log(p), np.log(1 - p)))


# 앞의 세 명 (1, 0, 1) 만으로 먼저: L(p) = p²(1−p)
for p in [0.5, 0.7]:
    print('세 명의 L({:.1f}) = {:.3f}'.format(p, p * p * (1 - p)))

print('1. 쿠폰을 쓴 사람 {}명 / {}명'.format(k, n))
for p in [0.5, 0.6, 0.7, 0.8]:
    print('p = {:.1f}   L(p) = {:.3e}   ℓ(p) = {:.4f}'.format(p, likelihood(p), loglik(p)))
print('L(0.7) / L(0.5) = {:.2f}배'.format(likelihood(0.7) / likelihood(0.5)))

# (3) 격자로 찾기: 0.01 간격으로 모두 넣어 보고 가장 큰 자리를 고릅니다.
grid = np.arange(1, 100) / 100
ll = np.array([loglik(p) for p in grid])
print()
print('2. 격자로 찾은 최대: p = {:.2f}'.format(grid[np.argmax(ll)]))


# (4) 미분으로 찾기: ℓ′(p) = k/p − (n−k)/(1−p) = 0 → p = k/n
def dloglik(p):
    return k / p - (n - k) / (1 - p)


# 수치 미분(중심차분)과 비교해 식이 맞는지 확인합니다.
h = 1e-5
ps = np.array([0.3, 0.5, 0.7, 0.9])
num = np.array([(loglik(p + h) - loglik(p - h)) / (2 * h) for p in ps])
print('3. ℓ′(p):', np.round(dloglik(ps), 4) + 0.0)
print('   수치 미분과의 최대 차이 {:.6f}'.format(np.max(np.abs(dloglik(ps) - num))))
print('   k/n = {:.4f}'.format(k / n))

# (5) 가능도는 확률이 아닙니다: p 에 대해 넓이를 더해도 1 이 아닙니다.
width = 1 / 10000
mid = (np.arange(10000) + 0.5) * width
print('4. L(p) 아래의 넓이 {:.3e} (1 이 아님)'.format(np.sum(mid ** k * (1 - mid) ** (n - k)) * width))

# (6) 곱은 금세 0 이 됩니다. 같은 자료를 100번 이어 붙이면(2,000명)
many = np.tile(COUPON, 100)
print('   2,000명의 곱: L = {}, ℓ = {:.2f}'.format(
    np.prod(np.where(many == 1, 0.7, 0.3)), np.sum(np.where(many == 1, np.log(0.7), np.log(0.3)))))


# (7) 정규분포: μ̂ = 평균, σ̂² = 편차 제곱의 평균(n 으로 나눔)
def normal_nll(x, mu, var):
    # −log f(x) = ½ log(2πσ²) + (x−μ)²/(2σ²)
    return np.sum(0.5 * np.log(2 * np.pi * var) + (x - mu) ** 2 / (2 * var))


x = np.array([2.0, 4.0, 6.0])
print()
print('5. 자료 (2, 4, 6): μ̂ = {:.4f}, σ̂² = {:.4f}'.format(x.mean(), x.var(ddof=0)))
print('   음의 로그가능도: 분산 8/3 → {:.4f}, 분산 4 → {:.4f}'.format(normal_nll(x, 4, 8 / 3), normal_nll(x, 4, 4.0)))

# (8) 정규 잡음을 가정한 회귀: 평균 NLL = MSE/2 + ½ log(2π)   (σ = 1 로 고정)
TEMP = np.array([18, 20, 21, 23, 24, 26, 27, 29, 30, 31, 33, 34], dtype=float)
SALES = np.array([35, 41, 42, 50, 51, 60, 59, 68, 71, 72, 80, 81], dtype=float)
A = np.column_stack([np.ones(len(TEMP)), TEMP])      # 열: 1(절편 몫), 기온
b, w = np.linalg.lstsq(A, SALES, rcond=None)[0]     # 1부 6교시의 최소제곱 직선
print()
print('6. 최소제곱 직선: 기울기 {:.4f}, 절편 {:.4f}'.format(w, b))
print('   기울기를 바꿔 가며 (절편은 그대로)')
for slope in [w - 0.1, w, w + 0.1]:
    err = SALES - (slope * TEMP + b)
    mse = np.mean(err ** 2)
    nll = normal_nll(SALES, slope * TEMP + b, 1.0) / len(SALES)
    print('   기울기 {:.4f}   MSE {:.4f}   평균 NLL {:.4f}   NLL − MSE/2 = {:.4f}'.format(slope, mse, nll, nll - mse / 2))
print('확인: 격자 · 미분 · k/n 이 모두 0.7 이고, MSE 가 가장 작은 직선에서 NLL 도 가장 작습니다')

# 3부 2교시 — 가운데(기댓값)와 흩어짐(분산), 함께 움직이는 정도(공분산)
# 기온 · 판매 · 손님 자료는 가상의 카페 「볕뉘」의 지어낸 숫자입니다.
import numpy as np

np.set_printoptions(precision=4, suppress=True)

# (1) 주사위의 기댓값과 분산 — 값에 확률을 곱해 더합니다.
x = np.arange(1, 7)
p = np.full(6, 1 / 6)
E = 0.0
for xi, pi in zip(x, p):      # E[X] = Σ x·P(X=x) 를 for 로 읽습니다
    E += xi * pi
E2 = np.sum(x ** 2 * p)       # E[X²]
var = np.sum((x - E) ** 2 * p)   # Var(X) = E[(X − E[X])²]
print('1. 주사위')
print('E[X] = {:.4f}   for 문과 np.sum 이 같은가 {}'.format(E, bool(np.isclose(E, np.sum(x * p)))))
print('Var(X) = {:.4f}   E[X²] − E[X]² = {:.4f} − {:.4f} = {:.4f}'.format(var, E2, E ** 2, E2 - E ** 2))
print('표준편차 = {:.4f}'.format(np.sqrt(var)))

# (2) 2X + 3 으로 바꾸면: E 는 2E+3, 분산은 2² = 4배
y = 2 * x + 3
Ey = np.sum(y * p)
print('Y = 2X + 3 → E[Y] = {:.4f}, Var(Y) = {:.4f}'.format(Ey, np.sum((y - Ey) ** 2 * p)))

# (3) 자료의 분산: n 으로 나누기(ddof=0)와 n − 1 로 나누기(ddof=1)
SALES = np.array([35, 41, 42, 50, 51, 60, 59, 68, 71, 72, 80, 81], dtype=float)
TEMP = np.array([18, 20, 21, 23, 24, 26, 27, 29, 30, 31, 33, 34], dtype=float)
n = len(SALES)
dev = SALES - SALES.mean()    # 평균에서 벗어난 만큼(편차)
print()
print('2. 아이스 음료 판매 12일')
print('평균 {:.4f}   편차의 합 {:.4f}   편차 제곱의 합 {:.4f}'.format(
    SALES.mean(), round(dev.sum(), 4) + 0.0, np.sum(dev ** 2)))
print('ddof=0: 분산 {:.4f}, 표준편차 {:.4f}'.format(SALES.var(ddof=0), SALES.std(ddof=0)))
print('ddof=1: 분산 {:.4f}, 표준편차 {:.4f}'.format(SALES.var(ddof=1), SALES.std(ddof=1)))

# (4) 왜 n − 1 인가: 모집단 {1, 2, 3} 에서 2개를 뽑는 9가지를 모두 셉니다.
pop = np.array([1.0, 2.0, 3.0])
pairs = np.array([[a, b] for a in pop for b in pop])   # 되돌려 넣고 뽑는 9가지
print()
print('3. 모집단 {1, 2, 3} 의 분산 %.4f' % pop.var(ddof=0))
print('표본 2개의 분산을 9가지 모두 평균하면: ddof=0 → {:.4f}, ddof=1 → {:.4f}'.format(
    pairs.var(axis=1, ddof=0).mean(), pairs.var(axis=1, ddof=1).mean()))


# (5) 공분산 = 편차끼리 곱한 것의 평균, 상관계수 = 공분산 / (표준편차의 곱)
def cov(a, b, ddof=1):
    return np.sum((a - a.mean()) * (b - b.mean())) / (len(a) - ddof)


def corr(a, b):
    return cov(a, b) / (a.std(ddof=1) * b.std(ddof=1))


VISITS = np.array([2, 4, 5, 7, 8, 10, 11, 13, 15, 16], dtype=float)
SPEND = np.array([4.0, 4.5, 5.5, 5.0, 6.5, 6.0, 7.5, 7.0, 8.5, 9.0])
print()
print('4. 손님 10명의 방문 횟수와 금액(천 원)')
print('공분산 ddof=0 → {:.4f}, ddof=1 → {:.4f}'.format(cov(VISITS, SPEND, 0), cov(VISITS, SPEND, 1)))
X = np.column_stack([VISITS, SPEND])      # 행이 손님, 열이 특징
print('np.cov(X, rowvar=False)')
print(np.cov(X, rowvar=False))
print('상관계수 직접 {:.4f} · np.corrcoef {:.4f}'.format(corr(VISITS, SPEND), np.corrcoef(VISITS, SPEND)[0, 1]))
# 상관계수는 편차 벡터끼리의 코사인 유사도이기도 합니다(1부 3교시의 식 그대로).
dv, ds = VISITS - VISITS.mean(), SPEND - SPEND.mean()
print('편차 벡터의 코사인 유사도 {:.4f}'.format(dv @ ds / (np.linalg.norm(dv) * np.linalg.norm(ds))))
print('금액을 원 단위로 바꾸면 공분산 {:.1f}, 상관계수 {:.4f}'.format(cov(VISITS, SPEND * 1000), corr(VISITS, SPEND * 1000)))
print('기온과 판매의 상관계수 {:.4f}'.format(corr(TEMP, SALES)))

# (6) 최소제곱 직선의 기울기 = 공분산 / x 의 분산 (1부 6교시와 같은 값)
slope = cov(TEMP, SALES) / TEMP.var(ddof=1)
print('직선의 기울기 {:.4f}, 절편 {:.4f}'.format(slope, SALES.mean() - slope * TEMP.mean()))

# (7) 상관 0 이 독립은 아닙니다: Y = X² 는 X 로 완전히 정해지는데 공분산이 0 입니다.
u = np.array([-1.0, 0.0, 1.0])
print()
print('5. X = -1, 0, 1 과 Y = X² 의 공분산 {:.4f}'.format(cov(u, u ** 2, 0) + 0.0))

# (8) 공통 원인: 더위 t 가 두 값을 함께 움직이면, 서로 영향이 없어도 상관이 생깁니다.
rng = np.random.default_rng(7)
t = rng.standard_normal(5000)
ice = t + rng.standard_normal(5000)
fan = t + rng.standard_normal(5000)
print('6. 공통 원인이 있을 때 상관 {:.2f}, 공통 원인을 빼면 {:.2f}'.format(
    corr(ice, fan), round(corr(ice - t, fan - t), 2) + 0.0))
print('확인: ddof 에 따라 값이 달라지고, 상관계수는 단위를 바꿔도 그대로입니다')

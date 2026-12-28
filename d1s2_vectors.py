# 1부 2교시 — 벡터의 더하기 · 상수배 · 길이를 손과 넘파이로
# 음료의 맛 점수는 학습용으로 지어낸 것입니다.
import numpy as np

np.set_printoptions(precision=4, suppress=True)

# (가) 음료의 맛 벡터 — [단맛, 쓴맛, 신맛, 우유] 0 ~ 9
DRINKS = {'아메리카노': [1, 8, 3, 0], '카페라테': [3, 5, 1, 7], '바닐라라테': [7, 4, 1, 7],
          '레몬에이드': [6, 0, 8, 0], '초코라테': [9, 2, 0, 6]}

# ① 화살표로 보는 벡터 — 숫자 두 개는 「오른쪽으로 얼마, 위로 얼마」입니다.
print('[1] 화살표')
u = np.array([3.0, 4.0])
v = np.array([1.0, 2.0])
print('u =', u, ' 모양', u.shape, ' 축의 수', u.ndim)

# ② 더하기와 상수배 — 같은 자리끼리 계산합니다.
print('[2] 더하기와 상수배')
added = np.zeros(2)
for i in range(2):            # (u + v)ᵢ = uᵢ + vᵢ
    added[i] = u[i] + v[i]
print('for 문  u + v =', added)
print('넘파이  u + v =', u + v)
print('2u      =', 2 * u)
print('2v - u  =', 2 * v - u)

# ③ 길이(노름) — ‖u‖ = √(Σᵢ uᵢ²)
print('[3] 길이')
print('식 그대로      :', np.sqrt(np.sum(u ** 2)))
print('np.linalg.norm :', np.linalg.norm(u))

# 길이로 나누면 방향은 그대로이고 길이만 1 이 됩니다.
unit = u / np.linalg.norm(u)
print('단위벡터 u/‖u‖ =', unit, ' 길이 {:.4f}'.format(np.linalg.norm(unit)))

# ④ 특징 목록으로 보는 벡터 — 음료 하나가 숫자 네 개입니다.
print('[4] 음료의 맛 벡터')
for name, taste in DRINKS.items():
    d = np.array(taste, dtype=float)
    print('{} {} 길이 {:.4f}'.format(name, d, np.linalg.norm(d)))

# ⑤ 빼기 — 두 음료가 어느 맛에서 얼마나 다른지 나옵니다.
print('[5] 차이 벡터')
latte = np.array(DRINKS['카페라테'], dtype=float)
vanilla = np.array(DRINKS['바닐라라테'], dtype=float)
diff = vanilla - latte
print('바닐라라테 - 카페라테 =', diff)

# 반반 섞기 — 0.5a + 0.5b 도 더하기와 상수배만으로 만듭니다.
print('반반 섞은 맛 =', 0.5 * latte + 0.5 * vanilla)

# ⑥ 브로드캐스팅 맛보기 — 음료 다섯을 표로 쌓고 평균을 한 번에 뺍니다.
print('[6] 브로드캐스팅')
X = np.array(list(DRINKS.values()), dtype=float)     # 행 = 음료, 열 = 맛
mean = X.mean(axis=0)                                # 열마다 평균
print('표의 모양', X.shape, ' 평균의 모양', mean.shape)
print('맛마다의 평균 =', mean)
print('평균을 뺀 표')
print(X - mean)            # (5, 4) - (4,) : 행마다 같은 평균을 뺍니다

# ⑦ 그림 — 화살표를 이어 붙이면 더하기가 됩니다.
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(4, 5), layout='constrained')
ax.quiver([0, 3, 0], [0, 4, 0], [3, 1, 4], [4, 2, 6],
          angles='xy', scale_units='xy', scale=1, color=['C0', 'C1', 'C2'])
ax.text(1.0, 2.2, 'u')
ax.text(3.7, 4.8, 'v')
ax.text(2.4, 3.0, 'u + v')
ax.set_xlim(-1, 6)
ax.set_ylim(-1, 7)
ax.set_aspect('equal')
ax.grid(True, lw=0.4)
plt.show()

print('확인: for 문의 합과 넘파이의 합이 같은지, 단위벡터의 길이가 1 인지 보세요.')

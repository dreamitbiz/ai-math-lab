# 1부 3교시 — 내적과 코사인 유사도로 닮은 음료 찾기
# 음료의 맛 점수는 학습용으로 지어낸 것입니다.
import numpy as np

np.set_printoptions(precision=4, suppress=True)

# (가) 음료의 맛 벡터 — [단맛, 쓴맛, 신맛, 우유] 0 ~ 9
DRINKS = {'아메리카노': [1, 8, 3, 0], '카페라테': [3, 5, 1, 7], '바닐라라테': [7, 4, 1, 7],
          '레몬에이드': [6, 0, 8, 0], '초코라테': [9, 2, 0, 6]}


def cosine(a, b):
    """코사인 유사도: cos θ = (a · b) / (‖a‖ ‖b‖)"""
    return (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))


# ① 내적 — 같은 자리끼리 곱해서 모두 더합니다: a · b = Σᵢ aᵢ bᵢ
print('[1] 내적')
a = np.array([1.0, 2.0, 2.0])
b = np.array([2.0, 1.0, 2.0])
total = 0.0
for ai, bi in zip(a, b):
    total = total + ai * bi
print('for 문         :', total)
print('np.sum(a * b)  :', np.sum(a * b))
print('a @ b          :', a @ b)
print('np.dot(a, b)   :', np.dot(a, b))

# ② 각도 — 코사인을 구한 뒤 arccos 로 되돌립니다.
print('[2] 각도')
c = cosine(a, b)
# 반올림 때문에 1 을 조금 넘을 수 있어 -1 ~ 1 로 잘라 둡니다.
theta = np.degrees(np.arccos(np.clip(c, -1, 1)))
print('코사인 {:.4f}  각도 {:.2f}도'.format(c, theta))

# 내적이 0 이면 두 벡터는 직각으로 만납니다(직교).
p = np.array([1.0, 2.0])
q = np.array([-2.0, 1.0])
print('(1, 2) · (-2, 1) =', p @ q)

# ③ 길이를 10배로 늘리면 내적은 변하고 코사인은 그대로입니다.
print('[3] 길이를 뺀 닮음')
print('내적   {:.4f} → {:.4f}'.format(a @ b, (10 * a) @ b))
print('코사인 {:.4f} → {:.4f}'.format(cosine(a, b), cosine(10 * a, b)))

# ④ 카페라테와 닮은 음료를 순위로 매깁니다.
print('[4] 카페라테와 닮은 정도')
query = np.array(DRINKS['카페라테'], dtype=float)
rows = []
for name, taste in DRINKS.items():
    d = np.array(taste, dtype=float)
    rows.append((cosine(query, d), query @ d, name))
for cos, dot, name in sorted(rows, reverse=True):     # 코사인이 큰 것부터
    print('코사인 {:.4f}  내적 {:5.1f}  {}'.format(cos, dot, name))

# ⑤ 모든 짝을 한 번에 — 길이를 1 로 맞춘 표끼리 곱합니다.
print('[5] 코사인 유사도 표')
X = np.array(list(DRINKS.values()), dtype=float)
U = X / np.linalg.norm(X, axis=1, keepdims=True)      # 행마다 길이를 1 로
S = U @ U.T                                           # Sᵢⱼ = uᵢ · uⱼ
print(list(DRINKS))
print(S)
print('대각선이 모두 1 인가:', bool(np.allclose(np.diag(S), 1.0)))

print('확인: 카페라테와 가장 닮은 다른 음료가 바닐라라테인지, 표의 둘째 줄(카페라테)이 [4]의 순위와 같은 값인지 보세요.')

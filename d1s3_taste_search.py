# 확장 — 맛을 말하면 가까운 음료를 찾아 주는 작은 검색기
# 임베딩 검색의 뼈대와 같습니다. 여기서는 맛 벡터를 사람이 직접 적었습니다.
import numpy as np

DRINKS = {'아메리카노': [1, 8, 3, 0], '카페라테': [3, 5, 1, 7], '바닐라라테': [7, 4, 1, 7],
          '레몬에이드': [6, 0, 8, 0], '초코라테': [9, 2, 0, 6]}
names = list(DRINKS)
X = np.array(list(DRINKS.values()), dtype=float)
# 자료 쪽은 미리 길이를 1 로 맞춰 둡니다. 질문이 올 때마다 다시 하지 않아도 됩니다.
U = X / np.linalg.norm(X, axis=1, keepdims=True)


def search(query, k=2):
    """질문 벡터와 코사인 유사도가 큰 음료 k 개를 돌려줍니다."""
    q = np.array(query, dtype=float)
    length = np.linalg.norm(q)
    if length == 0:                      # 영벡터에는 방향이 없습니다
        return []
    scores = U @ (q / length)            # 음료마다 내적 한 번 = 코사인 유사도
    order = np.argsort(-scores)[:k]      # 큰 것부터 k 개의 번호
    return [(names[i], round(float(scores[i]), 4)) for i in order]


# 질문 세 가지 — [단맛, 쓴맛, 신맛, 우유]
QUESTIONS = {'달고 부드러운 것': [8, 1, 0, 7],
             '새콤한 것': [3, 0, 9, 0],
             '쌉쌀한 것': [0, 9, 1, 0]}
for text, query in QUESTIONS.items():
    print(text, query, '→', search(query))

# 질문의 크기를 바꿔도 순위와 점수가 같습니다.
print('10배로 키운 질문 →', search([80, 10, 0, 70]))
# 비어 있는 질문은 따로 처리합니다.
print('모두 0 인 질문   →', search([0, 0, 0, 0]))

print('확인: 질문을 10배로 키워도 첫 줄과 점수가 같은지 보세요.')

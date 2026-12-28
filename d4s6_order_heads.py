# 확장 — 어텐션은 순서를 모른다 · 머리 둘로 나눠 보기
import numpy as np


def attention(Q, K, V):
    """softmax(Q Kᵀ / √d_k) V"""
    S = Q @ K.T / np.sqrt(K.shape[1])
    e = np.exp(S - S.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True) @ V


# 토큰 4개, 칸 6개짜리 입력과 가중치 행렬 — 모두 난수로 만든 연습용 숫자입니다.
rng = np.random.default_rng(7)
X = rng.standard_normal((4, 6))
WQ, WK, WV = (rng.standard_normal((6, 6)) for _ in range(3))

# ① Q, K, V 는 같은 입력에 서로 다른 가중치를 곱한 것입니다.
out = attention(X @ WQ, X @ WK, X @ WV)
print('X', X.shape, '→ 출력', out.shape)

# ② 입력의 순서를 바꾸면 출력도 똑같이 순서만 바뀝니다.
order = [2, 0, 3, 1]
moved = X[order]
out_moved = attention(moved @ WQ, moved @ WK, moved @ WV)
print('출력도 순서만 바뀌었는가        :', bool(np.allclose(out_moved, out[order])))

# ③ 자리마다 다른 벡터를 더하면 이제 순서를 구별합니다.
place = rng.standard_normal((4, 6))
a = X + place
b = moved + place                        # 자리 벡터는 그 자리에 그대로 둡니다
out_a = attention(a @ WQ, a @ WK, a @ WV)
out_b = attention(b @ WQ, b @ WK, b @ WV)
print('자리 벡터를 더해도 순서만 바뀌는가:', bool(np.allclose(out_b, out_a[order])))

# ④ 머리 둘 — 6칸을 3칸씩 나눠 따로 계산하고 다시 이어 붙입니다.
Q, K, V = X @ WQ, X @ WK, X @ WV
heads = [attention(Q[:, s], K[:, s], V[:, s]) for s in (slice(0, 3), slice(3, 6))]
joined = np.concatenate(heads, axis=1)   # Concat(head₁, head₂)
WO = rng.standard_normal((6, 6))
print('머리 하나', heads[0].shape, '→ 이어 붙임', joined.shape, '→ 마지막 가중치 뒤', (joined @ WO).shape)

print('확인: 첫째 물음은 True, 둘째 물음은 False 인지 보세요.')

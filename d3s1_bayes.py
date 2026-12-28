# 3부 1교시 — 확률을 세어 보고, 베이즈 정리로 방향을 뒤집습니다
# 검사 문제의 숫자는 모두 지어낸 것입니다.
import numpy as np

np.set_printoptions(precision=4, suppress=True)

# (1) 표본공간: 주사위 두 개를 던져 나올 수 있는 36가지를 모두 만듭니다.
#     고르게 나온다고 보면 P(A) = (A 에 드는 칸 수) / (전체 칸 수) 입니다.
first, second = np.meshgrid(np.arange(1, 7), np.arange(1, 7), indexing='ij')
total = first + second


# 참 · 거짓 표의 평균 = 참인 칸의 비율 = 확률
def prob(event):
    return np.mean(event)


A = first == 6            # 사건 A: 첫 주사위가 6
B = total >= 9            # 사건 B: 합이 9 이상
C = second % 2 == 0       # 사건 C: 둘째 주사위가 짝수

print('1. 주사위 두 개, 모두 {}가지'.format(total.size))
print('P(A) = {:.4f}   P(B) = {:.4f}   P(A∩B) = {:.4f}'.format(prob(A), prob(B), prob(A & B)))
# 덧셈 규칙: P(A∪B) = P(A) + P(B) − P(A∩B)
print('P(A∪B) 세기 {:.4f} · 식 {:.4f}'.format(prob(A | B), prob(A) + prob(B) - prob(A & B)))

# (2) 조건부확률: P(A|B) = P(A∩B) / P(B) — B 인 칸만 남기고 다시 셉니다.
print('P(A|B) = {:.4f}   P(B|A) = {:.4f}'.format(prob(A & B) / prob(B), prob(A & B) / prob(A)))
print('B 인 칸만 남겨 센 P(A|B) = {:.4f}'.format(np.mean(A[B])))

# (3) 독립: P(A∩C) = P(A)·P(C) 이면 독립입니다.
print('A, C: P(A∩C) = {:.4f} · P(A)P(C) = {:.4f} · 독립 {}'.format(
    prob(A & C), prob(A) * prob(C), bool(np.isclose(prob(A & C), prob(A) * prob(C)))))
print('A, B: P(A∩B) = {:.4f} · P(A)P(B) = {:.4f} · 독립 {}'.format(
    prob(A & B), prob(A) * prob(B), bool(np.isclose(prob(A & B), prob(A) * prob(B)))))

# (4) 품질 검사 문제 — 1만 개로 세어 봅니다. 난수 없이 비율대로 나눕니다.
N = 10000
P_BAD = 0.01              # 불량률 P(불량)
P_POS_BAD = 0.90          # 불량을 잡아낼 확률 P(경고|불량)
P_NEG_GOOD = 0.95         # 정상을 정상이라 할 확률 P(통과|정상)

bad = N * P_BAD
good = N - bad
bad_pos = bad * P_POS_BAD
good_pos = good * (1 - P_NEG_GOOD)
print()
print('2. 제품 1만 개를 검사하면')
print('불량 {:.0f}개 → 경고 {:.0f}개, 통과 {:.0f}개'.format(bad, bad_pos, bad - bad_pos))
print('정상 {:.0f}개 → 경고 {:.0f}개, 통과 {:.0f}개'.format(good, good_pos, good - good_pos))
print('경고 {:.0f}개 가운데 진짜 불량 {:.0f}개 → {:.4f}'.format(
    bad_pos + good_pos, bad_pos, bad_pos / (bad_pos + good_pos)))


# (5) 같은 계산을 식으로: P(불량|경고) = P(경고|불량)·P(불량) / P(경고)
def bayes(prior, hit, false_alarm):
    evidence = hit * prior + false_alarm * (1 - prior)   # 전체확률 P(경고)
    return hit * prior / evidence


false_alarm = 1 - P_NEG_GOOD
post = bayes(P_BAD, P_POS_BAD, false_alarm)
print()
print('3. 베이즈 정리')
print('P(경고) = {:.4f}'.format(P_POS_BAD * P_BAD + false_alarm * (1 - P_BAD)))
print('P(불량|경고) = {:.4f}'.format(post))
# 통과했을 때의 불량 확률: 잡아낼 확률 대신 놓칠 확률을 넣습니다.
print('P(불량|통과) = {:.5f}'.format(bayes(P_BAD, 1 - P_POS_BAD, P_NEG_GOOD)))

# (6) 사전확률(불량률)만 바꿔 봅니다. 검사기의 성능은 그대로입니다.
for prior in [0.01, 0.10, 0.50]:
    print('불량률 {:.2f} → P(불량|경고) = {:.4f}'.format(prior, bayes(prior, P_POS_BAD, false_alarm)))

# (7) 두 번째 검사도 경고면: 첫 결과가 새 사전확률이 됩니다(두 검사가 조건부 독립일 때만).
print('두 번 연속 경고 → {:.4f}'.format(bayes(post, P_POS_BAD, false_alarm)))

# (8) 난수로 제품 10만 개를 만들어 검사해 봅니다. 센 비율이 식에 가까운지 봅니다.
rng = np.random.default_rng(7)
M = 100000
is_bad = rng.random(M) < P_BAD
# 불량이면 0.90, 정상이면 0.05 의 확률로 경고가 울립니다.
alarm = rng.random(M) < np.where(is_bad, P_POS_BAD, false_alarm)
print()
print('4. 난수로 10만 개: 경고 가운데 불량의 비율 {:.3f}'.format(np.mean(is_bad[alarm])))
print('확인: 1만 개로 센 비율과 베이즈 정리의 값이 같고, 난수의 비율은 그 가까이에 있습니다')

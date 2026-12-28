# 확장 — 작은 수를 많이 곱하면 사라지고, 로그로 더하면 남습니다
import numpy as np

# 0.01 을 여러 번 곱합니다. 확률을 이어 곱하는 상황을 흉내 낸 것입니다.
p = 0.01
print('횟수   그대로 곱하기      로그로 더하기')
for count in [10, 50, 100, 150, 200]:
    values = np.full(count, p)          # p 가 count 개 든 배열
    # Πᵢ pᵢ : 그대로 곱합니다
    product = np.prod(values)
    # Σᵢ ln pᵢ : 로그를 취해 더합니다
    log_sum = np.sum(np.log(values))
    print('{:4d}   {:<16.3e}   {:10.2f}'.format(count, product, log_sum))

# 두 방법은 원래 같은 값을 가리킵니다: ln(Π pᵢ) = Σ ln pᵢ
values = np.full(10, p)
print('10번일 때 ln(곱)   = {:.4f}'.format(np.log(np.prod(values))))
print('10번일 때 로그의 합 = {:.4f}'.format(np.sum(np.log(values))))

# 컴퓨터의 실수가 나타낼 수 있는 가장 작은 크기에는 한계가 있습니다.
product_200 = np.prod(np.full(200, p))
print('200번 곱한 값이 정확히 0 인가:', bool(product_200 == 0.0))

# 비교에도 로그가 낫습니다. 0.01 을 200번과 0.02 를 200번 가운데 무엇이 더 큰가?
a = np.prod(np.full(200, 0.01))
b = np.prod(np.full(200, 0.02))
print('곱으로 비교: 둘 다 0 이라 같아 보이는가:', bool(a == b))
log_a = np.sum(np.log(np.full(200, 0.01)))
log_b = np.sum(np.log(np.full(200, 0.02)))
print('로그로 비교: {:.2f} < {:.2f}'.format(log_a, log_b))

print('확인: 곱은 0 이 되어 비교할 수 없지만 로그의 합은 크고 작음이 그대로 남습니다.')

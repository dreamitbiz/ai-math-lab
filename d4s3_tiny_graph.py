# 확장 — 계산을 기록해 두었다가 스스로 뒤로 가는 작은 계산 그래프
import numpy as np


class Node:
    """숫자 하나를 담은 마디. 어디서 왔는지와 이 마디의 기울기를 함께 기억합니다."""

    def __init__(self, value, parents=()):
        self.value = float(value)
        self.parents = parents           # (앞 마디, 곱해 줄 기울기) 의 묶음
        self.grad = 0.0                  # ∂L/∂(이 마디)

    def __add__(self, other):
        # 더하기: 양쪽에 1 을 곱해 전달
        return Node(self.value + other.value, ((self, 1.0), (other, 1.0)))

    def __mul__(self, other):
        # 곱하기: 상대편 값을 곱해 전달
        return Node(self.value * other.value, ((self, other.value), (other, self.value)))

    def sigmoid(self):
        # 활성화: σ(1 − σ) 를 곱해 전달
        s = 1 / (1 + np.exp(-self.value))
        return Node(s, ((self, s * (1 - s)),))


def backward(last):
    """마지막 마디에서 출발해 앞쪽으로 기울기를 나눠 줍니다."""
    order, seen = [], set()

    def visit(node):                     # 앞 마디를 먼저 적어 순서를 만듭니다
        if id(node) not in seen:
            seen.add(id(node))
            for parent, _ in node.parents:
                visit(parent)
            order.append(node)

    visit(last)
    # 손실을 손실로 미분하면 1 입니다.
    last.grad = 1.0
    for node in reversed(order):         # 만든 순서의 거꾸로
        for parent, local in node.parents:
            parent.grad += node.grad * local     # 덮어쓰지 않고 더합니다


# ① 갈라지는 값: f = x · x + x, x = 3 → 7
x = Node(3)
f = x * x + x
backward(f)
print('f = {:.0f}, df/dx = {:.0f}'.format(f.value, x.grad))

# ② 교시 코드의 뉴런 두 개와 같은 숫자
# 빼기는 음수를 더하는 것으로 대신합니다.
x, minus_t = Node(2), Node(-2)
w1, b1, w2, b2 = Node(0.5), Node(-1), Node(4), Node(1)
# 평범한 식처럼 적어도 마디마다 기록이 남습니다.
h = (w1 * x + b1).sigmoid()
error = w2 * h + b2 + minus_t            # ŷ − t
L = error * error
backward(L)
print('L = {:.2f}'.format(L.value))
for name, node in [('w1', w1), ('b1', b1), ('w2', w2), ('b2', b2)]:
    print('∂L/∂{} = {:.4f}'.format(name, node.grad))

print('확인: 네 기울기가 교시 코드의 [4] 와 같은지 보세요.')

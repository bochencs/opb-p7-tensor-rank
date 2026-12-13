import json
from pathlib import Path

import sympy as sp
from matrices import schemes


ROOT = Path(__file__).resolve().parent
CARTAN = sp.Matrix([[2, -1], [-1, 2]])
COMPACT_GRADES = [4, 4, 1, 5, 2, 6, 3, 7]
OCTONION_GRADES = [0, 1, 2, 4, 3, 6, 7, 5]
COMPACT = [
    (0, 2, 3, 1), (0, 4, 5, 1), (1, 4, 5, 1), (1, 6, 7, 1),
    (2, 4, 6, -1), (2, 5, 7, -1), (3, 4, 7, 1), (3, 5, 6, -1),
]
SPLIT = [
    (0, 2, 6, 1), (0, 3, 4, 1), (1, 2, 5, -1),
    (1, 4, 6, 1), (1, 4, 7, 1), (3, 5, 7, 1),
]
SEEDS = [
    (8, [-3, -4, -6, 12, 6, -6, 6, -6], [-1, 0, 2, 0, -2, 2, 2, -2],
     [-3, -4, -2, -4, 4, 4, 0, 0], 24),
    (8, [0, 2, 6, -6, -3, -3, -3, -3], [0, -2, -2, -2, -1, 1, 3, -3],
     [3, 6, 0, 6, 3, 3, 3, 3], 18),
    (4, [0, 0, 1, 0, -1, 0, 1, 0], [0, 1, 0, -1, 0, 1, 0, 1],
     [-3, -4, 0, 4, 0, 2, 0, -2], 1),
    (1, [1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0, 0],
     [0, 0, -1, 0, 0, 0, 0, 0], 1),
    (1, [0, 0, 0, 0, 0, 0, 1, 0], [0, 0, 1, 0, 0, 0, 0, 0],
     [0, 0, 0, 0, -4, 0, 0, 0], 1),
]


def signs(grades, mask):
    return sp.diag(*[(-1) ** (mask & grade).bit_count() for grade in grades])


def alternating(triples):
    matrix = sp.zeros(64, 8)
    for first, second, third, coefficient in triples:
        for _ in range(3):
            matrix[8 * first + second, third] = coefficient
            matrix[8 * second + first, third] = -coefficient
            first, second, third = second, third, first
    return matrix


def flatten(terms):
    return sum((sp.kronecker_product(left, right) * out.T
                for left, right, out in terms), sp.zeros(64, 8))


def read_pairs(name):
    pairs = []
    for line in (ROOT / (name + '.txt')).read_text().splitlines():
        row = list(map(int, line.split()))
        pairs.append((sp.Matrix(row[:8]), sp.Matrix(row[8:])))
    return pairs


def recover(name, target):
    pairs = read_pairs(name)
    products = sp.Matrix.hstack(*(sp.kronecker_product(*pair) for pair in pairs))
    pivots = list(products.T.rref()[1])
    outputs = products[pivots, :].inv() * target[pivots, :]
    if products * outputs != target:
        raise ArithmeticError(f'Incorrect {name} factorization')
    return [(left, right, outputs[index, :].T)
            for index, (left, right) in enumerate(pairs)]


def compact():
    terms = []
    for size, left, right, out, divisor in SEEDS:
        for mask in range(size):
            action = signs(COMPACT_GRADES, mask)
            terms.append((action * sp.Matrix(left), action * sp.Matrix(right),
                          action * sp.Matrix(out) / (size * divisor)))
    if flatten(terms) != alternating(COMPACT):
        raise ArithmeticError('Incorrect compact orbit')
    change = sp.diag(CARTAN, sp.eye(6))
    output = sp.diag(2, 2, sp.eye(6))
    return [(change * left, change * right, output * out) for left, right, out in terms]


def split():
    change = sp.diag(sp.eye(6), CARTAN)
    output = sp.eye(8)[[2, 4, 0, 5, 1, 3, 6, 7], :]
    return [(change * left, change * right, output * out)
            for left, right, out in recover('split', alternating(SPLIT))]


def correction():
    matrix = sp.zeros(64, 8)
    for offset in range(7):
        first, second, third = [1 + (offset + shift) % 7 for shift in (0, 1, 3)]
        for _ in range(3):
            matrix[8 * first + second, third] = 1
            first, second, third = second, third, first
    return matrix


def octonion():
    terms = []
    for mask in range(8):
        vector = signs(OCTONION_GRADES, mask) * sp.ones(8, 1)
        out = vector.copy()
        out[0] = -1
        terms.append((vector, vector, out / 8))
    unit = sp.eye(8)[:, 0]
    terms.append((unit, unit, 2 * unit))
    terms.extend((right, left, -2 * out)
                 for left, right, out in recover('correction', correction()))
    return terms


def encode(terms):
    return [[[int(value) if value.is_Integer else str(value) for value in vector]
             for vector in term] for term in terms]


def certificate():
    results = {name: encode(generate()) for name, generate in
               [('sl3', split), ('su3', compact), ('octonion', octonion)]}
    results.update(schemes())
    return results


if __name__ == '__main__':
    destination = ROOT / 'submission' / 'decomp.json'
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(certificate(), separators=(',', ':')) + '\n')

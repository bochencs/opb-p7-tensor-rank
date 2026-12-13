"""Verify a real existence bound, not a rational decomposition."""
from fractions import Fraction
from itertools import product
from pathlib import Path


def system():
    grades = (0, 1, 2, 0, 3, 2, 3, 1)
    target = {}
    for axis in range(8):
        target[0, axis, axis] = target[axis, 0, axis] = 1
        if axis:
            target[axis, axis, 0] = -1
    for start in range(7):
        triple = [1 + (start + offset) % 7 for offset in (0, 1, 3)]
        for shift in range(3):
            left, right, out = triple[shift:] + triple[:shift]
            target[left, right, out] = 1
            target[right, left, out] = -1
    if len(target) != 64 or any(grades[left] ^ grades[right] ^ grades[out]
                                for left, right, out in target):
        raise ValueError('inconsistent grading')
    for left, right, out in product(range(8), repeat=3):
        if grades[left] ^ grades[right] ^ grades[out] == 0:
            yield target.get((left, right, out), 0), [
                (base + left, base + 8 + right, base + 16 + out)
                for base in range(0, 144, 24)]


def approximate_inverse(jacobian, scale):
    size = len(jacobian)
    rows = [[value / scale**2 for value in row] +
            [float(idx == col) for col in range(size)]
            for idx, row in enumerate(jacobian)]
    columns = list(range(144))
    pivots = []
    for pivot in range(size):
        _, best, column = max((abs(rows[idx][col]), idx, col)
                              for idx in range(pivot, size) for col in columns)
        rows[pivot], rows[best] = rows[best], rows[pivot]
        columns.remove(column)
        pivots.append(column)
        divisor = rows[pivot][column]
        rows[pivot] = [value / divisor for value in rows[pivot]]
        for idx, row in enumerate(rows):
            if idx != pivot:
                factor = row[column]
                rows[idx] = [value - factor * other for value, other in zip(row, rows[pivot])]
    inverse = [[0] * size for _ in range(144)]
    for idx, column in enumerate(pivots):
        inverse[column] = [round(value * scale) for value in rows[idx][144:]]
    return inverse


def verify():
    scale = 10**15
    center = list(map(int, Path(__file__).with_name('center.txt').read_text().split()))
    if len(center) != 144:
        raise ValueError('wrong center length')
    jacobian = []
    residual = 0
    for target, terms in system():
        row = [0] * 144
        value = -target * scale**3
        for left, right, out in terms:
            value += center[left] * center[right] * center[out]
            row[left] = center[right] * center[out]
            row[right] = center[left] * center[out]
            row[out] = center[left] * center[right]
        jacobian.append(row)
        residual = max(residual, abs(value))
    size = len(jacobian)
    if size != 128:
        raise ValueError('wrong number of equations')
    inverse = approximate_inverse(jacobian, scale)
    defect = 0
    for idx, row in enumerate(jacobian):
        entries = [(value, inverse[col]) for col, value in enumerate(row) if value]
        total = sum(abs(sum(value * vector[col] for value, vector in entries)
                        - (idx == col) * scale**3) for col in range(size))
        defect = max(defect, total)
    norm = Fraction(max(sum(map(abs, row)) for row in inverse), scale)
    magnitude = Fraction(max(map(abs, center)), scale)
    radius = Fraction(1, 10**11)
    displacement = radius * norm
    contraction = Fraction(defect, scale**3) + 18 * displacement * (2*magnitude + displacement) * norm
    residual = Fraction(residual, scale**3)
    if contraction >= 1 or residual + contraction * radius >= radius:
        raise ValueError('contraction certificate failed')
    print(f'Real octonion rank <= 24: residual {float(residual):.5g}, '
          f'inverse norm {float(norm):.5g}, contraction bound {float(contraction):.5g}')


if __name__ == '__main__':
    verify()

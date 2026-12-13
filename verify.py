"""Independent exact verification of the seven rational multiplication tables."""
import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DIGEST = '70b0d6f63e28791175fb70f4f3fa454ff02ceb75c72dfd54d4ceb2e34b85cb7f'
COUNTS = dict(octonion=26, su3=22, sl3=19, m2c=20, m2h=56, m4r=49, m3c=69)


def brackets(compact):
    diagonal = [[(row, row, int(compact), 1), (row+1, row+1, int(compact), -1)]
                for row in range(2)]
    if compact:
        basis = diagonal + [[(row, col, phase, 1), (col, row, phase, 2*phase-1)]
                            for row, col in [(0, 1), (0, 2), (1, 2)] for phase in range(2)]
    else:
        basis = [[(row, col, 0, 1)] for row, col in product(range(3), repeat=2)
                 if row != col] + diagonal
    table = {}
    for left, right in product(range(8), repeat=2):
        matrix = {}
        for first, second, sign in [(left, right, 1), (right, left, -1)]:
            for (row, mid, phase, value), (other, col, shift, factor) in product(basis[first], basis[second]):
                if mid == other:
                    key = row, col, phase ^ shift
                    matrix[key] = matrix.get(key, 0) + sign*value*factor*(-1 if phase and shift else 1)
        for out, entries in enumerate(basis):
            row, col, phase, sign = entries[-1] if entries is diagonal[1] else entries[0]
            coefficient = sign*matrix.get((row, col, phase), 0)
            if coefficient:
                table[left, right, out] = coefficient
        restored = {}
        for out, entries in enumerate(basis):
            for row, col, phase, value in entries:
                key = row, col, phase
                restored[key] = restored.get(key, 0) + value*table.get((left, right, out), 0)
        if any(matrix.get(key, 0) != restored.get(key, 0) for key in matrix.keys() | restored.keys()):
            raise ArithmeticError('bracket outside basis')
    return table


def units(degree):
    pairs = {(0, axis): (axis, 1) for axis in range(degree)}
    for axis in range(1, degree):
        pairs[axis, 0] = axis, 1
        pairs[axis, axis] = 0, -1
    lines = {1: [], 2: [], 4: [(1, 2, 3)],
             8: [(1, 2, 4), (2, 3, 5), (3, 4, 6), (4, 5, 7), (5, 6, 1), (6, 7, 2), (7, 1, 3)]}
    for first, second, third in lines[degree]:
        for _ in range(3):
            pairs[first, second] = third, 1
            pairs[second, first] = third, -1
            first, second, third = second, third, first
    if len(pairs) != degree**2:
        raise ArithmeticError('incomplete multiplication table')
    return pairs


def target(name):
    if name in ('su3', 'sl3'):
        return 8, brackets(name == 'su3')
    size, degree = dict(octonion=(1, 8), m2c=(2, 2), m2h=(2, 4), m4r=(4, 1), m3c=(3, 2))[name]
    pairs = units(degree)
    length = size**2*degree
    table = {}
    for left, right in product(range(length), repeat=2):
        first, phase = divmod(left, degree)
        second, shift = divmod(right, degree)
        if first % size == second // size:
            axis, sign = pairs[phase, shift]
            table[left, right, degree*(first//size*size + second % size)+axis] = sign
    return length, table


def rational(value):
    if type(value) is int and len(str(abs(value))) <= 60:
        return Fraction(value)
    if type(value) is str and len(value) <= 60 and re.fullmatch(r'-?(0|[1-9][0-9]*)(/[1-9][0-9]*)?', value):
        return Fraction(value)
    raise ValueError('invalid rational coefficient')


def verify(name, terms):
    length, expected = target(name)
    if type(terms) is not list or len(terms) != COUNTS[name] or len(terms) > length**2:
        raise ValueError(f'{name}: invalid term count')
    common = 1
    actual = {}
    for term in terms:
        if type(term) is not list or len(term) != 3:
            raise ValueError(f'{name}: malformed term')
        factors = []
        divisor = 1
        for vector in term:
            if type(vector) is not list or len(vector) != length:
                raise ValueError(f'{name}: invalid vector')
            values = list(map(rational, vector))
            denominator = math.lcm(*(entry.denominator for entry in values))
            if denominator > 10**12:
                raise ValueError(f'{name}: vector denominator limit')
            divisor *= denominator
            factors.append([(axis, entry) for axis, entry in enumerate(values) if entry])
        common = math.lcm(common, divisor)
        if common.bit_length() > 1024:
            raise ValueError(f'{name}: track denominator limit')
        for (left, first), (right, second), (out, third) in product(*factors):
            key = left, right, out
            actual[key] = actual.get(key, 0) + first*second*third
    for key in product(range(length), repeat=3):
        if actual.get(key, 0) != expected.get(key, 0):
            raise ArithmeticError(f'{name}: mismatch at {key}')
    print(f'{name}: {len(terms)} terms, {length**3} exact entries')


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('duplicate key')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checker', type=Path)
    args = parser.parse_args()
    folder = ROOT / 'submission'
    path = folder / 'decomp.json'
    if list(folder.iterdir()) != [path] or path.is_symlink() or not path.is_file() or path.stat().st_size > 8*2**20:
        raise ValueError('unexpected submission layout or size')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError('SHA-256 mismatch')
    print('SHA-256:', DIGEST)
    data = json.loads(raw.decode('utf-8'), object_pairs_hook=unique)
    if type(data) is not dict or data.keys() != COUNTS.keys():
        raise ValueError('unexpected track set')
    for name, terms in data.items():
        verify(name, terms)
    if args.checker:
        result = subprocess.run([sys.executable, '-B', str(args.checker.resolve(strict=True)), str(folder)],
                                capture_output=True, text=True, check=True)
        print(result.stdout, end='')
        verdict = json.loads(result.stdout.splitlines()[-1])
        if verdict['valid'] is not True or verdict['ranks'] != COUNTS:
            raise ValueError('unexpected checker verdict')


if __name__ == '__main__':
    main()

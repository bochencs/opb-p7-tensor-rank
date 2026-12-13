from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import sympy as sp

import build
from correct import correction, simplify
from lift import model_for
from refine import Orbit


def prepare():
    scratch = Path('scratch')
    scratch.mkdir(exist_ok=True)
    for name, matrix in [('compact', build.alternating(build.COMPACT)),
                         ('split', build.alternating(build.SPLIT)),
                         ('correction', build.correction())]:
        with (scratch / name).open('w') as stream:
            if name == 'compact':
                print(*build.COMPACT_GRADES, file=stream)
            np.savetxt(stream, np.array(matrix, dtype=int), fmt='%d')


def check_pairs(point, name):
    reference = build.read_pairs(name)
    for term, pair in zip(point.reshape(-1, 3, 8), reference, strict=True):
        for vector, expected in zip(term[:2], pair):
            lifted = sp.Matrix([Fraction(value).limit_denominator(10000) for value in vector])
            if lifted.is_zero_matrix or sp.Matrix.hstack(lifted, sp.Matrix(expected)).rank() != 1:
                raise ArithmeticError(f'Different numerical branch for {name}')
    print(f'{name}: recovered {len(reference)} rational input pairs')


def replay():
    orbit = Orbit('scratch/compact-888411-61386.4')
    for term, (_, left, right, out, divisor) in zip(orbit.data.reshape(-1, 3, 8), build.SEEDS, strict=True):
        lifted = [sp.Matrix([Fraction(value).limit_denominator(10000) for value in vec]) for vec in term]
        expected = sp.kronecker_product(sp.Matrix(left), sp.Matrix(right)) * sp.Matrix(out).T / divisor
        if sp.kronecker_product(*lifted[:2]) * lifted[2].T != expected:
            raise ArithmeticError('Different numerical branch for compact')
    print('compact: recovered five rational orbit seeds')
    model = model_for(35)
    point, free = model.data.copy(), model.free.copy()
    for index, value in [(9, -1), (14, -1), (31, -.5), (55, .5)]:
        point[index] = value
        free[index] = False
        point, error = model.fit(point, free)
        if error > 1e-10:
            raise ArithmeticError('Split gauge fit did not converge')
    check_pairs(point, 'split')
    check_pairs(simplify(correction(17, 20633), 20633), 'correction')


if __name__ == '__main__':
    if sys.argv[1:] == ['prepare']:
        prepare()
    elif sys.argv[1:] == ['lift']:
        replay()
    else:
        raise SystemExit('Usage: python replay.py prepare|lift')

"""Replay the five-orbit search from the numerical run recorded in the log."""
from fractions import Fraction
from math import lcm
from pathlib import Path

import numpy as np
from scipy.linalg import null_space, qr
from scipy.optimize import least_squares

from research.snap import system
from matrices import COMPLEX_SEEDS


BASIS = np.array([[1, 0, 0, 1], [0, 1, 1, 0], [1, 0, 0, -1], [0, 1, -1, 0]])
INITIAL = np.array([3, 3, 2])
TARGET = np.array([3/5, 4, 54/29])


def constraints(params):
    left, right, last = params
    mapping = (np.eye(120).reshape(120, 5, 3, 4, 2) @ np.array([1, -1j])) @ BASIS
    first, second = mapping[:, 0, 0].T, mapping[:, 0, 1].T
    return np.stack([first[0].real, left*first[1].imag-first[1].real,
                     first[2].imag+right*first[2].real, second[0].imag-last*second[0].real,
                     second[3].imag])


def specialize(evaluate, point):
    fixed = constraints(INITIAL)
    gauge = null_space(np.vstack([evaluate(point)[1], fixed]), rcond=1e-9).T

    def residual(vector):
        return np.r_[evaluate(vector)[0], fixed@vector, gauge@(vector-point)]

    def jacobian(vector):
        return np.vstack([evaluate(vector)[1], fixed, gauge])

    fit = least_squares(residual, point, jac=jacobian, method='lm', max_nfev=150,
                        gtol=1e-13, ftol=1e-13, xtol=1e-13)
    if fit.cost > 1e-19:
        raise ArithmeticError('initial specialization failed')
    return fit.x.astype(complex)


def follow(evaluate, point, branch):
    direction = TARGET-INITIAL
    jump = .35j*np.random.default_rng(branch).uniform(-1, 1, 3)*np.maximum(1, abs(direction))

    def path(time):
        return constraints(INITIAL+time*direction+4*time*(1-time)*jump)

    time, step = 0, .015
    for _ in range(500):
        new = min(time+step, 1.)
        fixed = path(new)
        jacobian = evaluate(point)[1]
        subset = qr(jacobian.T, pivoting=True)[2][:102]
        gauge = null_space(np.vstack([jacobian[subset], path(time)]), rcond=1e-10).conj().T
        if len(gauge) != 13:
            return None
        trial = point.copy()
        for attempt in range(10):
            residual, jacobian = evaluate(trial)
            loss = max(np.linalg.norm(residual), np.linalg.norm(fixed@trial))
            if loss < 1e-10:
                break
            matrix = np.vstack([jacobian[subset], fixed, gauge])
            trial -= np.linalg.solve(matrix, np.r_[residual[subset], fixed@trial, np.zeros(13)])
            if np.linalg.norm(trial-point) > .28*np.linalg.norm(point):
                break
        if loss >= 1e-10:
            step /= 2
            if step < 1e-7:
                return None
            continue
        point, time = trial, new
        step *= 1.45 if attempt < 6 else .9
        if time == 1:
            return point
    return None


def normalize(point):
    forms = (point.reshape(5, 3, 4, 2).swapaxes(2, 3) @ BASIS).swapaxes(2, 3)
    first = forms[0, 0, 0, 1]/forms[0, 0, 1, 0] * 21/17
    second = forms[0, 0, 0, 1]/forms[0, 0, 2, 0] * 7/17
    third = forms[0, 1, 0, 0]/forms[0, 1, 1, 0] * 1170/493
    forms[:, 0] *= np.array([1, first, second, first*second])[:, None]
    forms[:, 1] *= np.array([1, third, 1/first, third/first])[:, None]
    forms[:, 2] *= np.array([1, 1/third, 1/second, 1/(second*third)])[:, None]
    vectors = forms.reshape(15, 8)
    vectors /= vectors[np.arange(15), abs(vectors).argmax(axis=1), None]
    if abs(vectors.imag).max() > 1e-6:
        raise ArithmeticError('nonreal endpoint')
    for vector in vectors.real:
        ratios = [Fraction(value).limit_denominator(20000) for value in vector]
        divisor = lcm(*(ratio.denominator for ratio in ratios))
        yield [int(ratio*divisor) for ratio in ratios]


def main():
    line = next(row for row in Path('scratch/mat20').read_text().splitlines() if row.startswith('197 '))
    evaluate = system('m2c', 4, 5)
    seed = specialize(evaluate, np.array(line.split()[2:], float))
    expected = [vector for term in COMPLEX_SEEDS for vector in term[:3]]
    for branch in range(4):
        endpoint = follow(evaluate, seed, branch)
        if endpoint is None:
            continue
        vectors = list(normalize(endpoint))
        if all(found == wanted or found == [-entry for entry in wanted]
               for found, wanted in zip(vectors, expected, strict=True)):
            print(f'Branch {branch}: recovered all 15 primitive vectors up to sign')
            return
    raise ArithmeticError('no matching branch')


if __name__ == '__main__':
    main()

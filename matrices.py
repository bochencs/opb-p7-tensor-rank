from itertools import product
from fractions import Fraction


COMPLEX_SEEDS = [
    ([0, -17, -21, 35, -7, -28, -119, 391],
     [-493, 918, -1170, -702, 9, 189, -221, 0],
     [-3417, 595, -340, 2975, -825, -355, -17, 680], 7197120),
    ([-7, -23, -14, 56, -21, -35, 0, 578],
     [5006, 11205, 13428, -9342, 45, 2268, 2596, 189],
     [2158, 0, -85, 1785, 520, -130, 83, 415], 65885400),
    ([-56, -599, 973, -987, 7, 980, -2905, 14169],
     [289, 0, -18, -378, 45, 27, 29, -54],
     [83, 415, 340, -85, -5, 105, 83, 0], 25099200),
    ([-4, -52, 91, -92, 0, 68, -204, 1105],
     [680, 459, 522, -864, 153, 0, -8, -189],
     [4, -105, -85, 0, -5, -20, -16, 5], 1542240),
    ([140, -33, 805, 231, 595, 0, 2975, 1683],
     [-935, 2295, -1980, -1566, 0, 459, -385, 27],
     [-315, 11, 0, 187, -75, -11, -15, 44], 28274400),
]


def complex_twenty():
    grades = [0, 1, 2, 3, 2, 3, 0, 1]
    terms = []
    for left, right, out, divisor in COMPLEX_SEEDS:
        for mask in range(4):
            signs = [(-1)**(mask & grade).bit_count() for grade in grades]
            first, second, third = [[sign*entry for sign, entry in zip(signs, vector)]
                                    for vector in (left, right, out)]
            terms.append([first, second, [str(Fraction(entry, divisor)) if entry else 0 for entry in third]])
    return terms


def tensor(size, degree):
    result = {}
    for row, mid, col in product(range(size), repeat=3):
        for left, right in product(range(degree), repeat=2):
            sign = 1 if not left or not right or (right-left) % 3 == 1 else -1
            result[(row*size+mid)*degree+left, (mid*size+col)*degree+right,
                   (row*size+col)*degree+(left ^ right)] = sign
    return result


def forms(length, words):
    for word in words.split():
        vector = [0]*length
        sign = 1
        for symbol in word:
            if symbol == '-':
                sign = -1
            else:
                vector[int(symbol)-1] = sign
                sign = 1
        yield vector


def recover(size, degree, left, right):
    import sympy as sp
    length = size*size*degree
    pairs = list(zip(forms(length, left), forms(length, right), strict=True))
    products = sp.Matrix.hstack(*(sp.kronecker_product(sp.Matrix(first), sp.Matrix(second))
                                  for first, second in pairs))
    target = sp.zeros(length**2, length)
    for (first, second, out), sign in tensor(size, degree).items():
        target[first*length+second, out] = sign
    outputs = products.solve_least_squares(target)
    if products*outputs != target:
        raise ArithmeticError('incorrect matrix product forms')
    return [(first, second, list(outputs[row, :])) for row, (first, second) in enumerate(pairs)]


def schemes():
    strassen = recover(2, 1, '14 34 1 4 12 3-1 2-4', '14 1 2-4 3-1 4 12 34')
    gauss = recover(1, 2, '1 2 12', '1 2 12')
    quaternion = recover(1, 4, '1234 1-23-4 12-3-4 1-2-34 1 2 3 4',
                         '1234 1-23-4 12-3-4 1-2-34 1 4 2 3')
    laderman = recover(3, 1,
        '123-4-5-8-9 1-4 5 -145 45 1 -178 -17 78 123-5-6-7-8 8 -389 3-9 3 89 -356 3-6 56 2 6 4 7 9',
        '5 -25 -124-5-6-79 1-25 -12 1 1-36 3-6 -13 6 -134-5-6-78 57-8 5-8 7 -78 67-9 6-9 -79 4 8 3 2 9')
    yield 'm2c', complex_twenty()
    for name, outer, inner in [('m2h', strassen, quaternion),
                               ('m4r', strassen, strassen), ('m3c', laderman, gauss)]:
        terms = []
        for first, second in product(outer, inner):
            term = []
            for large, small in zip(first, second):
                vector = [left*right for left, right in product(large, small)]
                if name == 'm4r':
                    vector = [vector[8*row+4*col+2*low+last]
                              for row, low, col, last in product(range(2), repeat=4)]
                term.append([int(value) if value == int(value) else str(value) for value in vector])
            terms.append(term)
        yield name, terms

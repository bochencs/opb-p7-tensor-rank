# A real upper bound for octonion multiplication

This experiment proves **real tensor rank at most 24** for the specified
octonion product. It does not establish a rational upper bound of 24.
The rational center is not an exact decomposition and is not submitted.

Run `python3 -BOO research/real24.py` from the package root. The only
input is `center.txt`, containing 144 integers with common scale 10^15.
The program uses floating point to propose an approximate right inverse;
all acceptance inequalities use integers and exact fractions. The output
prints rounded diagnostics only after those tests succeed.

## Reduction to 128 equations

Give the basis in order the grades `(0,1,2,0,3,2,3,1)` in the two-bit
group, with addition by XOR. The verifier generates the unit, squares and
seven oriented Fano lines and checks that all nonzero entries satisfy
`g(i) XOR g(j) XOR g(k) = 0`. There are 128 triples satisfying this
condition, including the required zeros.

Read the variables as six triples of eight-vectors `(a,b,c)`. For each
allowed index triple define `F` to be the sum of the six products
`a[i] b[j] c[k]` minus the target. A real zero gives 24 terms: replace
each triple by four triples, one per two-bit character `s`, multiplying
the coordinate of index `i` in each vector by `(-1)^popcount(s AND g(i))`
and additionally dividing the output vector by four. The four signs
average to one on allowed triples and zero on every other triple by
character orthogonality. This recovers all 512 tensor entries.

## Exact contraction test

Use infinity norms and their induced matrix norms. Write `p` for the
center, `J` for the derivative of `F`, and `B` for the proposed 144 by 128
rational right inverse. For `r = 10^-11` consider the real cube
`||y|| <= r` and the map `G(y) = y - F(p + B y)`. Set `d = r ||B||`.
Each Jacobian row has 18 product entries. Each changes by at most
`d (2 ||p|| + d)` on this cube, by expanding the product difference.
Consequently the following is a Lipschitz bound for `G`:

```
q = ||I - J(p) B|| + 18 d (2 ||p|| + d) ||B||.
```

The script verifies `q < 1` and `||F(p)|| + q r < r`. Thus `G` maps the
closed cube into itself and is a contraction. Its fixed point gives a
real zero `p + B y`. This argument requires neither exact inversion nor
any assumption that a small residual is zero. Existence of a real fixed
point does not imply existence of a rational one.

## Discovery

The search minimized the graded residual by damped Gauss–Newton. On the
original Apple Silicon environment the center came from run 6269, with
the six full grade orbits. To repeat the search in a fresh working
directory, set `RESEARCH` to this directory and `CHECKER` to the official
checker path, then run:

```
python3 -B "$RESEARCH/inputs.py" "$CHECKER"
clang++ -std=c++17 -O3 -pthread "$RESEARCH/graded.cpp" -framework Accelerate -o graded
VECLIB_MAXIMUM_THREADS=1 ./graded octonion.in 4 24 8000 750 > candidates.txt
```

Rows contain run number, residual norm, then the flattened vectors. The
center was obtained by rounding the run's entries times 10^15 to integers.
Numerical trajectories can vary by compiler and library. Verification of
the stored center requires neither NumPy nor Accelerate.

## Separate rational starting points

From the package root, use a new output directory, not the submission:

```
python3 -B research/seeds.py "$CHECKER" trial
python3 -B "$CHECKER" trial
```

These independently generated starting points have lengths 30 (octonion),
25 (su3), 20 (sl3), 21 (m2c), 56 (m2h), 49 (m4r), 69 (m3c). They score
less than the seven-track submission. The generator uses
NumPy, including numerical linear solves to propose output factors, then
checks the scaled tensor identities with integer arrays before export.

The octonion construction averages eight sign characters over three-bit
grades and corrects 22 individual products. For the Lie brackets the
generator lowers the output index by a trace pairing, then averages four
signed determinants. In the compact case an additional determinant adjusts
the coefficient on the exterior triple (2,4,6). To expand a determinant,
write `D_i` for the difference of consecutive coordinate squares as
bilinear forms and `S_i` for the corresponding antisymmetric products.
The forms `D_i ± S_i` have rank one. Take both signs for the first two
pairs and `D_3 - S_3` for the last, using `D_3 = -D_1 - D_2` to recover
all three `S_i`. The matrix seeds are tensor products of textbook small
matrix algorithms with scalar multiplication schemes.

The optional integer walk can be compiled with
`clang++ -std=c++17 -O3 -pthread research/flip.cpp -o trial/flip`.
Inside `trial`, run `./flip m2c 700` for example. The seed header gives
term count, dimension and common output divisor. A `.best` file, if
produced, is only a search candidate, not a checked submission.

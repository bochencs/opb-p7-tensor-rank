# Rational upper bounds for seven structure tensors

In the bases of Problem 7, the constructions give

$$
R_{\mathbb Q}(\mathfrak{su}(3))\le 22,\qquad
R_{\mathbb Q}(\mathfrak{sl}(3,\mathbb R))\le 19,\qquad
R_{\mathbb Q}(\mathbb O)\le 26.
$$

Here the rational tensors are the multiplication tables in the specified bases. The same upper bounds hold over the reals by extension of scalars.

For matrices the respective bounds are 20 for `m2c`, 56 for `m2h`, 49 for `m4r` and 69 for `m3c`. All seven decompositions are packaged in `submission/decomp.json` (`29,137` bytes, SHA-256 `70b0d6f63e28791175fb70f4f3fa454ff02ceb75c72dfd54d4ceb2e34b85cb7f`). These are lengths of explicit decompositions, not claims of minimality.

## Complex two-by-two matrices: 20 products

Use coordinates in row-major order, with real part followed by imaginary part. Label the coordinates by the two-bit grades $g=(0,1,2,3,2,3,0,1)$. The low bit records the imaginary part; the high bit records an off-diagonal entry. For each nonzero structure coefficient the three grades have XOR zero: the intermediate matrix index occurs twice, and the imaginary parity adds modulo two.

Write $S_m$ for the diagonal sign matrix with entries $(-1)^{m\cdot g_j}$, where the dot product is binary. The following are the complete seeds $(a,b,w,d)$ in the original coordinates. Each line lists one vector; the fourth entry in each block is the output divisor.

```text
   0   -17   -21    35    -7   -28  -119   391
-493   918 -1170  -702     9   189  -221     0
-3417  595  -340  2975  -825  -355   -17   680
7197120

  -7   -23   -14    56   -21   -35     0   578
5006 11205 13428 -9342    45  2268  2596   189
2158     0   -85  1785   520  -130    83   415
65885400

 -56  -599   973  -987     7   980 -2905 14169
 289     0   -18  -378    45    27    29   -54
  83   415   340   -85    -5   105    83     0
25099200

  -4   -52    91   -92     0    68  -204  1105
 680   459   522  -864   153     0    -8  -189
   4  -105   -85     0    -5   -20   -16     5
1542240

 140   -33   805   231   595     0  2975  1683
-935  2295 -1980 -1566     0   459  -385    27
-315    11     0   187   -75   -11   -15    44
28274400
```

The decomposition is

$$
T=\sum_{(a,b,w,d)}\frac{1}{d}\sum_{m=0}^{3}
(S_m a)\otimes(S_m b)\otimes(S_m w).
$$

The inner sign sum is four on grade-compatible triples and zero elsewhere. Here is a short integer certificate for the 128 compatible entries. Take $L=98564558400$, the least common multiple of the five divisors. For input indices $i=2(2r+s)+p$ and $j=2(2t+u)+q$, compute the following for the two output indices $k$ of grade $g_i\oplus g_j$:

$$
4\sum_{(a,b,w,d)}(L/d)a_i b_j w_k
=\begin{cases}
(-1)^{pq} L & s=t\text{ and }k=2(2r+u)+(p\oplus q),\\
0 & \text{otherwise}.
\end{cases}
$$

This equality follows by substitution of the five rows of data. Equivalently, the following executable check uses only the seed table and integers:

```python
from itertools import product
from matrices import COMPLEX_SEEDS

grades = [0, 1, 2, 3, 2, 3, 0, 1]
scale = 98564558400
for left, right, out in product(range(8), repeat=3):
    if grades[left] ^ grades[right] ^ grades[out]:
        continue
    value = 4 * sum((scale // divisor) * first[left] * second[right] * third[out]
                    for first, second, third, divisor in COMPLEX_SEEDS)
    match = (left // 2) % 2 == right // 4
    output = 4 * (left // 4) + (right & 2) + ((left ^ right) & 1)
    sign = -1 if left & right & 1 else 1
    if value != (sign * scale if match and out == output else 0):
        raise ArithmeticError((left, right, out))
```

Thus five seeds give twenty real scalar multiplications, one fewer than applying three real products to each of seven complex products. The submitted output vectors include the divisor exactly once. `verify.py` separately expands all twenty terms without using the grading or the seed table.

### Finding the seeds

The search used the real matrix basis $I,X,Z,J$, with $X=E_{12}+E_{21}$, $Z=E_{11}-E_{22}$ and $J=E_{12}-E_{21}$, adjoining the imaginary multiple of each matrix. In these coordinates the grades are the index modulo four. The numerical system absorbs the factor four into each representative, leaving 128 cubic equations in 120 variables. At the selected fit the numerical Jacobian had rank 102. Ten reciprocal term scalings and three diagonal matrix scalings left five parameters to specialize.

In the original matrix-unit basis write a real input form as four complex coefficients, using the convention $z_j=a_{2j}-i a_{2j+1}$. For the first seed let $z$ and $v$ denote the first and second input. Set the real part of $z_0$ and imaginary part of $v_3$ to zero. The slopes (imaginary part divided by real part) of $z_1,z_2,v_0$ were fixed to $1/\alpha,-\beta,\gamma$. Starting at $(3,3,2)$, continuation through complex parameter values reached $(3/5,4,54/29)$. The fourth and fifth first-input forms then have first-coordinate slopes $-13$ and $33/140$. The route through complex parameters is used only for discovery.

The three diagonal scalings act on the first input by $(1,f,h,fh)$, the second by $(1,j,1/f,j/f)$, and the output by $(1,1/j,1/h,1/(hj))$, with each multiplier applied to both parts of an entry. They preserve the tensor since each nonzero coefficient acquires multiplier one. After fixing these scalings and clearing vector contents, rational recovery gives the primitive vectors above. The finite identity, not the trajectory or any numerical rank estimate, certifies the result.

## Conventions and exact recovery

Write $e_j$ for a coordinate column, and $[ijk]$ for the alternating tensor on $e_i,e_j,e_k$ with coefficient $+1$ at $(i,j,k)$. Flatten a tensor $F$ into a matrix $M$ with $M_{8i+j,k}=F_{ijk}$. A list of input pairs $(a_s,b_s)$ defines a matrix $P$ whose column $s$ is $a_s\otimes b_s$. A list of output columns $c_s$ defines a matrix $C$ with row $s$ equal to $c_s^T$. The required identity is $PC=M$.

For each of the two integer tables, `recover` takes the pivot columns of $P^T$ as row indices $I$, computes $C=P_I^{-1}M_I$ over the rationals, and checks **all** rows of $PC=M$. The square submatrices have sizes 19 and 17 respectively. The inverse establishes independence of the chosen products; the full comparison establishes that they span the required slices.

## Compact bracket: 22 products

Set

$$
K=\begin{pmatrix}2&-1\\-1&2\end{pmatrix},\qquad D=\mathrm{diag}(K,I_6).
$$

For basis matrices $E_i$ of the compact track, the pairing $-\mathrm{tr}(XY)/2$ has matrix $G=\mathrm{diag}(K/2,I_6)$. The alternating form $-\mathrm{tr}([X,Y]Z)/2$ is $D^{\otimes 3}F$ in coefficient coordinates, where

$$
F=[023]+[045]+[145]+[167]-[246]-[257]+[347]-[356].
$$

This expansion follows by multiplying the basis matrices. For example, the first diagonal pair gives $(2e_0-e_1)\wedge e_2\wedge e_3$, and the next two give $(e_0+e_1)\wedge e_4\wedge e_5$ and $(-e_0+2e_1)\wedge e_6\wedge e_7$.

Label the eight coordinates by $g=(4,4,1,5,2,6,3,7)$, with each label interpreted as three bits. Define $S_m e_j=(-1)^{m\cdot g_j}e_j$, using the binary dot product. The following rows give an orbit size $h$, two input columns, a numerator $w$ and a divisor $d$:

```text
h  a                         b                        w                       d
8  -3 -4 -6 12  6 -6  6 -6   -1  0  2  0 -2  2  2 -2   -3 -4 -2 -4  4  4  0  0  24
8   0  2  6 -6 -3 -3 -3 -3    0 -2 -2 -2 -1  1  3 -3    3  6  0  6  3  3  3  3  18
4   0  0  1  0 -1  0  1  0    0  1  0 -1  0  1  0  1   -3 -4  0  4  0  2  0 -2   1
1   1  0  0  0  0  0  0  0    0  0  0  1  0  0  0  0    0  0 -1  0  0  0  0  0   1
1   0  0  0  0  0  0  1  0    0  0  1  0  0  0  0  0    0  0  0  0 -4  0  0  0   1
```

The identity is

$$
F=\sum_{(h,a,b,w,d)}\frac{1}{hd}\sum_{m=0}^{h-1}
(S_m a)\otimes(S_m b)\otimes(S_m w).
$$

For the first two rows the character average vanishes unless $g_i\oplus g_j\oplus g_k=0$. The third row has high bits $0,1,1$ on the three supports, so averaging over the low two bits suffices. The last two rows already have label sum zero. On the 60 remaining index triples one only has to add the five values $a_i b_j w_k/d$; they give the eight alternating triples above and zero elsewhere. `compact` verifies the expansion directly on all 512 entries.

To recover the bracket, apply $D$ to both input columns and $G^{-1}D=\mathrm{diag}(2,2,I_6)$ to the output. The count is $8+8+4+1+1=22$.

## Split bracket: 19 products

Use the pairing $\mathrm{tr}(XY)$ and put $D=\mathrm{diag}(I_6,K)$. The Gram matrix $G$ exchanges coordinates $(0,2),(1,4),(3,5)$ on the six off-diagonal units and acts by $K$ on the last two coordinates. Using $E_{ij}E_{kl}=\delta_{jk}E_{il}$ gives $\mathrm{tr}([X,Y]Z)=D^{\otimes 3}F$ in coefficient coordinates, with

$$
F=[026]+[034]-[125]+[146]+[147]+[357].
$$

The 19 rows of `split.txt` factor this $F$ by exact recovery. Apply $D$ to the two input columns and $G^{-1}D$ to the output. The latter simply exchanges the three pairs of off-diagonal coordinates.

## Octonions: 26 products

Use labels $g=(0,1,2,4,3,6,7,5)$. For each oriented Fano triple $(i,j,k)$ in the problem, $g_i\oplus g_j=g_k$. Let $v_m[j]=(-1)^{m\cdot g_j}$ and $J=\mathrm{diag}(-1,1,1,1,1,1,1,1)$. Character orthogonality gives

$$
B=\frac18\sum_{m=0}^7 v_m\otimes v_m\otimes Jv_m.
$$

This is binary convolution with the scalar output negated. It has the correct unit cross-products and imaginary squares. Its scalar-unit square needs a correction of $2e_0^{\otimes 3}$, and each reversed Fano product needs its coefficient changed from $+1$ to $-1$.

Let $U$ have coefficient one on the seven forward triples and their cyclic shifts and zero elsewhere. `correction.txt` supplies 17 pairs for $U$; exact recovery checks its 21 ones and 491 zeros. Swapping the first two legs gives the reversed products. Thus the octonion tensor is

$$
T=B+2e_0^{\otimes 3}-2\sum_{s=1}^{17} b_s\otimes a_s\otimes c_s,
$$

using $8+1+17=26$ products. The external checker separately reconstructs all three multiplication tables in the original bases.

## Remaining matrix products

For `m2h`, `m4r` and `m3c`, `matrices.py` gives the input forms of the component algorithms. Each word encodes a sum of coordinates, numbered from one, with a minus sign applying to the next digit only. For each component, let $P$ contain the flattened input dyads as columns. The program obtains the output matrix $C$ by solving the normal equations over the rationals and tests $PC=M$ against the entire flattened table. A nonzero residual would stop the build.

If two decompositions have factors $(a_s,b_s,c_s)$ and $(u_t,v_t,w_t)$, taking all triples

$$
(a_s\otimes u_t,\ b_s\otimes v_t,\ c_s\otimes w_t)
$$

computes the tensor product of their multiplication tables. This follows by distributing the two sums. In particular the matrix indices contract independently of the ordered product of scalar units; no commutation of quaternion factors is required.

| Track | Outer algorithm | Inner algorithm | Products |
|---|---|---|---:|
| `m2h` | Strassen | Rational quaternion product | $7\cdot8=56$ |
| `m4r` | Strassen | Strassen | $7\cdot7=49$ |
| `m3c` | Laderman | Gauss | $23\cdot3=69$ |

For `m4r` the index permutation changes the order of the four bits from outer row, outer column, inner row, inner column to outer row, inner row, outer column, inner column. The other products already have the required scalar-unit index last.

## Comparisons and references

Comparisons are to the task statement and records table dated November 3, 2026, not to an independently maintained list of world records. The rational lengths in the statement are 25 for `su3`, 20 for `sl3` and 30 for `octonion`; the submitted lengths improve these by three, one and four. The checker instead uses numerical values 23 and 19 for the brackets and a certified real bound of 25 for the octonions. The `m2c` bound improves the product construction from 21 to 20. The other matrix products match the product constructions; 49 for `m4r` is one above the checker record.

- V. Strassen, [Gaussian elimination is not optimal](https://doi.org/10.1007/BF02165411), *Numerische Mathematik* **13** (1969), 354–356.
- J. D. Laderman, [A noncommutative algorithm for multiplying 3 × 3 matrices using 23 multiplications](https://doi.org/10.1090/S0002-9904-1976-13988-2), *Bulletin of the American Mathematical Society* **82** (1976), 126–128.
- K. Bari, [On the structure tensor of $\mathfrak{sl}_n$](https://arxiv.org/abs/2105.08171). The field of a decomposition matters for comparing upper bounds.

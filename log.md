# Search log

## Exact milestones

| Check | Octonion | Compact | Split | Milestone | Score |
|---|---:|---:|---:|---|---:|
| Image-line gauge and rational lifting | — | — | 19 | L2 | 3.0 |
| Five alternating forms and signed convolution | 30 | 25 | 19 | L2 | 10.7557 |
| Cyclic signed orbit | 30 | 24 | 19 | L2 | 10.9493 |
| First sparse Fano correction | 28 | 24 | 19 | L2 | 13.0921 |
| Second sparse Fano correction | 27 | 24 | 19 | L2 | 14.1635 |
| Rational 17-term Fano correction | 26 | 24 | 19 | L2 | 15.235 |
| Five sign orbits | 26 | 22 | 19 | L3 | 22.4285 |

The unmodified local checker used its built-in records table. The score column is its reported weighted score.

## Search notes

The first unrestricted searches fit the split trace tensor with 19 terms and the octonion scalar triple product with 25 terms numerically. Direct grid attraction left nonrational coordinates. For the split bracket, seed 35 gave a useful arrangement of image and kernel lines. Conjugation followed by four rational coordinate constraints yielded the 19-term scheme.

The first compact sign-orbit fits at length 22 contained coupled square roots. Combining signs with cyclic permutation of matrix indices gave the intermediate rational length-24 orbit. A later search with two singleton orbits, seed 61386, produced the five rational seeds in the proof. Focused length-21 runs did not produce an exact certificate.

For octonions, the initial convolution used 22 coordinate corrections. Separating the scalar correction exposed a seven-dimensional tensor with 21 nonzero entries. Sparse numerical decompositions led to 19- and 18-product identities for that tensor. At 17 products, seed 20633 survived coordinate elimination, rational reconstruction and an exact spanning test. A 16-product search did not yield a certificate.

## Complex matrices

The initial three-track file already contained the 26-, 22- and 19-term schemes. Adding four product constructions preserved the score of 22.4285. Integer flips with occasional splits did not shorten those matrix constructions. Graded numerical searches also tested shorter brackets, a 16-term Fano correction, 19-term complex matrix multiplication and the complexification of a six-product matrix block. These runs supplied no additional rational identities.

The order-four search for `m2c` gave a useful 20-term fit at run 197 with generator seed 213. Freezing arbitrary small coordinates did not yield rational factors. In matrix-unit coordinates the slopes of selected complex entries gave a more useful parametrization. The numerical Jacobian left five degrees of freedom after reciprocal and diagonal scalings. `research/phase_lift.py` replays a specialization and continuation from that fit.

For clarity, the following was a search heuristic, not an assumption needed by the proof. Write $a,b,c$ for the three phase parameters in the proof, $s=ab+1$, $t=ab-1$ and $h=b-a$. Numerical interpolation suggested the following values for the squared slopes of the last two first-input forms:

$$
\frac{b^2(sc+2a)((hs+4a)c+st+2a(a+b))}{t^2(hc^2+tc-2a)},
\qquad
\frac{(sc-2b)((4ab^2-hs)c+st-2b(a+b))}{b^2t^2(-hc^2+tc-2b)}.
$$

Searching rational parameters for two simultaneous squares gave $(a,b,c)=(3/5,4,54/29)$, yielding $169$ and $1089/19600$. A complex detour connected the numerical fit to a real endpoint. High-precision Newton refinement, rational reconstruction of the input forms and exact output recovery gave 20 products. Redistributing diagonal scales prime by prime reduced the integer sizes. With the reduced gauge the replay can recover all primitive directions directly from double precision. The resulting dyads and output forms pass exact expansion, independently of the interpolation formulas.

The searches used C++17, Accelerate, NumPy, SciPy and mpmath. The exact construction uses SymPy. The standalone verifier uses only the Python standard library.

## Final certificate

`submission/decomp.json` SHA-256: `70b0d6f63e28791175fb70f4f3fa454ff02ceb75c72dfd54d4ceb2e34b85cb7f`

The 20-term `m2c` identity adds 6.5 weighted points. The checker reports the weighted score directly. Verbatim output of the unmodified checker:

```json
{"valid": true, "level": "A", "milestone": "L3", "score": 28.9285, "ranks": {"octonion": 26, "su3": 22, "sl3": 19, "m2c": 20, "m2h": 56, "m4r": 49, "m3c": 69}, "track_scores": {"octonion": 25.7142, "su3": 65.0, "sl3": 30.0, "m2c": 65.0, "m2h": 0.0, "m4r": 0.0, "m3c": 0.0}, "records_version": "aa177cefeae2", "message": "all 7 submitted decompositions are exact. octonion: rank 26 (record 25, track score 25.7142), su3: rank 22 (record 23, track score 65.0), sl3: rank 19 (record 19, track score 30.0), m2c: rank 20 (record 21, track score 65.0), m2h: rank 56 (record 56, track score 0.0), m4r: rank 49 (record 48, track score 0.0), m3c: rank 69 (record 69, track score 0.0). Weighted score 28.9285 (weights octonion 0.25, su3 0.2, sl3 0.1, m2c 0.1, m2h 0.15, m4r 0.1, m3c 0.1). Rational decompositions are upper bounds on the real (and rational) tensor rank. 0.0s. (records from the built-in copy (records file not present))"}
```

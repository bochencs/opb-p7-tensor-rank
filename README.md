# Exact rational multiplication schemes

The unmodified Problem 7 checker accepts all seven schemes at **L3**, with a weighted score of **28.9285** (records version `aa177cefeae2`). The compact bracket and complex two-by-two matrix product each use one fewer multiplication than the corresponding checker record.

| Track | Terms | Checker record | Track score |
|---|---:|---:|---:|
| `su3` | **22** | 23 | 65 |
| `sl3` | **19** | 19 | 30 |
| `octonion` | **26** | 25 | 25.7142 |
| `m2c` | **20** | 21 | 65 |
| `m2h` | 56 | 56 | 0 |
| `m4r` | 49 | 48 | 0 |
| `m3c` | 69 | 69 | 0 |

The 20-product scheme for two-by-two complex matrices uses five four-element sign orbits. The compact bracket also uses five orbits, of different sizes. The split bracket uses 19 pairs of linear forms. The octonion scheme combines eight binary convolution products, one scalar correction and a 17-product Fano-plane correction. See [Proof.md](Proof.md) for the identities and [log.md](log.md) for the search history and exact verdict.

## Verify

The complete submission is `submission/decomp.json` (`29,137` bytes, SHA-256 `70b0d6f63e28791175fb70f4f3fa454ff02ceb75c72dfd54d4ceb2e34b85cb7f`). The standalone verifier checks the file digest, format, denominator limits and all 16,072 scalar equations with the Python standard library. Set `CHECKER` to the original `tests/check.py` for the optional second check.

```sh
python3 -B verify.py
python3 -BOO verify.py --checker "$CHECKER"
```

The rank counts are upper bounds. The numerical records for the two brackets, the certified real octonion bound and rational constructions are distinguished in the proof.

## Rebuild exactly

With Python 3.10+ and SymPy:

```sh
python3 -B build.py
python3 -B verify.py --checker "$CHECKER"
```

`build.py` and `matrices.py` regenerate the file from integer seeds, two input-pair tables and exact rational linear algebra. No numerical optimization is needed for this rebuild.

## Replay the numerical search

The optional replay uses macOS Accelerate, Clang C++17, Python 3.10+, NumPy, SciPy and SymPy. These commands rerun the successful starts. `replay.py lift` compares the recovered rational factors with the exact construction, allowing reciprocal rescaling within a term.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B replay.py prepare
clang++ -O3 -std=c++17 -pthread -framework Accelerate -Wno-deprecated-declarations search.cpp -o scratch/search
clang++ -O3 -std=c++17 -pthread -framework Accelerate -Wno-deprecated-declarations symmetry.cpp -o scratch/symmetry
scratch/symmetry compact 1 1 61386 8 8 8 4 1 1
SHORT=1 scratch/search split 19 -1 1 1 35
SHORT=1 scratch/search correction 17 -1 1 1 20633
python3 -B replay.py lift
```

The unrestricted solver takes `target rank -1 starts workers first_seed`. The sign-orbit solver takes `target starts workers first_seed group_order orbit_sizes...`. Numerical trajectories can vary with the math libraries. The exact rebuild uses integer tables and rational arithmetic throughout.

For the complex matrix search, run from the package root with `CHECKER` an absolute path. The final command matches the recovered primitive vectors with the five exact seeds, up to vector signs.

```sh
mkdir -p scratch
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
(cd scratch && python3 -B ../research/inputs.py "$CHECKER")
clang++ -O3 -std=c++17 research/graded.cpp -framework Accelerate -o scratch/graded
scratch/graded scratch/m2c.in 4 20 198 213 > scratch/mat20
python3 -B -m research.phase_lift
```

The separate [real octonion certificate](research/README.md) verifies an existence result over the reals. The scored octonion decomposition uses rational coefficients throughout.

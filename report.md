# Exact rational decompositions

The seven-track certificate gives upper bounds of 26, 22, 19, 20, 56, 49 and 69 in checker order. The unmodified checker returns L3 and 28.9285. Two lengths are strictly below the corresponding records: 22 for the compact bracket and 20 for two-by-two complex multiplication.

Run `python3 -B verify.py` for the independent exact check. The [reproduction instructions](README.md) cover the exact build, optional checker and numerical replay. The [proof](Proof.md) gives the identities, bibliographic links and comparisons to the supplied records. The [log](log.md) records the tools, search parameters, digest and verdict.

The constructions leave minimality open. The real octonion existence calculation in `research` is separate from the 26-term rational certificate. Neither a 25-term rational octonion algorithm nor a shorter construction for the three larger matrix tracks was recovered.

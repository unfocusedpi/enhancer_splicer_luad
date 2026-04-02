"""Pure Python MaxEntScan splice site scoring.

Adapted from maxentpy (https://github.com/kepbod/maxentpy) by Xiao-Ou Zhang.
Original algorithm: Yeo G and Burge C, Journal of Computational Biology, 2004.

No C extensions required — uses only the Python standard library.
Matrix data files are in src/utils/maxent_data/.
"""

import math
import os
from collections import defaultdict
from functools import lru_cache

_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "maxent_data")

_bgd_5 = {"A": 0.27, "C": 0.23, "G": 0.23, "T": 0.27}
_cons1_5 = {"A": 0.004, "C": 0.0032, "G": 0.9896, "T": 0.0032}
_cons2_5 = {"A": 0.0034, "C": 0.0039, "G": 0.0042, "T": 0.9884}

_bgd_3 = {"A": 0.27, "C": 0.23, "G": 0.23, "T": 0.27}
_cons1_3 = {"A": 0.9903, "C": 0.0032, "G": 0.0034, "T": 0.0030}
_cons2_3 = {"A": 0.0027, "C": 0.0037, "G": 0.9905, "T": 0.0030}

_TRANS = str.maketrans("ACGT", "0123")


def _hashseq(fa: str) -> int:
    seq = fa.upper().translate(_TRANS)
    return sum(int(c) * 4 ** (len(seq) - i - 1) for i, c in enumerate(seq))


@lru_cache(maxsize=1)
def _load_matrix5() -> dict:
    matrix: dict[str, float] = {}
    with open(os.path.join(_DIR, "score5_matrix.txt")) as f:
        for line in f:
            entry = line.split()
            if len(entry) == 2:
                matrix[entry[0]] = float(entry[1])
    return matrix


@lru_cache(maxsize=1)
def _load_matrix3() -> dict:
    matrix: dict = defaultdict(dict)
    with open(os.path.join(_DIR, "score3_matrix.txt")) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 3:
                n, m, s = parts
                matrix[int(n)][int(m)] = float(s)
    return matrix


def score5(fa: str) -> float:
    """Score a 9-mer at a 5' (donor) splice site.

    Layout: (exon)NNN|NNNNNN(intron)  — positions 0-2 exonic, 3-8 intronic.
    Canonical GT dinucleotide is at positions 3-4.

    Returns a log2-scale score. Higher = stronger splice site.
    Raises ValueError for wrong length or N-containing sequences.
    """
    fa = fa.upper()
    if len(fa) != 9:
        raise ValueError(f"score5 requires a 9-mer, got {len(fa)}: {fa!r}")
    if any(c not in "ACGT" for c in fa):
        raise ValueError(f"score5: ambiguous bases in {fa!r}")

    matrix = _load_matrix5()
    key = fa[3:5]
    score = _cons1_5[key[0]] * _cons2_5[key[1]] / (_bgd_5[key[0]] * _bgd_5[key[1]])
    rest = fa[:3] + fa[5:]
    rest_score = matrix.get(rest, 0)
    if rest_score <= 0:
        raise ValueError(f"score5: sequence {rest!r} not found in matrix")
    return math.log2(score * rest_score)


def score3(fa: str) -> float:
    """Score a 23-mer at a 3' (acceptor) splice site.

    Layout: (intron)NNNNNNNNNNNNNNNNNNNN|NNN(exon) — 20 intronic + 3 exonic.
    Canonical AG dinucleotide is at positions 18-19.

    Returns a log2-scale score. Higher = stronger splice site.
    Raises ValueError for wrong length or N-containing sequences.
    """
    fa = fa.upper()
    if len(fa) != 23:
        raise ValueError(f"score3 requires a 23-mer, got {len(fa)}: {fa!r}")
    if any(c not in "ACGT" for c in fa):
        raise ValueError(f"score3: ambiguous bases in {fa!r}")

    matrix = _load_matrix3()
    key = fa[18:20]
    score = _cons1_3[key[0]] * _cons2_3[key[1]] / (_bgd_3[key[0]] * _bgd_3[key[1]])
    rest = fa[:18] + fa[20:]

    rest_score = 1.0
    rest_score *= matrix[0][_hashseq(rest[:7])]
    rest_score *= matrix[1][_hashseq(rest[7:14])]
    rest_score *= matrix[2][_hashseq(rest[14:])]
    rest_score *= matrix[3][_hashseq(rest[4:11])]
    rest_score *= matrix[4][_hashseq(rest[11:18])]
    rest_score /= matrix[5][_hashseq(rest[4:7])]
    rest_score /= matrix[6][_hashseq(rest[7:11])]
    rest_score /= matrix[7][_hashseq(rest[11:14])]
    rest_score /= matrix[8][_hashseq(rest[14:18])]

    return math.log2(score * rest_score)

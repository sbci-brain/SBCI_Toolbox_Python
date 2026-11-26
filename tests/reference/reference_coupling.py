"""The reference's discrete coupling, for what is compared with a MATLAB run.

``calculate_sfc_dct.m`` zeroes each row's own entry and correlates the whole row with
``corr2``, so the zero is one more point of the correlation. The 2021 paper's Eq. 8
correlates a region's connections "between ROI E and all other ROIs", and since PORTING.md
item 42 the package leaves the own entry out, with no switch back. What has to reproduce a
MATLAB run puts the zero back: :func:`discrete_as_the_reference` is the package's discrete
form -- the same rows, symmetrized and with the diagonal cleared as the reference does, the
same vertices kept, a block of rows at a time -- with ``corr2`` over each whole row. It gives
what ``sbci.coupling.discrete_coupling`` gave before item 42, bit for bit.
"""

from __future__ import annotations

import numpy as np

from sbci.coupling import _blocks, _columns, _cosine_rows, _prepared, _usable


def _corr2_rows(sc: np.ndarray, fc: np.ndarray) -> np.ndarray:
    """Row-wise Pearson correlation over whole rows, as MATLAB's ``corr2`` computes it."""
    return _cosine_rows(sc - sc.mean(axis=1, keepdims=True), fc - fc.mean(axis=1, keepdims=True))


def discrete_as_the_reference(sc, fc, triangular: bool = False) -> np.ndarray:
    """``calculate_sfc_dct`` as MATLAB computes it: ``corr2`` over each row, its own zero kept."""
    n, rows = _prepared(sc, fc, triangular, clear=True)
    usable = _usable(n, rows)
    out = np.full(n, np.nan)
    for index in _blocks(np.flatnonzero(usable)):
        block_sc, block_fc = rows(index)
        out[index] = _corr2_rows(_columns(block_sc, usable), _columns(block_fc, usable))
    return out

"""Structure-function coupling (SFC).

Port of the three functions in ``SBCI_Toolkit/sfc/``: ``calculate_sfc_gbl.m``,
``calculate_sfc_loc.m`` and ``calculate_sfc_dct.m``.

Each gives one value per vertex (or per region, for the discrete form): how
closely that vertex's structural connectivity profile matches its functional
one. Negative FC values are kept throughout, as the package's brief asks and the
reference does. Setting them to zero instead raises coupling everywhere and keeps
its pattern: on the tutorial's eleven young adults a subject's map with them
zeroed correlates with its own at r = 0.88 to 0.96, and with them kept 0.5% to
1.7% of cortical vertices have negative coupling.

Details of the reference that are easy to miss, kept here:

*The global and local forms are not correlations.* They use the uncentred inner
product, ``dot(fc, sc) / (|fc| |sc|)`` -- a cosine similarity. The discrete form
alone uses MATLAB's ``corr2``, which centres both vectors first, making it a
Pearson correlation. The three are documented together as "cosine similarity"
but only two of them are.

*Constant profiles become NaN, not zero.* A vertex whose row never changes
carries no information about coupling, and dividing by its zero norm would give
a spurious value. The reference drops a vertex whose profile is constant in SC
or in FC -- it keeps the vertices whose columns vary in both -- before
computing, writes NaN back into the dropped vertices' slots, and compares the
others over the vertices kept.

*Sums are plain, not area-weighted.* The paper's integrals weight each vertex
by its area; the reference sums plainly, and so does this port. The ico4 areas
are 57 to 68 fsaverage vertices, and weighting by them moves the global map of
:func:`sbci.example` by at most 7e-4 (r = 1.000000 with the plain one).

*The diagonal.* ``calculate_sfc_gbl`` clears it only when asked to symmetrize,
while ``calculate_sfc_loc`` and ``calculate_sfc_dct`` always clear it; the port
does the same. A file's diagonal is zero, which adds nothing to a cosine, so on
connectome files the global form's choice changes nothing. On matrices with a
diagonal, such as ``to_atlas``'s, the global form keeps it.

Where the reference is wrong, the port is corrected, with no switch back:

* The discrete form correlates a region's SC and FC profiles over the *other*
  regions, as the 2021 paper's Eq. 8 defines it ("all other ROIs"). The
  reference zeroes the region's own entry and keeps the zero as one more point
  of the correlation, which weighs more the fewer the regions: on
  :func:`sbci.example`, with SC's mean density and FC's mean correlation,
  leaving it out moves a Desikan region by up to 0.002 and a PALS-B12 lobe by
  up to 0.03; on fifty random 68-region matrices a region moves by up to
  0.029. The comparisons with MATLAB put the reference's form back test-side
  (``tests/reference/reference_coupling.py``).
* Label ``0`` of the local form is no region, as in every bundled atlas
  (:mod:`sbci.atlas`): the medial wall, and the cortex a partial atlas leaves
  out -- 1,358 of Gordon's cortical vertices, 4,272 of PALS-B12
  OrbitoFrontal's. Its vertices are NaN. The reference takes every label for a
  region, so given these labels it compared them as one region spanning both
  hemispheres.

The matrices are read a block of :data:`BLOCK` rows at a time and never copied
whole. From a connectome, ``sc.coupling(fc)`` builds each block from the stored
triangle and holds no ``5124 x 5124`` matrix at all: on :func:`sbci.example`'s
pair, read from its two files (0.19 GB), the whole process peaks at 0.26 GB,
where expanding the two matrices took it to 1.95 GB. Each row is computed as it
was on the whole matrices, to the bit.
"""

from __future__ import annotations

import numpy as np

SCOPES = ("global", "region", "discrete")

MIN_AREA = 10
"""Default vertex count below which a region's local coupling is NaN.

A region with only a handful of vertices gives an inflated similarity, because
two short vectors agree by chance.
"""

BLOCK = 256
"""Rows of each matrix held at a time: 10 MB of float64 on the ico4 grid."""


def _nonconstant(matrix: np.ndarray) -> np.ndarray:
    """Columns that are not constant down their length, ``NaN`` entries aside.

    Mirrors the reference's ``~all(~diff(x))``, an exact equality test, on a
    column without ``NaN``. A ``NaN`` is left out of the comparison rather than
    taken for a change: the undefined diagonal of a one-vertex region, as
    ``to_atlas(how="mean")`` gives it, made a region with no SC look varying,
    and global coupling, which keeps the diagonal, then kept it in every other
    region's comparison.
    """
    if matrix.shape[0] < 2:
        return np.zeros(matrix.shape[1], dtype=bool)
    present = ~np.isnan(matrix)
    high = np.where(present, matrix, -np.inf).max(axis=0)
    low = np.where(present, matrix, np.inf).min(axis=0)
    return high > low


def _blocks(index: np.ndarray):
    """``index`` in pieces of at most :data:`BLOCK`."""
    for start in range(0, index.size, BLOCK):
        yield index[start : start + BLOCK]


def _columns(block: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """The columns ``keep`` of a block of rows, laid out row by row.

    ``block[:, keep]`` lays its result out column by column, which turns each
    row's sum into another sum and moves the result in its last bits; taken
    row by row, a row is summed exactly as the whole matrix's row was.
    """
    return np.compress(keep, block, axis=1)


def _usable(n: int, rows) -> np.ndarray:
    """Vertices whose SC and FC profiles both carry information.

    A profile that is NaN throughout carries none either, and left in it would
    put a NaN into every other profile's sum and make the whole map NaN. It is
    dropped like a constant profile -- the others are then compared over the
    vertices that remain -- and gets NaN in its own slot.

    It is dropped first, and constancy judged over what remains: a NaN equals
    nothing, so a profile constant but for the empty region's NaN (a region
    with no SC) would pass for varying, be kept, and enter every other
    region's comparison. An empty region then changes nothing for the others.

    Columns are judged as :func:`_nonconstant` judges them, a block of rows at
    a time: ``rows(index)`` gives the SC and FC rows at ``index``.
    """
    everything = np.arange(n)
    present = {key: np.zeros(n, dtype=bool) for key in ("sc", "fc")}
    high = {key: np.full(n, -np.inf) for key in ("sc", "fc")}
    low = {key: np.full(n, np.inf) for key in ("sc", "fc")}
    for index in _blocks(everything):
        for key, block in zip(("sc", "fc"), rows(index), strict=True):
            number = ~np.isnan(block)
            high[key] = np.maximum(high[key], np.where(number, block, -np.inf).max(axis=0))
            low[key] = np.minimum(low[key], np.where(number, block, np.inf).min(axis=0))
            number[np.arange(index.size), index] = False  # NaN throughout: off the diagonal
            present[key] |= number.any(axis=0)
    kept = present["sc"] & present["fc"]
    if kept.all():
        if n < 2:
            return np.zeros(n, dtype=bool)
        return (high["fc"] > low["fc"]) & (high["sc"] > low["sc"])
    usable = np.zeros(n, dtype=bool)
    within = np.flatnonzero(kept)
    if within.size < 2:
        return usable
    high = {key: np.full(within.size, -np.inf) for key in ("sc", "fc")}
    low = {key: np.full(within.size, np.inf) for key in ("sc", "fc")}
    for index in _blocks(within):
        for key, block in zip(("sc", "fc"), rows(index), strict=True):
            block = _columns(block, kept)
            number = ~np.isnan(block)
            high[key] = np.maximum(high[key], np.where(number, block, -np.inf).max(axis=0))
            low[key] = np.minimum(low[key], np.where(number, block, np.inf).min(axis=0))
    usable[within] = (high["fc"] > low["fc"]) & (high["sc"] > low["sc"])
    return usable


def _prepared(sc, fc, triangular: bool, clear: bool):
    """``(n, rows)`` for two square matrices: ``rows(index)``, their rows prepared as the reference.

    The rows are copies, so the caller's matrices are never changed, and only a
    block of them is made at a time. ``triangular`` symmetrizes (``M + M.T``)
    and clears the diagonal, as the reference does; ``clear`` clears it
    regardless. Otherwise the diagonal is kept, but a NaN there -- the undefined
    self-connection of a one-vertex region, which ``to_atlas(how="mean")`` gives
    (Schaefer-1000 has 21) -- is read as zero, which leaves it out of a cosine:
    left in, it made that region's whole profile NaN.
    """
    sc = np.asarray(sc, dtype=np.float64)
    fc = np.asarray(fc, dtype=np.float64)
    if sc.shape != fc.shape:
        raise ValueError(f"SC is {sc.shape} but FC is {fc.shape}")
    if sc.ndim != 2 or sc.shape[0] != sc.shape[1]:
        raise ValueError(f"expected square matrices, got {sc.shape}")
    clear = clear or triangular
    undefined = None if clear else np.isnan(np.diagonal(sc)) | np.isnan(np.diagonal(fc))

    def rows(index):
        index = np.asarray(index, dtype=np.intp)
        block_sc, block_fc = sc[index], fc[index]
        if triangular:
            block_sc += sc[:, index].T
            block_fc += fc[:, index].T
        at = np.arange(index.size)
        if not clear:
            at, index = at[undefined[index]], index[undefined[index]]
        block_sc[at, index] = 0.0
        block_fc[at, index] = 0.0
        return block_sc, block_fc

    return sc.shape[0], rows


def _stored(sc_data: np.ndarray, fc_data: np.ndarray, n: int):
    """``(n, rows)`` reading two stored triangles: the dense matrices' rows, built when asked.

    Each row is the stored float32 values as float64 with a zero diagonal,
    exactly the row of ``dense(np.float64)``, without the ``n x n`` matrix.
    """
    k = np.arange(n, dtype=np.int64)
    base = n * k - k * (k + 1) // 2 - k - 1  # the stored index of (k, i), k < i, is base[k] + i

    def build(data, index):
        out = np.empty((index.size, n))
        for row, i in enumerate(index):
            out[row, :i] = data[base[:i] + i]
            out[row, i] = 0.0
            start = base[i] + i + 1
            out[row, i + 1 :] = data[start : start + n - i - 1]
        return out

    def rows(index):
        index = np.asarray(index, dtype=np.intp)
        return build(sc_data, index), build(fc_data, index)

    return n, rows


def _cosine_rows(sc: np.ndarray, fc: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity, ``dot(f, s) / (|f| |s|)``."""
    numerator = np.einsum("ij,ij->i", fc, sc)
    denominator = np.linalg.norm(fc, axis=1) * np.linalg.norm(sc, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denominator > 0, numerator / denominator, np.nan)


def _pearson_others(sc: np.ndarray, fc: np.ndarray, own: np.ndarray) -> np.ndarray:
    """Row-wise Pearson correlation over every entry but row ``i``'s own, in column ``own[i]``."""
    at = np.arange(sc.shape[0])
    others = sc.shape[1] - 1
    centred = []
    for block in (sc, fc):
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = (block.sum(axis=1) - block[at, own]) / others
        block = block - mean[:, None]
        block[at, own] = 0.0
        centred.append(block)
    return _cosine_rows(*centred)


def _global(n: int, rows) -> np.ndarray:
    usable = _usable(n, rows)
    out = np.full(n, np.nan)
    for index in _blocks(np.flatnonzero(usable)):
        block_sc, block_fc = rows(index)
        out[index] = _cosine_rows(_columns(block_sc, usable), _columns(block_fc, usable))
    return out


def _discrete(n: int, rows) -> np.ndarray:
    usable = _usable(n, rows)
    out = np.full(n, np.nan)
    column = np.cumsum(usable) - 1  # where each usable vertex sits among the usable columns
    for index in _blocks(np.flatnonzero(usable)):
        block_sc, block_fc = rows(index)
        block_sc, block_fc = _columns(block_sc, usable), _columns(block_fc, usable)
        out[index] = _pearson_others(block_sc, block_fc, column[index])
    return out


def _local(n: int, rows, labels: np.ndarray, min_area: int) -> np.ndarray:
    usable = _usable(n, rows)
    out = np.full(n, np.nan)  # a NaN label matches no region, and stays NaN
    for region in np.unique(labels[usable]):
        if region == 0:
            continue  # no region: the medial wall, or cortex the atlas leaves out
        member = usable & (labels == region)
        if int(member.sum()) < min_area:
            continue
        for index in _blocks(np.flatnonzero(member)):
            block_sc, block_fc = rows(index)
            out[index] = _cosine_rows(_columns(block_sc, member), _columns(block_fc, member))
    return out


def _labels_of(labels) -> np.ndarray:
    """Per-vertex labels from an array, an :class:`~sbci.Atlas` or a bundled atlas's name."""
    from .atlas import Atlas, load_atlas

    if isinstance(labels, str):
        labels = load_atlas(labels)
    if isinstance(labels, Atlas):
        labels = labels.labels
    return np.asarray(labels).ravel()


def global_coupling(sc, fc, triangular: bool = False) -> np.ndarray:
    """Coupling of each vertex's whole-surface profile.

    Port of ``calculate_sfc_gbl.m``.

    Parameters
    ----------
    sc, fc
        Square vertex-by-vertex matrices on the same grid.
    triangular
        Symmetrize both matrices first. The reference clears the diagonal only
        in this case, and that behaviour is preserved.

    Returns
    -------
    One value per vertex, NaN where either profile is constant.

    Examples
    --------
    >>> import numpy as np
    >>> sc = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [2.0, 3.0, 0.0]])
    >>> np.round(global_coupling(sc, sc), 6)
    array([1., 1., 1.])
    """
    return _global(*_prepared(sc, fc, triangular, clear=False))


def discrete_coupling(sc, fc, triangular: bool = False) -> np.ndarray:
    """Coupling of already-parcellated region profiles.

    Port of ``calculate_sfc_dct.m``. Unlike the other two this is a Pearson
    correlation, because the reference uses ``corr2``. Each region's SC and FC
    profiles are correlated over the other regions alone, as the 2021 paper's
    Eq. 8 has it ("all other ROIs"): the region's own entry is left out, where
    the reference zeroes it and keeps the zero as one more point. With two
    regions each has one other, and the form gives NaN. For an atlas, pass
    SC's mean density and FC's mean correlation over the regions,
    ``sc.to_atlas(atlas, how="mean")`` and ``fc.to_atlas(atlas)``, or call
    ``sc.coupling(fc, scope="discrete", atlas=atlas)``.

    Examples
    --------
    >>> import numpy as np
    >>> sc = np.array([[0.0, 1.0, 2.0, 4.0], [1.0, 0.0, 3.0, 5.0],
    ...                [2.0, 3.0, 0.0, 6.0], [4.0, 5.0, 6.0, 0.0]])
    >>> np.round(discrete_coupling(sc, sc), 6)
    array([1., 1., 1., 1.])
    """
    return _discrete(*_prepared(sc, fc, triangular, clear=True))


def local_coupling(
    sc,
    fc,
    labels,
    min_area: int = MIN_AREA,
    triangular: bool = False,
) -> np.ndarray:
    """Coupling computed within each region rather than across the surface.

    Port of ``calculate_sfc_loc.m``. For every region, the SC and FC submatrices
    over that region's vertices are compared row by row, so the result describes
    how structure and function agree *inside* a region. Every distinct label but
    ``0`` is a region. Label ``0`` is no region, as in every bundled atlas -- the
    medial wall, and the cortex a partial atlas leaves out -- and its vertices
    give NaN; the reference, which takes every label for a region, compared
    them as one region spanning both hemispheres.

    Parameters
    ----------
    labels
        Per-vertex region label, as from :func:`sbci.load_atlas` -- or the
        atlas itself, an :class:`~sbci.Atlas` or a bundled atlas's name such as
        ``"Desikan"``.
    min_area
        Regions with fewer vertices than this give NaN: a similarity between
        two very short vectors is inflated. A vertex whose label is NaN is in
        no region, and gives NaN too.
    """
    n, rows = _prepared(sc, fc, triangular, clear=True)
    labels = _labels_of(labels)
    if labels.size != n:
        raise ValueError(f"{labels.size} labels for {n} vertices")
    return _local(n, rows, labels, min_area)


def structure_function_coupling(sc, fc, scope: str = "global", **kwargs) -> np.ndarray:
    """Coupling map between a structural and a functional connectome.

    Parameters
    ----------
    sc, fc
        Two :class:`~sbci.ContinuousConnectome` objects on the same grid, for
        the same subject.
    scope
        ``"global"`` for one value per vertex over the whole surface;
        ``"region"`` for the within-region pattern, which needs ``labels=``
        (an array of labels, an :class:`~sbci.Atlas` or a bundled atlas's
        name); ``"discrete"`` for the Pearson form (:func:`discrete_coupling`).
        With ``atlas=``, the discrete form is the paper's Eq. 8, one value per
        region of that atlas, from SC's mean density and FC's mean correlation
        over the regions, ``sc.to_atlas(atlas, how="mean")`` and
        ``fc.to_atlas(atlas)`` (SC's default, its mass, grows with a region's
        size). Without it, the discrete form runs on the two grid matrices as
        they are, one value per vertex, as the MATLAB reference was run.
    **kwargs
        ``labels`` and ``min_area`` for ``"region"``, ``atlas`` for
        ``"discrete"``, and ``triangular`` for any: passed to the array
        functions.

    The profiles are built from the stored triangles a block of rows at a
    time, so no ``5124 x 5124`` matrix is formed.
    """
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}, got {scope!r}")
    if sc.modality != "sc" or fc.modality != "fc":
        raise ValueError("coupling() takes a structural connectome and a functional one")
    if sc.n_vertices != fc.n_vertices:
        raise ValueError("the two connectomes are on different grids")
    labels = kwargs.pop("labels", None)
    if labels is not None and scope != "region":
        raise ValueError(f"labels= goes with scope='region', not scope={scope!r}")
    if scope == "region" and labels is None:
        raise ValueError("scope='region' needs labels=, e.g. load_atlas('Desikan').labels")
    atlas = kwargs.pop("atlas", None)
    if atlas is not None:
        if scope != "discrete":
            raise ValueError(
                f"atlas= goes with scope='discrete', not scope={scope!r}; a region's own "
                "pattern takes labels=, which takes an atlas too"
            )
        return discrete_coupling(sc.to_atlas(atlas, how="mean"), fc.to_atlas(atlas), **kwargs)

    if kwargs.get("triangular", False):
        # the stored triangles are symmetric already; the array functions symmetrize as asked
        sc_dense, fc_dense = sc.dense(np.float64), fc.dense(np.float64)
        if scope == "global":
            return global_coupling(sc_dense, fc_dense, **kwargs)
        if scope == "discrete":
            return discrete_coupling(sc_dense, fc_dense, **kwargs)
        return local_coupling(sc_dense, fc_dense, labels, **kwargs)

    kwargs.pop("triangular", None)
    n, rows = _stored(sc.data, fc.data, sc.n_vertices)
    if scope == "global":
        if kwargs:
            raise TypeError(f"scope='global' takes no {', '.join(kwargs)}")
        return _global(n, rows)
    if scope == "discrete":
        if kwargs:
            raise TypeError(f"scope='discrete' takes no {', '.join(kwargs)}")
        return _discrete(n, rows)
    min_area = kwargs.pop("min_area", MIN_AREA)
    if kwargs:
        raise TypeError(f"scope='region' takes no {', '.join(kwargs)}")
    labels = _labels_of(labels)
    if labels.size != n:
        raise ValueError(f"{labels.size} labels for {n} vertices")
    return _local(n, rows, labels, min_area)

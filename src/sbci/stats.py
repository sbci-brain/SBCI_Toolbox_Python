"""Inference on connectome scores.

After :func:`sbci.reduce` turns each subject into a short score vector, this
asks which components carry an association with a covariate, and where on the
cortex those components live.

**There is no reference implementation for this.** Every other port in this
package is checked against a MATLAB run; ``SBCI_Modeling_FPCA`` contains no
inference code, and neither does the toolkit. What is implemented here is
ordinary linear-model inference, and it is verified two ways: against
``scipy.stats`` as an independent implementation of the same statistics, and
against the properties the procedures are defined by -- uniform p-values under
the null, and false-discovery control at the stated rate. That is a weaker
standard than the rest of the package and is recorded as such in PORTING.md
item 5.

What "local" means here
-----------------------
Two different things, and both are provided:

* **Component-wise.** Each component is tested for association with the
  design, and the resulting p-values are corrected for testing ``K`` of them.
* **On the surface.** A component is a function on the cortex, so a fitted
  effect can be pushed back onto it: the effect on the connectivity between
  vertices ``i`` and ``j`` is ``sum_k beta_k psi_k(i) psi_k(j)``. Summing over
  ``j`` gives a per-vertex map of where the association sits, which is what
  :meth:`LocalTest.effect_map` returns.

The surface map is a description of the fitted effect, not a test at each
vertex: the p-values belong to the components. Tested feature by feature
instead -- ``scores`` holding any per-subject features, each vertex's
strength or a coupling map, rather than components -- the p-values do belong
to each vertex, and the coefficients are the effect at each: that is the
per-vertex question, where the components ask whether the effect lies in the
connectome's leading directions.

Hypotheses, estimates and intervals
-----------------------------------
A test is of a linear hypothesis about the coefficients: that some columns
of the design are zero together (``terms``), or that a contrast of them is
(``contrast``). Either way the result carries the tested estimates with their
standard errors and confidence intervals -- classical, or cluster-robust with
``groups=`` -- and the partial R-squared, the share of the reduced model's
residual that the tested part explains. :func:`design` builds a design with
named columns from a table, coding factors against a reference level, so
that hypotheses can be written by name; ``terms=["site"]`` then tests a
factor of any number of levels at once.

Related subjects
----------------
The tests assume independent subjects. A cohort of families is not: the HCP
Young Adult subjects include twins and siblings, and treating them as
independent makes every p-value too small. ``groups=`` (the family of each
subject) replaces the classical standard errors by cluster-robust ones, which
allow any dependence inside a family. By default these are Bell and
McCaffrey's CR2 errors, with their degrees of freedom worked out for the
hypothesis tested (Pustejovsky and Tipton, 2018): what matters is how many
families the tested covariate varies across, not how many there are. A
covariate carried by a few families of four hundred -- a site, a scanner, the
oldest age band -- gets few degrees of freedom, and its p-value allows for
that. ``vcov="CR1"`` gives the plain sandwich, which takes ``G - 1`` degrees
of freedom for ``G`` families whatever is tested. In simulated cohorts of 400
twin-like families with no association, a covariate carried by 1, 2, 3, 5, 10
or 40 of them is rejected at 0.05 by CR1 92%, 42%, 27%, 17%, 11% and 6% of the
time, and by the default 2.6% to 5.4% of the time, the one family's covariate
refused. A test with fewer than 30 degrees of freedom warns, and what only one
family carries is refused: no cluster-robust error can see its variance. A
covariate every family has, sex or a trait, gets about half as many degrees
of freedom as there are families; its p-values come out about 1% larger than
CR1's, and up to a few times larger far in the tail, below 0.001.

Permutation is not offered with groups: shuffling members between families of
different make-up (twins against siblings) is not exchangeable, and doing it
properly needs each family's structure, not just its label.

References: Bell, R. M. and McCaffrey, D. F. (2002), Survey Methodology 28,
169-181; Pustejovsky, J. E. and Tipton, E. (2018), Journal of Business and
Economic Statistics 36, 672-683.
"""

from __future__ import annotations

import difflib
import numbers
import warnings
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

METHODS = ("fdr", "bonferroni", "none")
"""Multiplicity corrections. ``fdr`` is Benjamini-Hochberg."""

VCOV = ("CR2", "CR1")
"""Cluster-robust covariances for ``groups=``. ``CR2``, the default: Bell and
McCaffrey's, on the degrees of freedom of the hypothesis (Bell and McCaffrey's
for one row, Hotelling's approximation for several). ``CR1``: the sandwich with
the factor ``G / (G - 1) * (n - 1) / (n - p)`` on ``G - 1`` degrees of
freedom, as statsmodels' ``cov_type="cluster"``."""

FEW_DEGREES = 30
"""A cluster-robust test on fewer degrees of freedom than this warns."""

#: Eigenvalues of a family's ``I - H_gg`` at or below this are taken as zero, as clubSandwich does.
_NULL_EIGENVALUE = 1e-12


def benjamini_hochberg(pvalues):
    """Benjamini-Hochberg adjusted p-values, monotone and clipped to one.

    A ``NaN`` (a component that could not be tested) stays ``NaN`` and does
    not count towards the number of tests. Any other value outside ``[0, 1]``,
    an infinity included, is no p-value and is refused.
    """
    pvalues = np.asarray(pvalues, dtype=np.float64).ravel()
    outside = ~np.isnan(pvalues) & ~((pvalues >= 0) & (pvalues <= 1))
    if outside.any():
        first = int(np.flatnonzero(outside)[0])
        raise ValueError(
            f"p-values lie in [0, 1], and NaN marks one not tested; entry {first} is "
            f"{float(pvalues[first])}"
        )
    adjusted = np.full(pvalues.size, np.nan)
    finite = np.isfinite(pvalues)
    values = pvalues[finite]
    n = values.size
    if n == 0:
        return adjusted
    order = np.argsort(values)
    ranked = values[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    corrected = np.empty(n)
    corrected[order] = np.minimum(ranked, 1.0)
    adjusted[finite] = corrected
    return adjusted


def _constant_columns(matrix) -> np.ndarray:
    """Which columns are a nonzero constant, and so serve as an intercept.

    Constancy is exact equality: a tolerance would take a covariate of tiny
    scale for a constant, and a column of zeros is no intercept at all.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape[0] == 0:
        return np.zeros(matrix.shape[1], dtype=bool)
    return np.all(matrix == matrix[:1], axis=0) & (matrix[0] != 0)


def _scaled_svd(matrix):
    """The design with unit-norm columns: its singular values above rounding, and their directions.

    Judged on unit-norm columns, a design's rank and inverse do not depend on
    the units its covariates are in. Beside an intercept, a raw streamline
    count (about 1e7) or a date in seconds (1e9) leaves ``X'X`` too
    ill-conditioned to invert in float64 -- its condition is the square of
    ``X``'s -- and leaves ``X`` itself one whose small singular direction a
    tolerance relative to its largest drops. Returns the column norms (1 for a
    column of zeros), and the singular values kept with their left and right
    singular vectors, by NumPy's ``matrix_rank`` rule.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=0)
    norms = np.where(norms > 0, norms, 1.0)
    if 0 in matrix.shape:
        return norms, np.zeros((matrix.shape[0], 0)), np.zeros(0), np.zeros((0, matrix.shape[1]))
    left, singular, right = np.linalg.svd(matrix / norms, full_matrices=False)
    keep = singular > singular.max() * max(matrix.shape) * np.finfo(float).eps
    return norms, left[:, keep], singular[keep], right[keep]


def _rank(matrix) -> int:
    """The design's rank, judged on unit-norm columns."""
    return int(_scaled_svd(matrix)[2].size)


def _gram_factor(matrix) -> np.ndarray:
    """``A`` such that ``A A'`` is a generalized inverse of ``X'X``, from ``X`` itself.

    ``A = D^-1 V S^-1`` for ``X D^-1 = U S V'``: ``A A'`` is the inverse when
    ``X`` has full column rank, and otherwise a generalized inverse, which
    gives every estimable combination of the coefficients its variance. A
    variance is then the sum of squares of ``w @ A``, rather than the small
    difference of the large entries an ill-conditioned inverse holds.
    """
    norms, _, singular, right = _scaled_svd(matrix)
    return (right.T / singular) / norms[:, None]


def _spans_constant(matrix, rank: int | None = None) -> bool:
    """Whether the columns can reproduce a constant, and so absorb a shift of the response.

    A constant column can; so can columns that only combine into one, as dummy
    codes for every level of a factor sum to one. Judged by the numerical rank
    the degrees of freedom are counted with: a constant adds nothing to it.
    ``rank`` is the matrix's own rank, when already known.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2 or 0 in matrix.shape:
        return False
    if rank is None:
        rank = _rank(matrix)
    with_constant = np.column_stack([matrix, np.ones(matrix.shape[0])])
    return _rank(with_constant) == rank


def _missing_labels(labels: np.ndarray) -> np.ndarray:
    """Which group labels are missing: ``NaN``, ``None``, or an empty or blank string.

    Coded like any other label, the missing ones would make one family of
    every subject without one: ``np.unique`` takes all NaNs for one value.
    """
    if labels.dtype.kind in "fc":
        return np.isnan(labels)
    if labels.dtype.kind in "US":
        return np.char.str_len(np.char.strip(labels)) == 0
    if labels.dtype.kind == "O":
        return np.array([_is_missing(label) for label in labels], dtype=bool)
    return np.zeros(labels.size, dtype=bool)


def _is_missing(label) -> bool:
    if label is None:
        return True
    if isinstance(label, (str, bytes)):
        return not label.strip()
    try:
        return bool(label != label)  # NaN, and NaT, are unequal to themselves
    except TypeError:  # pandas' NA will not say whether it equals itself
        return True


def _design_matrix(design, add_intercept):
    design = np.asarray(design, dtype=np.float64)
    if design.ndim == 1:
        design = design[:, None]
    if not add_intercept:
        return design
    # Always column 0, so that ``terms`` keep meaning the same columns whatever
    # the covariates hold. A constant column beside it is either the caller's
    # own intercept or a covariate that does not vary in these subjects (one
    # sex), and taking it silently for either misnumbers the columns of whoever
    # meant the other: it is refused. A column of zeros can be neither, and is
    # kept: it fits as nothing and counts for nothing in the degrees of
    # freedom, which is what a dummy for a level absent from a stratum should do.
    if design.shape[0]:
        constant = np.flatnonzero(_constant_columns(design))
        if constant.size:
            j = int(constant[0])
            raise ValueError(
                f"column {j} of the design (column {j + 1} of the design matrix, as terms= "
                "counts with the intercept as column 0) is constant, so it duplicates the "
                "intercept: if it is your own intercept, pass add_intercept=False; if it is a "
                "covariate that does not vary in these subjects (one sex, say), drop it"
            )
    return np.column_stack([np.ones(design.shape[0]), design])


@dataclass(frozen=True)
class Design:
    """A design matrix whose columns have names: what :func:`design` builds.

    :func:`local_test` takes one in place of an array, and then takes names
    where it takes column indices: ``terms=["sex"]`` tests every column a
    covariate brought in -- all the dummies of a factor at once -- and a
    contrast can be written ``{"site[B]": 1, "site[C]": -1}``.
    """

    matrix: np.ndarray
    """``(n_subjects, n_columns)``, the intercept as column 0 when there is one."""
    names: tuple
    """A name for every column: ``intercept``, a covariate's name, or
    ``factor[level]`` for the dummy of a factor's level."""
    covariates: dict
    """``{covariate: (column, ...)}``, the columns each covariate brought in."""

    def columns(self, term) -> list:
        """The columns a name stands for: a covariate's, or one column's; an index stays."""
        if isinstance(term, (int, np.integer)) and not isinstance(term, (bool, np.bool_)):
            return [int(term)]
        name = str(term)
        if name in self.covariates:
            return list(self.covariates[name])
        if name in self.names:
            return [self.names.index(name)]
        close = difflib.get_close_matches(name, [*self.covariates, *self.names], n=3)
        hint = f"; did you mean {' or '.join(repr(c) for c in close)}?" if close else ""
        raise ValueError(f"the design has no covariate or column {name!r}{hint}")


def _is_number(value) -> bool:
    """A number, as opposed to text that reads as one: ``"01"`` is a code."""
    return isinstance(value, (numbers.Real, np.bool_)) and not isinstance(value, str)


def _level(value) -> str:
    """A factor level's name: a whole number without its ``.0``, text as written."""
    if _is_number(value) and not isinstance(value, (bool, np.bool_)):
        if isinstance(value, numbers.Integral):  # through float, codes past 2**53 would merge
            return str(int(value))
        number = float(value)
        return str(int(number)) if number.is_integer() else str(number)
    return str(value).strip()


def design(
    covariates, intercept: bool = True, reference=None, categorical=(), missing=None
) -> Design:
    """A design matrix with named columns, from named covariates.

    Parameters
    ----------
    covariates
        ``{name: values}``, one value per subject in each: a table's columns,
        or :attr:`sbci.LoadedCohort.covariates` as it is. A pandas DataFrame
        is taken as its columns.
    intercept
        Put a column of ones first, named ``intercept``. Without it the first
        factor is coded with a column for every level, which together stand in
        for the intercept, as R's ``~ 0 + factor`` does.
    reference
        ``{factor: level}``, the level a factor's dummies are coded against;
        by default its first in order: as numbers when every level reads as
        one, so that 2 comes before 10, and as text otherwise.
    categorical
        Covariates to take as factors although their values are numbers, as a
        site coded 1, 2, 3. Text is a factor anyway, whatever it reads as:
        codes ``"01"``, ``"02"`` are levels, not a number.
    missing
        The cells read as missing besides ``None`` and NaN: by default the
        markers :func:`sbci.load_cohort` reads by default (``NA``, ``n/a``, an
        empty cell ...). Pass ``()`` where such a cell is a value -- a site
        coded ``NA``, kept by ``load_cohort(keep_default_missing=False)``.

    A number enters as it is. A factor of ``L`` levels enters as ``L - 1``
    columns of zeros and ones, one per level but the reference, named
    ``factor[level]``; beside the intercept each one's coefficient is that
    level's difference from the reference. A missing value is refused --
    leave those subjects out first, as :func:`sbci.load_cohort` does with
    ``require=`` -- and so is a covariate that does not vary.

    Examples
    --------
    >>> d = design({"age": [22.0, 30.0, 35.0, 28.0], "sex": ["F", "M", "M", "F"]})
    >>> d.names
    ('intercept', 'age', 'sex[M]')
    >>> d.matrix[:, 2]
    array([0., 1., 1., 0.])
    >>> d.columns("sex")
    [2]
    """
    from .cohort import MISSING, _is_frame, _markers, _missing

    if _is_frame(covariates):  # a DataFrame, read without importing pandas
        header = list(covariates.columns)
        covariates = {name: covariates.iloc[:, j] for j, name in enumerate(header)}
        if len(covariates) < len(header):
            repeated = next(name for name in header if header.count(name) > 1)
            raise ValueError(f"the table has two columns named {repeated!r}; rename one")
    if not isinstance(covariates, Mapping) or not covariates:
        raise ValueError(
            "design() takes a dict of named covariates, one value per subject, or a DataFrame "
            "of them"
        )
    markers = MISSING if missing is None else _markers(missing)
    reference = {str(k): v for k, v in (reference or {}).items()}
    categorical = {categorical} if isinstance(categorical, str) else {str(c) for c in categorical}
    unknown = sorted((set(reference) | categorical) - {str(k) for k in covariates})
    if unknown:
        raise ValueError(f"reference= and categorical= name covariates not given: {unknown}")
    if len({str(k) for k in covariates}) < len(covariates):
        raise ValueError("two covariates have one name once written as text, as 1 and '1' do")
    flat = {str(k): np.asarray(v, dtype=object) for k, v in covariates.items()}
    deep = sorted(name for name, cells in flat.items() if cells.ndim > 1)
    if deep:
        raise ValueError(f"{deep[0]} is {flat[deep[0]].ndim}-D; a covariate is one value a subject")
    cells_of = {name: list(cells.ravel()) for name, cells in flat.items()}
    lengths = {name: len(cells) for name, cells in cells_of.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"the covariates differ in length: {lengths}")
    n = next(iter(lengths.values()))
    if n == 0:
        raise ValueError("the covariates hold no subjects")
    columns: list = []
    names: list = []
    groups: dict = {}
    every_level = not intercept  # the first factor, coded in full, stands in for the intercept
    if intercept:
        columns.append(np.ones(n))
        names.append("intercept")
        groups["intercept"] = (0,)
    for name, cells in cells_of.items():
        gaps = [i for i, value in enumerate(cells) if _missing(value, markers)]
        if gaps:
            count = len(gaps)
            raise ValueError(
                f"{name} has {count} missing value{'s' if count > 1 else ''} (the first in row "
                f"{gaps[0]}, {cells[gaps[0]]!r}): leave those subjects out first, as "
                "load_cohort(require=...) does -- or, where such a cell is a value (a site coded "
                "NA), pass missing=() as load_cohort(keep_default_missing=False) keeps them"
            )
        numbers = None
        if name not in categorical and all(_is_number(value) for value in cells):
            numbers = np.array([float(value) for value in cells])
        if numbers is not None:
            if name in reference:
                raise ValueError(
                    f"{name} is numbers, which enter as they are; reference= codes a factor, so "
                    f"name {name} in categorical= too to take its values as levels"
                )
            if not np.isfinite(numbers).all():
                first = int(np.flatnonzero(~np.isfinite(numbers))[0])
                raise ValueError(f"{name} is infinite in row {first}; a design has no fit for it")
            if np.all(numbers == numbers[0]):
                raise ValueError(f"{name} does not vary in these subjects; drop it")
            groups[name] = (len(columns),)
            columns.append(numbers)
            names.append(name)
            continue
        labels = np.array([_level(value) for value in cells])
        try:
            levels = sorted(set(labels.tolist()), key=lambda level: (float(level), level))
        except ValueError:
            levels = sorted(set(labels.tolist()))
        if len(levels) < 2:
            raise ValueError(f"{name} has one level in these subjects, {levels[0]!r}; drop it")
        base = _level(reference[name]) if name in reference else levels[0]
        if base not in levels:
            raise ValueError(f"{name} has no level {base!r}; its levels are {levels}")
        if every_level:
            base, every_level = None, False
        indices = []
        for level in levels:
            if level == base:
                continue
            indices.append(len(columns))
            columns.append((labels == level).astype(np.float64))
            names.append(f"{name}[{level}]")
        groups[name] = tuple(indices)
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"two columns would be named {repeated}; rename a covariate")
    return Design(matrix=np.column_stack(columns), names=tuple(names), covariates=groups)


def _estimable(matrix, rows) -> np.ndarray:
    """Which rows ``c`` make ``c @ beta`` estimable: ``c`` lies in the design's row space.

    Judged on unit-norm columns, where ``c @ beta`` is ``(c / norms) @ (norms *
    beta)``, against orthonormal directions: a projector built from the
    design's own pseudo-inverse is only as accurate as the design is well
    conditioned, and a covariate in large units made it refuse estimable
    contrasts.
    """
    rows = np.atleast_2d(np.asarray(rows, dtype=np.float64))
    norms, _, _, right = _scaled_svd(matrix)
    scaled = rows / norms
    gap = np.linalg.norm(scaled - (scaled @ right.T) @ right, axis=1)
    return gap <= 1e-8 * np.maximum(np.linalg.norm(scaled, axis=1), 1e-300)


def _described(weights, labels) -> str:
    """A contrast row in the design's names: ``a - b``, ``0.5 a + 0.5 b``."""
    parts: list = []
    for weight, label in zip(weights, labels, strict=True):
        if weight == 0:
            continue
        term = label if abs(weight) == 1 else f"{abs(weight):g} {label}"
        if parts:
            parts.append(f"{'+' if weight > 0 else '-'} {term}")
        else:
            parts.append(term if weight > 0 else f"-{term}")
    return " ".join(parts)


def _contrast_matrix(contrast, named, n_terms) -> np.ndarray:
    """``(q, n_columns)`` weights from an array, a dict of column names, or a list of dicts."""

    def row_from(weights) -> np.ndarray:
        row = np.zeros(n_terms)
        for key, weight in weights.items():
            if named is None and not isinstance(key, (int, np.integer)):
                raise ValueError("a contrast by column name needs a design built with design()")
            columns = named.columns(key) if named is not None else [int(key)]
            if len(columns) != 1:
                listed = ", ".join(named.names[j] for j in columns)
                raise ValueError(
                    f"{key!r} stands for {len(columns)} columns ({listed}); give each its weight"
                )
            if not 0 <= columns[0] < n_terms:
                raise ValueError(f"contrast column {columns[0]} is outside the design")
            row[columns[0]] += float(weight)
        return row

    if isinstance(contrast, Mapping):
        rows = np.atleast_2d(row_from(contrast))
    elif isinstance(contrast, (list, tuple)) and contrast and isinstance(contrast[0], Mapping):
        rows = np.vstack([row_from(one) for one in contrast])
    else:
        rows = np.atleast_2d(np.asarray(contrast, dtype=np.float64))
        if rows.ndim != 2 or rows.shape[1] != n_terms:
            raise ValueError(
                f"a contrast weighs the design's {n_terms} columns; got shape {rows.shape}"
            )
    if not np.isfinite(rows).all():
        raise ValueError("a contrast's weights must be finite")
    if not np.any(rows, axis=1).all():
        raise ValueError("a contrast row of zeros tests nothing")
    return rows


@dataclass
class LocalTest:
    """What :func:`local_test` returns: one test per column of the scores.

    The columns are the components of a reduction, or any per-subject
    features -- vertex strengths, coupling maps, region pairs -- each tested
    on its own and corrected across all of them.
    """

    statistic: np.ndarray
    """``(n_columns,)`` F statistic for the tested hypothesis; ``NaN`` where a
    column has no residual variance or non-finite scores and so cannot be
    tested. With ``groups=`` it is the Wald statistic over ``q``, and under
    CR2 with several rows Hotelling's approximation scales it by
    ``(eta - q + 1) / eta``, so that :attr:`pvalue` is its F tail on
    :attr:`numerator_dof` and :attr:`df` degrees of freedom either way."""
    pvalue: np.ndarray
    """``(n_columns,)`` unadjusted p-values, ``NaN`` where the statistic is."""
    adjusted: np.ndarray
    """``(n_columns,)`` p-values after the multiplicity correction."""
    coefficients: np.ndarray
    """``(n_columns, n_terms)`` fitted regression coefficients."""
    residual_dof: int
    """Residual degrees of freedom of each column's model."""
    numerator_dof: int
    """Degrees of freedom of the tested hypothesis."""
    method: str
    """The correction that produced :attr:`adjusted`."""
    permutations: int = 0
    """How many permutations produced the p-values, or 0 if parametric."""
    terms: tuple = ()
    """Columns of the design matrix that were tested, or that the contrast weighs."""
    n_groups: int = 0
    """How many groups (families) the subjects fall in when ``groups=`` was
    given; 0 for independent subjects."""
    names: tuple = ()
    """The design's column names when it had them (:func:`design`), else empty."""
    contrast: np.ndarray | None = None
    """``(q, n_terms)`` weights of the contrast tested, ``None`` when ``terms`` were."""
    estimate: np.ndarray | None = None
    """``(n_columns, q)``: what was tested, estimated -- each tested column's
    coefficient, or each contrast row applied to the coefficients."""
    estimate_errors: np.ndarray | None = None
    """``(n_columns, q)`` standard errors of :attr:`estimate`; ``NaN`` where a
    row is not estimable on its own (a factor coded at every level beside the
    intercept)."""
    standard_errors: np.ndarray | None = None
    """``(n_columns, n_terms)`` standard errors of every coefficient, likewise;
    with CR2, ``NaN`` too for a coefficient only one family's subjects
    estimate, whose variance the families cannot show."""
    interval_dof: int | np.ndarray = 0
    """Degrees of freedom of the t intervals of :attr:`estimate`:
    :attr:`residual_dof`, or ``n_groups - 1`` with ``vcov="CR1"``; with CR2 an
    array, Bell and McCaffrey's degrees of freedom of each row of the estimate."""
    partial_r2: np.ndarray | None = None
    """``(n_columns,)`` share of what the hypothesis's reduced model leaves
    unexplained that the tested part explains: an effect size, from the fits."""
    df: float = np.nan
    """Denominator degrees of freedom of the F test: :attr:`residual_dof` for
    independent subjects; with ``groups=``, Bell and McCaffrey's for one row
    under CR2 and ``eta - q + 1`` of Hotelling's approximation for several,
    or ``n_groups - 1`` under CR1. The same for every column: it depends on the
    design, the families and the hypothesis, not on the scores."""
    vcov: str = "classical"
    """How the standard errors were computed: ``classical``, ``CR2`` or ``CR1``."""
    coefficient_dof: np.ndarray | None = None
    """``(n_terms,)`` degrees of freedom of each coefficient's t interval, as
    :attr:`interval_dof` is for the estimate's rows."""

    @property
    def groups(self) -> int:
        """:attr:`n_groups` by another name: how many groups, not which."""
        return self.n_groups

    def significant(self, alpha: float = 0.05) -> np.ndarray:
        """Indices of columns whose adjusted p-value is at or below ``alpha``."""
        return np.flatnonzero(self.adjusted <= alpha)

    def interval(self, level: float = 0.95, coefficients: bool = False):
        """Confidence intervals, ``(lower, upper)``, from the t distribution.

        Of :attr:`estimate` by default, ``(n_columns, q)``, on
        :attr:`interval_dof` degrees of freedom; of every coefficient with
        ``coefficients=True``, on :attr:`coefficient_dof`. The standard errors
        are the classical ones, or cluster-robust with ``groups=``; a
        permutation test changes the p-values, not the intervals.
        """
        from scipy.stats import t

        if not 0 < level < 1:
            raise ValueError(f"level must lie between 0 and 1, got {level}")
        if coefficients:
            centre, error = self.coefficients, self.standard_errors
            dof = self.interval_dof if self.coefficient_dof is None else self.coefficient_dof
        else:
            centre, error = self.estimate, self.estimate_errors
            dof = self.interval_dof
        if centre is None or error is None:
            raise ValueError("this result carries no standard errors")
        half = t.ppf(0.5 + level / 2, dof) * np.asarray(error)
        return np.asarray(centre) - half, np.asarray(centre) + half

    def _column(self, term) -> int:
        if isinstance(term, str):
            if term not in self.names:
                raise ValueError(f"no column named {term!r}; the design has {self.names}")
            return self.names.index(term)
        return int(term)

    def effect_map(self, reduction, term=None, alpha: float | None = None):
        """Where on the surface the fitted effect sits.

        Sums the fitted change in connectivity over one endpoint, giving one
        value per vertex. ``term`` is a column of the design matrix, by index
        or by name, and defaults to what was tested: a single contrast's
        estimate, or the first tested column -- not column 0, which is the
        intercept when one was added. With ``alpha`` set, only components
        surviving the correction contribute.
        """
        if term is None and self.contrast is not None:
            if self.contrast.shape[0] != 1:
                raise ValueError("a contrast of several rows has no single effect; pass term=")
            weights = np.asarray(self.estimate)[:, 0]
        else:
            if term is None:
                if not self.terms:
                    raise ValueError("no tested terms recorded; pass term= explicitly")
                term = int(self.terms[0])
            weights = self.coefficients[:, self._column(term)]
        basis = np.asarray(reduction.basis, dtype=np.float64)
        weights = weights * np.asarray(reduction.scales)
        if alpha is not None:
            keep = np.zeros(weights.size, dtype=bool)
            keep[self.significant(alpha)] = True
            weights = np.where(keep, weights, 0.0)
        return (basis * weights) @ (basis.sum(axis=0))

    def to_table(self, path, names=None, level: float = 0.95, index: str = "component"):
        """Write the results to a ``.csv`` or ``.tsv`` table, one row per column tested.

        The columns are ``index`` -- ``component`` by default, counted from 0
        as :meth:`significant` and the reduction's basis count them; ``vertex``
        for a test of per-vertex features -- ``statistic``, ``pvalue``,
        ``adjusted`` and ``partial_r2``; ``tested``, the hypothesis in the
        design's names (``age_band[31-35] - age_band[26-30]``, or the tested
        columns), the same in every row; then what was tested -- ``estimate``,
        ``se`` and its ``level`` interval, ``ci_low`` and ``ci_high``, with
        the tested column's name appended when several were tested -- and the
        fitted coefficient of every design column, ``coef_<name>``. ``names``
        names the design matrix's columns, the intercept included when one was
        added; it defaults to the design's own (:func:`design`), else numbers.
        An untestable column's statistic and p-values are empty cells.

        Examples
        --------
        >>> sex.to_table("sex.csv")  # doctest: +SKIP
        """
        from .export import _write_table

        coefficients = np.asarray(self.coefficients)
        if names is None:
            labels = list(self.names) or [str(j) for j in range(coefficients.shape[1])]
        else:
            labels = [names] if isinstance(names, str) else [str(name) for name in names]
        if len(labels) != coefficients.shape[1]:
            raise ValueError(
                f"{len(labels)} names for the design's {coefficients.shape[1]} columns "
                "(column 0 is the intercept when one was added)"
            )
        if self.contrast is None:
            tested = ", ".join(labels[t] for t in self.terms)
        else:
            tested = "; ".join(_described(row, labels) for row in np.atleast_2d(self.contrast))
        header = [index, "statistic", "pvalue", "adjusted", "partial_r2", "tested"]
        blocks = []
        if self.estimate is not None and self.estimate_errors is not None:
            estimate = np.asarray(self.estimate)
            low, high = self.interval(level)
            if self.contrast is None:
                tags = [labels[t] for t in self.terms]
            else:
                tags = [f"contrast_{r + 1}" for r in range(estimate.shape[1])]
            several = estimate.shape[1] > 1
            for r, tag in enumerate(tags):
                suffix = f"_{tag}" if several else ""
                header += [
                    f"estimate{suffix}",
                    f"se{suffix}",
                    f"ci_low{suffix}",
                    f"ci_high{suffix}",
                ]
                blocks.append((estimate[:, r], self.estimate_errors[:, r], low[:, r], high[:, r]))
        header += [f"coef_{label}" for label in labels]
        effect = (
            self.partial_r2
            if self.partial_r2 is not None
            else np.full(coefficients.shape[0], np.nan)
        )
        rows = (
            [
                k,
                self.statistic[k],
                self.pvalue[k],
                self.adjusted[k],
                effect[k],
                tested,
                *(column[k] for block in blocks for column in block),
                *coefficients[k],
            ]
            for k in range(self.statistic.size)
        )
        return _write_table(path, header, rows)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"<LocalTest {self.statistic.size} columns, "
            f"{self.significant().size} significant at 0.05 ({self.method})>"
        )


def local_test(
    scores,
    design,
    terms=None,
    method: str = "fdr",
    add_intercept: bool = True,
    permutations: int = 0,
    seed=None,
    groups=None,
    contrast=None,
    vcov=None,
) -> LocalTest:
    """Test each column (component or vertex) of the scores for association with the design.

    Fits ``scores[:, k] ~ design`` by least squares for every column and
    tests a hypothesis about its coefficients with an F test -- that the
    ``terms`` columns are zero together, or that a ``contrast`` of them is --
    then corrects across columns. The result carries each tested estimate
    with its standard error and confidence interval
    (:meth:`LocalTest.interval`) and an effect size
    (:attr:`LocalTest.partial_r2`).

    Each column is tested on its own; there is no global test of whether the
    design is associated with any column at all. The smallest
    Bonferroni-adjusted p-value is one: a p-value for "no column is
    associated", valid however the columns depend on each other, if
    conservative::

        result = local_test(scores, d, terms=["sex"], method="bonferroni")
        global_p = np.nanmin(result.adjusted)

    A joint test of ``K`` components turns the regression around: the
    covariate on all of them and the same nuisance covariates, one F test of
    the ``K`` components' coefficients together::

        every = design({**{f"c{k}": scores[:, k] for k in range(K)}, "age": age})
        local_test(sex, every, terms=[f"c{k}" for k in range(K)], groups=families).pvalue[0]

    Parameters
    ----------
    scores
        ``(n_subjects, n_columns)``: a reduction's
        :attr:`~sbci.reduction.Reduction.scores`, whose columns are
        components, or any per-subject features -- a vertex's strength, a
        coupling map, the pairs of a region matrix -- whose columns are tested
        one by one, the correction running across all of them.
    design
        A :class:`Design` from :func:`design`, whose columns have names and
        which brings its own intercept; or an ``(n_subjects, n_covariates)``
        array. Unless ``add_intercept`` is false an intercept is prepended to
        an array as column 0, always, so covariate ``j`` is column ``j + 1``
        whatever the covariates hold, and a constant column is refused: beside
        the prepended intercept it is either an intercept of your own, as
        statsmodels' ``add_constant`` makes one, or a covariate that does not
        vary in these subjects (sex in a single-sex subset), and taking it for
        either would misnumber the columns of whoever meant the other. A column
        of zeros is kept -- it fits as nothing, as a dummy for a level absent
        from a stratum should -- but cannot be tested.
    terms
        Which design columns to test, jointly: integer indices into the final
        design matrix, or with a :class:`Design` names too -- a covariate's
        name stands for all its columns, so ``terms=["site"]`` tests a factor
        of any number of levels at once. Each column at most once. Defaults to
        every non-constant column except the intercept. A design with no
        constant column whose columns still combine into one -- dummy codes for
        every level of a factor, with ``add_intercept=False`` -- has no
        intercept column to leave out, and needs ``terms`` named. A boolean
        array is refused: it would be read as the indices 0 and 1.
    method
        Multiplicity correction, one of :data:`METHODS`.
    add_intercept
        Prepend the intercept to an array as column 0. Pass ``False`` to supply
        it yourself, as a constant column of ``design``; the columns are then
        numbered as given. A design carrying its own constant column needs
        ``add_intercept=False``: until October 2026 such a column was taken
        as the intercept. Dummy codes for every level of a factor carry an
        intercept too, implicitly, and are tested exactly as the same factor
        coded against a reference level with the intercept prepended. A
        :class:`Design` keeps its own intercept, or its lack of one.
    permutations
        If positive, p-values come from a permutation test with this many
        draws rather than from the F distribution. The scheme is
        Freedman-Lane: the residuals of the reduced (nuisance-only) model are
        permuted and its fit added back, which keeps the null exact when the
        tested covariate is correlated with the nuisance ones. Use this when
        the scores are not plausibly Gaussian; the correction is still applied
        to the permutation p-values, and the intervals stay the model's. A
        permuted statistic equal to the observed one counts as exceeding it,
        within rounding (1e-9 of ``F + d/q``), so discrete scores, whose
        permutations tie, give the same p-value however they are scaled.
    seed
        Seed for the permutations.
    groups
        ``(n_subjects,)`` labels, one per subject, for subjects that are not
        independent: the family of each, in a cohort of twins and siblings.
        The hypothesis is then judged by a Wald test with cluster-robust
        standard errors, which allow any dependence inside a family (see
        ``vcov``). Its degrees of freedom, :attr:`LocalTest.df`, follow from
        how many families the tested columns vary across, not from how many
        subjects or families there are: a covariate shared by every family,
        such as sex, gets hundreds; a factor level carried by a handful of
        families, a few. A test on fewer than 30 warns that it rests on few
        families, and a tested column that differs from the rest of the
        design in one family alone -- a level only that family holds -- is
        refused, since the families cannot show its variance. It needs a
        design of full column rank, and cannot be combined with
        ``permutations``. Every subject needs a label: a missing one --
        ``NaN``, ``None``, or an empty or blank string -- is refused, since
        coded like any other label it would put every subject without a family
        into one family together. A subject without a family takes a label of
        its own. Labels that differ as given but are one once written as text,
        1 and ``"1"``, are refused too.
    contrast
        Instead of ``terms``, a contrast of the coefficients to test for zero:
        a weight per design column -- an array of them, or with a
        :class:`Design` a dict by name, ``{"site[B]": 1, "site[C]": -1}`` --
        or several such rows, tested jointly. It has to be estimable from the
        design: a combination the data can tell apart.
    vcov
        With ``groups=``, which cluster-robust errors (:data:`VCOV`). ``"CR2"``,
        the default: Bell and McCaffrey's errors, each family's residuals
        scaled by ``(I - H_gg)^(-1/2)`` for its block ``H_gg`` of the hat
        matrix, which makes them unbiased when the errors are independent
        with equal variance; a single row is tested by t on Bell and
        McCaffrey's degrees of freedom, several by Hotelling's approximation
        (Pustejovsky and Tipton's HTZ), both as R's clubSandwich computes them.
        ``"CR1"``: the sandwich with the factor
        ``G / (G - 1) * (n - 1) / (n - p)`` for ``G`` groups and ``p`` columns
        on ``G - 1`` degrees of freedom, as statsmodels'
        ``OLS(...).fit(cov_type="cluster")``, whatever is tested; it is too
        liberal when few families carry what is tested, and then warns.
        Without ``groups=`` the errors are the classical ones, and ``vcov`` is
        refused.

    Examples
    --------
    >>> d = sbci.stats.design({"group": group, "age": age, "motion": motion})  # doctest: +SKIP
    >>> result = sbci.local_test(reduction.scores, d, terms=["group"])          # doctest: +SKIP
    >>> result.significant(0.05)                                                # doctest: +SKIP
    array([0, 3])
    >>> low, high = result.interval(0.95)                                       # doctest: +SKIP
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if vcov is not None:
        if groups is None:
            raise ValueError(
                "vcov= chooses the cluster-robust errors of groups=; without groups= the "
                "subjects are independent and the errors are the classical ones"
            )
        if vcov not in VCOV:
            raise ValueError(f"vcov must be one of {VCOV}, got {vcov!r}")

    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim == 1:
        scores = scores[:, None]
    named = design if isinstance(design, Design) else None
    if named is not None:
        matrix = np.asarray(named.matrix, dtype=np.float64)
    else:
        matrix = _design_matrix(design, add_intercept)
    n_subjects, n_terms = matrix.shape
    if n_subjects == 0:
        raise ValueError("the design has no subjects")
    if scores.shape[0] != n_subjects:
        raise ValueError(f"{scores.shape[0]} subjects in scores but {n_subjects} in the design")
    bad = np.argwhere(~np.isfinite(matrix))
    if bad.size:
        row, column = (int(i) for i in bad[0])
        label = (
            repr(named.names[column])
            if named is not None
            else f"column {column} of the design matrix"
        )
        raise ValueError(
            f"the design holds a non-finite value ({label}, subject {row}); a missing covariate "
            "is left out with its subject first, and an infinite one has no fit"
        )
    if contrast is not None and terms is not None:
        raise ValueError("give terms= or contrast=, not both")

    hypothesis = None
    if contrast is not None:
        hypothesis = _contrast_matrix(contrast, named, n_terms)
        tested = [int(j) for j in np.flatnonzero(np.any(hypothesis != 0, axis=0))]
    elif terms is None:
        constant = [i for i in range(n_terms) if np.all(matrix[:, i] == matrix[0, i])]
        intercept = [i for i in constant if matrix[0, i] != 0]  # zeros are no intercept
        tested = [i for i in range(n_terms) if i not in constant]
        if not tested:
            raise ValueError("no terms to test; the design is an intercept alone")
        if not intercept and _spans_constant(matrix):
            raise ValueError(
                "the design has no constant column, but its columns combine into one (dummy "
                "codes for every level of a factor do), so the default of testing every column "
                "would test the intercept with them: name the columns to test with terms=, or "
                "code the factor against a reference level and let the intercept be prepended"
            )
    else:
        items = (
            [terms]
            if isinstance(terms, str)
            else list(np.atleast_1d(np.asarray(terms, dtype=object)))
        )
        if not items:
            raise ValueError("terms= is empty; name at least one design column")
        if any(isinstance(item, str) for item in items):
            if named is None:
                raise ValueError("terms by name need a design built with sbci.stats.design()")
            tested = [column for item in items for column in named.columns(item)]
        else:
            requested = np.atleast_1d(np.asarray(terms))
            if requested.dtype.kind not in "iu":
                raise ValueError(
                    f"terms must be integer column indices, got {requested.dtype}; a boolean "
                    "array would be read as the indices 0 and 1"
                )
            tested = [int(t) for t in requested]
        if len(set(tested)) != len(tested):
            raise ValueError(f"terms {tested} name a column more than once")
        outside = [t for t in tested if not 0 <= t < n_terms]
        if outside:
            raise ValueError(
                f"terms {outside} are outside the design's {n_terms} columns (column 0 is "
                "the intercept when one is added)"
            )
        empty = [t for t in tested if not matrix[:, t].any()]
        if empty:
            raise ValueError(
                f"column {empty[0]} of the design matrix is all zeros in these subjects, so "
                "there is nothing in it to test"
            )
        rest = [i for i in range(n_terms) if i not in tested]
        intercept_named = any(
            np.all(matrix[:, t] == matrix[0, t]) and matrix[0, t] != 0 for t in tested
        )
        if (
            not intercept_named
            and _spans_constant(matrix)
            and not (rest and _spans_constant(matrix[:, rest]))
        ):
            raise ValueError(
                "the tested columns combine into a constant the rest of the design does not "
                "hold -- dummy codes for every level of a factor do, with no intercept -- so the "
                "test would take in the intercept: whether every level's mean is zero. Code the "
                "factor against a reference level (design(..., intercept=True)) to test whether "
                "the levels differ, or write the hypothesis out with contrast="
            )

    codes = None
    if groups is not None:
        # Judged on the labels as given: NumPy would turn a NaN in a list of
        # strings into the string "nan", one more family, before it could be seen.
        given = np.asarray(groups, dtype=object).ravel()
        labels = np.asarray(groups).ravel()
        if labels.size != n_subjects:
            raise ValueError(f"{labels.size} group labels for {n_subjects} subjects")
        missing = int(_missing_labels(given).sum())
        if missing:
            raise ValueError(
                f"groups= has {missing} missing label{'s' if missing > 1 else ''}; give every "
                "subject a family, or a label of its own for a subject without one"
            )
        _, codes = np.unique(labels, return_inverse=True)
        if codes.max() + 1 < len(set(given.tolist())):
            # NumPy writes a list of numbers and text all as text, so 1 and "1" were
            # one family (1.0 and "1", written "1.0" and "1", stayed two)
            raise ValueError(
                "two groups= labels that differ as given are one once NumPy reads them together, "
                "as 1 and '1' are, both written as text; give the labels in one type"
            )
        if codes.max() + 1 < 2:
            raise ValueError("groups= needs at least two groups")
        if permutations > 0:
            raise ValueError(
                "permutations= does not respect groups=: shuffling subjects between families "
                "of different make-up is not exchangeable; use the parametric test with groups="
            )

    if hypothesis is None:
        rows = np.eye(n_terms)[tested]
        reduced_columns = [i for i in range(n_terms) if i not in tested]
        reduced = matrix[:, reduced_columns] if reduced_columns else np.zeros((n_subjects, 0))
    else:
        # The model the hypothesis leaves: every fit the design can make that the
        # contrast does not constrain. On unit-length columns, where c @ beta is
        # (c / norms) @ (norms * beta), and inside the design's own row space:
        # with X D^-1 = U S V', beta = V' g with C D^-1 V' g = 0, so the reduced
        # model is U S times that null space, of rank exactly rank(X) - q. Taken
        # as the null space of C alone, it held directions the design cannot
        # see, whose columns were rounding, and lost a degree of freedom to
        # them; in a covariate's large units its rows looked parallel besides
        # (until 6 October 2026).
        rows = hypothesis
        norms, left, kept, right = _scaled_svd(matrix)
        _, singular, _ = np.linalg.svd(hypothesis / norms)
        rank = int((singular > singular.max() * max(hypothesis.shape) * np.finfo(float).eps).sum())
        if rank < hypothesis.shape[0]:
            raise ValueError("the contrast's rows are not independent; drop the redundant ones")
        if not _estimable(matrix, hypothesis).all():
            raise ValueError(
                "the contrast is not estimable from this design: it asks about a combination "
                "of coefficients the data cannot tell apart, such as a column of zeros, or one "
                "dummy of a factor coded at every level beside the intercept"
            )
        _, _, within = np.linalg.svd((hypothesis / norms) @ right.T)
        free = within[rank:].T  # the row space's directions the contrast leaves free
        reduced = (left * kept) @ free if free.shape[1] else np.zeros((n_subjects, 0))

    # Degrees of freedom follow the rank, not the column count: a collinear
    # design (dummy codes for every level plus an intercept) still fits by
    # least squares, but has fewer independent terms than columns. The rank,
    # the fit and the coefficients' covariance are all judged on unit-norm
    # columns, so that a covariate's units change none of them.
    rank_full = _rank(matrix)
    if hypothesis is not None:
        rank_reduced = rank_full - rank  # an estimable contrast of q independent rows takes q
    else:
        rank_reduced = _rank(reduced) if reduced.shape[1] else 0
    residual_dof = n_subjects - rank_full
    numerator_dof = rank_full - rank_reduced
    if numerator_dof == 0:
        raise ValueError("the tested terms are collinear with the rest of the design")
    if residual_dof <= 0:
        raise ValueError(
            f"{n_subjects} subjects cannot fit {rank_full} independent terms; "
            "reduce the design or add subjects"
        )

    def fit(responses, full):
        """Coefficients and residual sums of squares, every column at once.

        A column holding a non-finite score is left out of the solve and comes back
        NaN on its own: LAPACK's least squares scales the whole right-hand side by
        its largest entry, so one infinite score made every column NaN.
        """
        norms = np.linalg.norm(full, axis=0)
        norms = np.where(norms > 0, norms, 1.0)
        finite = np.isfinite(responses).all(axis=0)
        if finite.all():
            scaled, *_ = np.linalg.lstsq(full / norms, responses, rcond=None)
            coefficients = scaled / norms[:, None]
        else:
            coefficients = np.full((full.shape[1], responses.shape[1]), np.nan)
            if finite.any():
                scaled, *_ = np.linalg.lstsq(full / norms, responses[:, finite], rcond=None)
                coefficients[:, finite] = scaled / norms[:, None]
        with np.errstate(invalid="ignore"):
            residual = responses - full @ coefficients
        return coefficients, (residual * residual).sum(axis=0)

    # The scale a residual is judged against is the variation the reduced
    # model has to explain. When its columns can reproduce a constant -- an
    # intercept column, or dummy codes for every level of a factor, which sum
    # to one -- the mean is absorbed, so that is the centred sum of squares:
    # scores sitting at 1e6 with unit spread are as testable as scores at
    # zero. Otherwise it is the plain sum of squares. (Until 6 October 2026
    # only an intercept column counted, and a shift of 1e6 turned every
    # component of a dummy-coded design NaN.)
    magnitude = (scores * scores).sum(axis=0)
    if reduced.shape[1] and _spans_constant(reduced, rank_reduced):
        with np.errstate(invalid="ignore"):  # an infinite score centres to NaN, its own column
            centred = scores - scores.mean(axis=0)
        scale = (centred * centred).sum(axis=0)
    else:
        scale = magnitude
    # Scores agreeing to ten significant digits have no spread at all: what
    # centring leaves is the rounding of the mean, not variance.
    no_spread = scale <= 1e-20 * magnitude

    def f_statistic(reduced_ss, full_ss):
        with np.errstate(divide="ignore", invalid="ignore"):
            value = ((reduced_ss - full_ss) / numerator_dof) / (full_ss / residual_dof)
        # Nothing to test where the reduced model already leaves no residual
        # variance -- constant or non-finite scores -- judged against the
        # scores' own scale, since least squares leaves rounding rather than an
        # exact zero. A perfect fit of a varying response is real, and stays.
        # What is left counts as rounding below ten significant digits of the
        # scores, as for their spread above. (Until 11 October 2026 the bar was
        # five digits, 1e-10 in the sum of squares, and a response whose nuisance
        # explained all but 1e-5 of it came back NaN where the test is sound.)
        untestable = (
            ~np.isfinite(reduced_ss)
            | ~np.isfinite(full_ss)
            | no_spread
            | (reduced_ss <= 1e-20 * scale)
        )
        return np.where(untestable, np.nan, value)

    n_columns = scores.shape[1]
    full_beta, full_ss = fit(scores, matrix)
    coefficients = full_beta.T
    if reduced.shape[1]:
        reduced_beta, reduced_ss = fit(scores, reduced)
        fitted = reduced @ reduced_beta
    else:
        reduced_ss = (scores * scores).sum(axis=0)
        fitted = np.zeros_like(scores)
    statistic = f_statistic(reduced_ss, full_ss)

    # The coefficients' covariance, held as a factor from the design's singular
    # value decomposition rather than formed from X'X, which squares the
    # design's conditioning (until 6 October 2026 a raw streamline count
    # beside the intercept gave the intercept an error of 3.6e-4 for 1.10, and
    # a date in seconds an error 2,400 times too small and the others none):
    # classical, sigma^2 A A' ...
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma2 = full_ss / residual_dof
    factor = _gram_factor(matrix)
    present = np.ones(n_terms, dtype=bool)
    meat = None
    n_groups = 0
    denominator_dof = residual_dof
    kind = "classical"
    families = None
    if codes is not None:
        # ... or the cluster-robust sandwich, A M A'. A column of zeros fits as
        # nothing, and the sandwich is formed without it.
        n_groups = int(codes.max()) + 1
        present = matrix.any(axis=0)
        if rank_full < int(present.sum()):
            raise ValueError(
                "groups= needs a design of full column rank; a constant covariate duplicates "
                "the intercept, and dummy codes for every level of a factor do too"
            )
        kind = vcov or "CR2"
        q = rows.shape[0]
        if n_groups - 1 < q:
            raise ValueError(
                f"{n_groups} groups give a cluster-robust covariance of rank {n_groups - 1} at "
                f"most, too few to test {q} combinations at once: test fewer terms, or use more "
                "groups"
            )
        # What depends on the design and the families alone, once for every column:
        # each family's adjustment, and the degrees of freedom of the hypothesis.
        families = _Families(matrix[:, present], codes, n_groups)
        tested_rows = rows[:, present] @ families.factor
        if families.unseen(tested_rows).any():
            raise ValueError(
                "what is tested is carried by one family alone: a tested column differs from "
                "the rest of the design only in one family's subjects (a level, site or scanner "
                "no other family has), so the families cannot show the variance of its estimate "
                "and groups= cannot test it; merge that level into another, or leave the column "
                "out"
            )
        eta = families.hotelling(tested_rows)
        joint_dof = eta - q + 1  # Hotelling's approximation; Bell and McCaffrey's for q = 1
        if kind == "CR1":
            statistic, factor, meat = _clustered_wald(
                matrix[:, present],
                scores,
                full_beta[present],
                codes,
                n_groups,
                rows[:, present],
                np.isfinite(statistic),
            )
            denominator_dof = n_groups - 1
            if min(joint_dof, denominator_dof) < FEW_DEGREES:
                warnings.warn(
                    f"groups= with vcov='CR1' tests on {denominator_dof} degrees of freedom, but "
                    f"CR2 gives this hypothesis {max(joint_dof, 0.0):.1f}: the tested columns "
                    f"vary across few of the {n_groups} families, and CR1 then rejects a true "
                    "null too often; the default, vcov='CR2', allows for it",
                    UserWarning,
                    stacklevel=2,
                )
        else:
            if not joint_dof > 0:
                raise ValueError(
                    f"the {q} tested rows vary across too few families to be tested together: "
                    f"Hotelling's approximation leaves {joint_dof:.2g} degrees of freedom; test "
                    "them one at a time"
                )
            statistic, factor, meat = _cr2_wald(
                families, scores, full_beta[present], rows[:, present], np.isfinite(statistic)
            )
            statistic = statistic * (joint_dof / eta)  # Hotelling's scaling, 1 for one row
            denominator_dof = joint_dof
            if joint_dof < FEW_DEGREES:
                warnings.warn(
                    f"groups=: the test has {joint_dof:.1f} degrees of freedom, fewer than "
                    f"{FEW_DEGREES}: the tested columns vary across few of the {n_groups} "
                    "families, and the result rests on those few",
                    UserWarning,
                    stacklevel=2,
                )

    def spread(weights):
        """Each column's covariance of ``weights @ beta``, ``(columns, q, q)``."""
        reach = weights[:, present] @ factor
        if meat is None:
            return sigma2[:, None, None] * (reach @ reach.T)[None, :, :]
        return np.einsum("qi,kij,rj->kqr", reach, meat, reach)

    estimable = _estimable(matrix, np.eye(n_terms))
    standard_errors = np.sqrt(np.einsum("kjj->kj", spread(np.eye(n_terms))))
    standard_errors[:, ~estimable] = np.nan
    estimate = coefficients @ rows.T
    estimate_errors = np.sqrt(np.einsum("kqq->kq", spread(rows)))
    # Rows touching a column of zeros are not estimable with groups=; the rest read the sandwich.
    row_estimable = _estimable(matrix, rows) & ~np.any(rows[:, ~present] != 0, axis=1)
    estimate_errors[:, ~row_estimable] = np.nan
    interval_dof = denominator_dof
    coefficient_dof = np.where(estimable, float(denominator_dof), np.nan)
    if kind == "CR2":
        # Each row and each coefficient on its own Bell and McCaffrey degrees of
        # freedom; a coefficient only one family estimates has no CR2 error at all.
        interval_dof = np.where(row_estimable, families.degrees(tested_rows), np.nan)
        reach = np.eye(n_terms)[:, present] @ families.factor
        unseen = families.unseen(reach)
        standard_errors[:, unseen] = np.nan
        coefficient_dof = np.where(estimable & present & ~unseen, families.degrees(reach), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        partial_r2 = np.where(np.isfinite(statistic), (reduced_ss - full_ss) / reduced_ss, np.nan)

    if permutations > 0:
        # Freedman-Lane: permute the residuals of the reduced model, add its fit
        # back, and refit both models to the surrogate scores -- for every
        # column in one solve per permutation.
        rng = np.random.default_rng(seed)
        residuals = scores - fitted
        exceed = np.zeros(n_columns)
        # Permutations of discrete scores give statistics equal to the observed one in
        # exact arithmetic but a few ulps apart in floating point, and which side of it
        # they land on depends on the order of the sums -- on a rescaling of the scores,
        # say. F is a ratio of sums of squares that can nearly cancel, so its rounding
        # scales with F + d / q (the two degrees of freedom); a permuted value within
        # 1e-9 of that counts as a tie, which a permutation p-value counts as exceeding.
        tie = 1e-9 * (np.abs(statistic) + denominator_dof / max(numerator_dof, 1))
        for _ in range(permutations):
            surrogate = fitted + residuals[rng.permutation(n_subjects)]
            _, permuted_full = fit(surrogate, matrix)
            if reduced.shape[1]:
                _, permuted_reduced = fit(surrogate, reduced)
            else:
                permuted_reduced = (surrogate * surrogate).sum(axis=0)
            permuted = f_statistic(permuted_reduced, permuted_full)
            with np.errstate(invalid="ignore"):
                exceed += permuted >= statistic - tie
        pvalue = (exceed + 1) / (permutations + 1)
        pvalue = np.where(np.isfinite(statistic), pvalue, np.nan)
    else:
        from scipy.stats import f as f_distribution

        pvalue = f_distribution.sf(statistic, numerator_dof, denominator_dof)

    if method == "fdr":
        adjusted = benjamini_hochberg(pvalue)
    elif method == "bonferroni":
        # Over the columns that could be tested, as benjamini_hochberg counts them.
        adjusted = np.minimum(pvalue * int(np.isfinite(pvalue).sum()), 1.0)
    else:
        adjusted = pvalue.copy()

    return LocalTest(
        statistic=statistic,
        pvalue=np.asarray(pvalue, dtype=np.float64),
        adjusted=adjusted,
        coefficients=coefficients,
        residual_dof=residual_dof,
        numerator_dof=numerator_dof,
        method=method,
        permutations=permutations,
        terms=tuple(int(t) for t in tested),
        n_groups=n_groups,
        names=tuple(named.names) if named is not None else (),
        contrast=hypothesis,
        estimate=estimate,
        estimate_errors=estimate_errors,
        standard_errors=standard_errors,
        interval_dof=interval_dof,
        partial_r2=partial_r2,
        df=float(denominator_dof),
        vcov=kind,
        coefficient_dof=coefficient_dof,
    )


def _clustered_wald(matrix, scores, beta, codes, n_groups, weights, testable):
    """Wald F statistics with cluster-robust standard errors, and the sandwich's factors.

    For each column, the coefficients' covariance is the sandwich
    ``c * B @ M @ B`` with ``B = (X'X)^-1`` and ``M`` the sum over groups of
    ``(X_g' e_g)(X_g' e_g)'``, where ``e_g`` is the group's residuals and
    ``c = G / (G - 1) * (n - 1) / (n - p)``; the statistic is
    ``b' V^-1 b / q`` over the ``q`` tested combinations ``b = weights @
    beta``. With ``X D^-1 = U S V'`` and ``A = D^-1 V S^-1``, ``B X_g' = A
    U_g'``, so the sandwich is ``A (c M_U) A'``, ``M_U`` summing ``(U_g' e_g)
    (U_g' e_g)'``: products of orthonormal columns, where forming ``B M B``
    itself loses the square of the design's conditioning. Returns the
    statistics, ``A``, and ``c M_U`` for every column.
    """
    n_subjects, n_terms = matrix.shape
    q = weights.shape[0]
    if n_groups - 1 < q:
        raise ValueError(
            f"{n_groups} groups give a cluster-robust covariance of rank {n_groups - 1} at most, "
            f"too few to test {q} combinations at once: test fewer terms, or use more groups"
        )
    residual = scores - matrix @ beta
    norms, left, singular, right = _scaled_svd(matrix)  # of full column rank here
    factor = (right.T / singular) / norms[:, None]
    # Each group's U_g' e_g, for every column: (groups, terms, columns).
    contributions = np.zeros((n_groups, singular.size, scores.shape[1]))
    np.add.at(contributions, codes, left[:, :, None] * residual[:, None, :])
    correction = n_groups / (n_groups - 1) * (n_subjects - 1) / (n_subjects - n_terms)
    meat = correction * np.einsum("gik,gjk->kij", contributions, contributions)
    reach = weights @ factor  # (q, terms)
    block = np.einsum("qi,kij,rj->kqr", reach, meat, reach)
    tested_beta = beta.T @ weights.T  # (columns, q)
    statistic = np.full(scores.shape[1], np.nan)
    for k in np.flatnonzero(testable):
        try:
            solved = np.linalg.solve(block[k], tested_beta[k])
        except np.linalg.LinAlgError:
            continue
        statistic[k] = float(tested_beta[k] @ solved) / q
    return statistic, factor, meat


class _Families:
    """What the CR2 test needs of the design and the families: computed once, used for every column.

    With ``X D^-1 = U S V'`` (unit-norm columns, full column rank) the hat
    matrix is ``U U'``, a family's block of it ``U_g U_g'``, and ``A = D^-1 V
    S^-1`` gives ``X_g A = U_g`` and ``A A' = (X'X)^-1``. Each family's
    adjustment is ``A_g = (I - U_g U_g')^(-1/2)``, a pseudo-inverse square
    root: an eigenvalue at or below 1e-12 counts as zero, as clubSandwich
    counts it. Its eigenvectors there are directions the design fits inside
    the family alone -- a vector on its subjects that lies in the design's span
    -- which the residuals never carry. Kept for every family: ``U_g' A_g``,
    and ``T_g = U_g' A_g U_g`` and ``Q_g = U_g' A_g^2 U_g``, from which the
    degrees of freedom are built. Families are handled a size at a time, as
    stacks of small matrices.
    """

    def __init__(self, matrix, codes, n_groups):
        norms, left, singular, right = _scaled_svd(matrix)  # of full column rank here
        self.matrix = matrix
        self.factor = (right.T / singular) / norms[:, None]
        rank = singular.size
        sizes = np.bincount(codes, minlength=n_groups)
        order = np.argsort(codes, kind="stable")
        starts = np.cumsum(sizes) - sizes
        self.blocks = []  # (members, U_g' A_g) for the families of each size
        shrink, square, blind = [], [], []
        for size in np.unique(sizes):
            members = order[starts[sizes == size][:, None] + np.arange(size)]
            u = left[members]  # (families, size, rank)
            values, vectors = np.linalg.eigh(np.eye(size) - u @ u.transpose(0, 2, 1))
            kept = values > _NULL_EIGENVALUE
            root = np.zeros_like(values)
            root[kept] = 1.0 / np.sqrt(values[kept])
            adjust = (vectors * root[:, None, :]) @ vectors.transpose(0, 2, 1)
            weights = u.transpose(0, 2, 1) @ adjust  # U_g' A_g, (families, rank, size)
            self.blocks.append((members, weights))
            shrink.append(weights @ u)
            square.append(weights @ weights.transpose(0, 2, 1))
            # v' U_g for each direction v the family's residuals cannot carry
            blind.append((vectors.transpose(0, 2, 1) @ u)[~kept])
        self.shrink = np.concatenate(shrink)  # T_g
        self.square = np.concatenate(square)  # Q_g
        self.blind = np.concatenate(blind).reshape(-1, rank)

    def meat(self, residual):
        """``sum_g (U_g' A_g e_g)(U_g' A_g e_g)'`` for every column: ``(columns, rank, rank)``.

        A block of columns at a time, so that the families' contributions never
        hold more than about ``_BLOCK_ELEMENTS`` values.
        """
        rank = self.factor.shape[1]
        columns = residual.shape[1]
        meat = np.zeros((columns, rank, rank))
        for members, weights in self.blocks:
            step = max(1, _BLOCK_ELEMENTS // (members.size * rank))
            for start in range(0, columns, step):
                block = slice(start, start + step)
                contributions = weights @ residual[:, block][members]  # (families, rank, block)
                meat[block] += np.einsum("gik,gjk->kij", contributions, contributions)
        return meat

    def unseen(self, rows) -> np.ndarray:
        """Which rows ``r = c A`` lean, at least in part, on one family's subjects alone.

        ``c @ beta`` weighs the subjects by ``U r'``, and a direction ``v`` the
        design fits inside one family takes ``v' U_g r'`` of it: the residuals
        carry nothing along ``v``, so no cluster-robust error sees that part of
        the variance. This happens exactly when ``c @ beta`` cannot be
        estimated from the other families' subjects.
        """
        rows = np.atleast_2d(rows)
        if not self.blind.size:
            return np.zeros(rows.shape[0], dtype=bool)
        loading = np.abs(self.blind @ rows.T)
        return (loading > 1e-8 * np.linalg.norm(rows, axis=1)).any(axis=0)

    def hotelling(self, rows) -> float:
        """Hotelling's ``eta`` for ``rows`` tested together; for one row, Bell and McCaffrey's df.

        Under a working model of independent errors of equal variance, ``C V C'``
        is ``sum_g P_g' e e' P_g`` with ``P_g = (I - H)_(.g) A_g U_g R'`` for
        ``R = C A``; the covariance of family ``g``'s part with family ``h``'s is
        ``Omega_gh = delta_gh R Q_g R' - (R T_g)(R T_h)'``. Normalized by
        ``W = sum_g Omega_gg``, the expected ``C V C'``, Pustejovsky and Tipton
        (2018) take ``eta = q (q + 1) / sum_st Var(d_st)``, the summed
        variances of ``W^(-1/2) C V C' W^(-1/2)``'s entries, which are
        ``sum_gh (tr Omega_gh)^2 + tr(Omega_gh^2)`` here; for one row it is
        Satterthwaite's ``(sum_g Omega_gg)^2 / sum_gh Omega_gh^2``. The sums
        over pairs of families come from ``sum_g`` of products of the ``R T_g``,
        never a ``G x G`` matrix.
        """
        rows = np.atleast_2d(rows)
        q = rows.shape[0]
        if q == 1:
            return float(self.degrees(rows)[0])
        reach = rows @ self.shrink  # R T_g, (families, q, rank)
        spread = rows @ self.square @ rows.T  # R Q_g R'
        expected = spread.sum(axis=0) - np.einsum("gai,gbi->ab", reach, reach)
        values, vectors = np.linalg.eigh((expected + expected.T) / 2)
        if not values.min() > 1e-12 * max(values.max(), 1e-300):
            return np.nan
        root = (vectors / np.sqrt(values)) @ vectors.T  # W^(-1/2)
        reach = np.einsum("ab,gbj->gaj", root, reach)
        spread = np.einsum("ab,gbc,cd->gad", root, spread, root)
        joint = np.einsum("gab,gcd->abcd", reach, reach)
        across = np.sum(joint * joint) + np.einsum("abcd,cbad->", joint, joint)
        size = np.einsum("gab,gab->g", reach, reach)
        trace = np.einsum("gaa->g", spread)
        within = np.sum(trace * trace - 2.0 * trace * size) + np.sum(
            np.einsum("gab,gba->g", spread, spread)
            - 2.0 * np.einsum("gab,gbc,gac->g", spread, reach, reach)
        )
        return q * (q + 1) / (across + within)

    def degrees(self, rows) -> np.ndarray:
        """Bell and McCaffrey's degrees of freedom of each row on its own: ``(rows,)``.

        :meth:`hotelling` for one row, every row at once: with ``f_g = r T_g``
        and ``e_g = r Q_g r'``, ``(sum_g e_g - |f_g|^2)^2`` over ``sum_g e_g^2 -
        2 e_g |f_g|^2`` plus ``|sum_g f_g' f_g|^2``. ``NaN`` for a row of zeros.
        """
        rows = np.atleast_2d(rows)
        reach = rows @ self.shrink  # (families, rows, rank)
        spread = np.sum((rows @ self.square) * rows, axis=-1)  # (families, rows)
        size = np.sum(reach * reach, axis=-1)
        expected = spread.sum(axis=0) - size.sum(axis=0)
        stacked = reach.transpose(1, 2, 0)  # (rows, rank, families)
        joint = stacked @ stacked.transpose(0, 2, 1)
        squares = (
            np.sum(spread * spread, axis=0)
            - 2.0 * np.sum(spread * size, axis=0)
            + np.sum(joint * joint, axis=(1, 2))
        )
        # expected is |r|^2 when no family's residuals miss a direction, and r = 0 has none
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(
                expected > 1e-12 * np.sum(rows * rows, axis=1),
                expected * expected / squares,
                np.nan,
            )


def _cr2_wald(families, scores, beta, weights, testable):
    """Wald F statistics with Bell and McCaffrey's CR2 errors, and the sandwich's factors.

    As :func:`_clustered_wald`, with each family's residuals adjusted by its
    ``A_g`` (:class:`_Families`) and no small-sample factor: the coefficients'
    covariance is ``A M_U A'``, ``M_U`` summing ``(U_g' A_g e_g)(U_g' A_g
    e_g)'``. Returns the statistics, ``b' V^-1 b / q``, ``A`` and ``M_U``.
    """
    residual = scores - families.matrix @ beta
    meat = families.meat(residual)
    reach = weights @ families.factor
    block = np.einsum("qi,kij,rj->kqr", reach, meat, reach)
    tested_beta = beta.T @ weights.T  # (columns, q)
    q = weights.shape[0]
    statistic = np.full(scores.shape[1], np.nan)
    columns = np.flatnonzero(testable)
    if q == 1:  # b^2 / v, every column at once
        variance = block[columns, 0, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            statistic[columns] = np.where(
                variance > 0, tested_beta[columns, 0] ** 2 / variance, np.nan
            )
        return statistic, families.factor, meat
    for k in columns:
        try:
            solved = np.linalg.solve(block[k], tested_beta[k])
        except np.linalg.LinAlgError:
            continue
        statistic[k] = float(tested_beta[k] @ solved) / q
    return statistic, families.factor, meat


# --- test-retest -------------------------------------------------------------------

ICC_KINDS = ("agreement", "consistency")
"""What :func:`icc` measures: absolute agreement, ICC(2,1), or consistency, ICC(3,1)."""


def icc(sessions, kind: str = "agreement") -> np.ndarray:
    """Test-retest reliability of every feature: the intraclass correlation across sessions.

    Parameters
    ----------
    sessions
        ``(k, n_subjects, n_features)``, or a list of ``k`` arrays of
        ``(n_subjects, n_features)``: the same features measured ``k >= 2``
        times on the same subjects, in one subject order -- two days' FC, or
        two halves of the same streamlines. A 2-D array is refused rather than
        guessed at: one feature measured ``k`` times is ``(k, n_subjects, 1)``.
    kind
        ``"agreement"``, Shrout and Fleiss's ICC(2,1) (McGraw and Wong's
        ICC(A,1)): two-way random effects, absolute agreement, so a shift
        between sessions counts against it; or ``"consistency"``, ICC(3,1)
        (ICC(C,1)): a shift between sessions forgiven.

    Returns
    -------
    ``(n_features,)``, from each feature's two-way ANOVA mean squares between
    subjects (``MSR``), between sessions (``MSC``) and residual (``MSE``)::

        agreement    (MSR - MSE) / (MSR + (k - 1) MSE + k (MSC - MSE) / n)
        consistency  (MSR - MSE) / (MSR + (k - 1) MSE)

    ``MSE`` comes from the data centred on both their subject and their
    session means, so it is never negative, and data that are each
    subject's level plus each session's have none: their consistency is 1
    exactly. A sum of squares below 1e-20 of the data's own (agreement to
    about ten significant digits) is rounding, and counts as zero.

    ``NaN`` where a feature has a missing value; where it does not vary
    beyond rounding -- its sum of squares about the mean is below 1e-20 of
    its sum of squares, so a feature of 1e6 plus a spread of 1e-5 counts as
    constant; or where the formula's denominator is not positive, as with
    two subjects and two sessions whose subject and session means all
    agree. A feature that differs between sessions but not between subjects
    -- every subject reads the same on each day -- has agreement 0 and
    consistency ``NaN``: no subject stands apart, and no error measures it.

    Examples
    --------
    >>> ratings = np.array([[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8],
    ...                     [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]], dtype=float)
    >>> sessions = ratings.T[:, :, None]          # Shrout and Fleiss (1979), Table 2
    >>> round(float(icc(sessions)[0]), 2), round(float(icc(sessions, "consistency")[0]), 2)
    (0.29, 0.71)
    """
    if kind not in ICC_KINDS:
        raise ValueError(f"kind must be one of {ICC_KINDS}, got {kind!r}")
    data = np.asarray(sessions, dtype=np.float64)
    if data.ndim != 3:
        # read as (k, n_subjects, 1), one session's 2-D array went through as n_subjects sessions
        hint = (
            ": one session alone has nothing to agree with, and k sessions of one feature are "
            "(k, n_subjects, 1)"
            if data.ndim == 2
            else ""
        )
        raise ValueError(
            f"sessions are (k, n_subjects, n_features), or a list of (n_subjects, n_features) "
            f"arrays; got shape {data.shape}{hint}"
        )
    k, n, _ = data.shape
    if k < 2 or n < 2:
        raise ValueError(f"an ICC needs two sessions and two subjects at least; got {k} and {n}")
    grand = data.mean(axis=(0, 1))
    subject_means = data.mean(axis=0)
    session_means = data.mean(axis=1)
    between_subjects = k * ((subject_means - grand) ** 2).sum(axis=0)
    between_sessions = n * ((session_means - grand) ** 2).sum(axis=0)
    # The residual from the data centred on both its subjects and its sessions: never
    # negative, and exactly zero for data that are a subject's level plus a session's.
    # Taken as the total less the two others, it is rounding of either sign where those
    # cancel, and a feature only the sessions move would read 1, -1 or NaN at random.
    residual = ((data - subject_means[None] - session_means[:, None] + grand) ** 2).sum(axis=(0, 1))
    magnitude = (data * data).sum(axis=(0, 1))
    # A sum of squares below ten significant digits of the data's is rounding: zero.
    between_subjects = np.where(between_subjects > 1e-20 * magnitude, between_subjects, 0.0)
    residual = np.where(residual > 1e-20 * magnitude, residual, 0.0)
    msr = between_subjects / (n - 1)
    msc = between_sessions / (k - 1)
    mse = residual / ((n - 1) * (k - 1))
    if kind == "agreement":
        denominator = msr + (k - 1) * mse + k * (msc - mse) / n
    else:
        denominator = msr + (k - 1) * mse
    with np.errstate(invalid="ignore", divide="ignore"):
        value = (msr - mse) / denominator
    # A feature that agrees with itself to ten significant digits does not vary:
    # what is left is the rounding of its mean, which over itself reads 1, as a
    # constant 0.1 did until 6 October 2026.
    spread = ((data - grand) ** 2).sum(axis=(0, 1))
    varies = spread > 1e-20 * magnitude
    usable = np.isfinite(data).all(axis=(0, 1)) & varies & (denominator > 0)
    return np.where(usable, value, np.nan)


@dataclass
class Identification:
    """What :func:`identification` returns: how well each subject's two sessions pick each other."""

    similarity: np.ndarray
    """``(n, n)``: Pearson's r of subject ``i``'s first session with subject ``j``'s second."""
    accuracy: tuple
    """``(first to second, second to first)``: the share of subjects whose own other session
    is the most similar of all subjects'. A subject whose own session ties with others for
    the most similar, ``t`` sessions in all, counts ``1/t``, whatever the subjects' order."""
    within: float
    """Mean similarity of a subject's two sessions: the diagonal."""
    between: float
    """Mean similarity of two subjects' sessions: off the diagonal. Amico and Goni's
    differential identifiability is ``100 * (within - between)``."""
    features: int
    """How many features entered: those present in every subject's two sessions."""


#: Values, subjects times features, that :func:`identification` holds in float64 at a time.
_BLOCK_ELEMENTS = 1 << 24


def _identified(similarity) -> float:
    """The share of rows whose own column is their largest, a ``t``-way tie counting ``1/t``.

    ``argmax`` gave a tie to its first column, so the share depended on the subjects' order.
    """
    best = similarity == similarity.max(axis=1, keepdims=True)
    return float((np.diagonal(best) / best.sum(axis=1)).mean())


def identification(first, second) -> Identification:
    """Whether each subject's second session is most like its own first: connectome fingerprinting.

    Finn et al. (Nature Neuroscience, 2015) identified subjects from their
    functional connectomes across days. ``first`` and ``second`` are
    ``(n_subjects, n_features)`` in one subject order -- whole connectomes'
    upper triangles, region matrices, maps. A feature missing in any subject
    is left out of every comparison; every other one enters, including a
    feature that is the same in every subject -- a pair of vertices no
    streamline reaches, zero throughout -- which tells no one apart but still
    shifts every correlation. So to compare two sets of features, or one
    connectome at two bandwidths, pass only the features that vary in both:
    this function does not drop them. The similarity is
    Pearson's r across features, summed in float64 a block of features at a
    time: float32 input is not copied whole, so a hundred whole ico4
    connectomes fit, and the sums keep float64's precision, which they need.
    Smoothed SC is mostly near zero with a few large values, and float32
    sums over its millions of pairs drift by more than a percent, to
    correlations above one. A subject is identified when its own other
    session is the most similar; when ``t`` sessions tie exactly for the
    most similar, its own among them, it counts ``1/t``, so the accuracy
    does not depend on the order the subjects come in.

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> trait = rng.standard_normal((5, 40))
    >>> result = identification(trait + 0.3 * rng.standard_normal((5, 40)),
    ...                         trait + 0.3 * rng.standard_normal((5, 40)))
    >>> result.accuracy
    (1.0, 1.0)
    """
    one, two = np.asarray(first), np.asarray(second)
    if one.ndim != 2 or one.shape != two.shape:
        raise ValueError(
            f"first and second are (n_subjects, n_features) alike; got {one.shape} and {two.shape}"
        )
    n = one.shape[0]
    if n < 2:
        raise ValueError("identification needs two subjects at least")
    present = np.isfinite(one).all(axis=0) & np.isfinite(two).all(axis=0)
    if not present.any():
        raise ValueError("no feature is present in every subject")
    columns = np.flatnonzero(present)
    if columns.size < 2:
        raise ValueError(
            f"{columns.size} feature present in every subject: a correlation across features "
            "needs two at least"
        )
    step = max(1, _BLOCK_ELEMENTS // n)
    if columns.size == present.size:
        blocks = [slice(start, start + step) for start in range(0, columns.size, step)]
    else:
        blocks = [columns[start : start + step] for start in range(0, columns.size, step)]

    means = [
        sum(rows[:, block].sum(axis=1, dtype=np.float64) for block in blocks) / columns.size
        for rows in (one, two)
    ]
    squares = np.zeros((2, n))
    cross = np.zeros((n, n))
    for block in blocks:
        a = np.asarray(one[:, block], dtype=np.float64) - means[0][:, None]
        b = np.asarray(two[:, block], dtype=np.float64) - means[1][:, None]
        squares[0] += np.einsum("ij,ij->i", a, a)
        squares[1] += np.einsum("ij,ij->i", b, b)
        cross += a @ b.T
    norms = np.sqrt(squares)
    if not (norms > 0).all():
        raise ValueError("a subject's features do not vary, so it has no correlation with any")
    similarity = cross / np.outer(norms[0], norms[1])
    off = ~np.eye(n, dtype=bool)
    return Identification(
        similarity=similarity,
        accuracy=(_identified(similarity), _identified(similarity.T)),
        within=float(np.diag(similarity).mean()),
        between=float(similarity[off].mean()),
        features=int(present.sum()),
    )

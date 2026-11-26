"""The one object a user of this package holds: :class:`ContinuousConnectome`."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np

from . import grid, io, parcellation, spec
from .atlas import Atlas, load_atlas
from .errors import InvalidFileError
from .metadata import Metadata

COMPUTATIONAL_SUFFIXES = (".h5", ".hdf5")
"""How a computational file may be named: what :meth:`ContinuousConnectome.load`
reads and :meth:`ContinuousConnectome.save` agrees to write, in any case."""


def is_computational_name(path) -> bool:
    """Whether ``path`` is named as a computational file: ``.h5`` or ``.hdf5``, in any case.

    The one rule :meth:`ContinuousConnectome.load`, :meth:`ContinuousConnectome.save`
    and ``sbci validate`` share. A name that is only the suffix, ``.h5``, is a hidden
    file with no suffix at all, and is not one.
    """
    return "".join(Path(path).suffixes).lower().endswith(COMPUTATIONAL_SUFFIXES)


class ContinuousConnectome:
    """A continuous connectome on the ico4 surface grid.

    Connectivity is held as the strict upper triangle in float32, the form it
    takes on disk, and expanded on demand. A structural connectome is a
    nonnegative density; a functional one carries signed values in the same
    layout.

    Construct instances with :meth:`load` rather than directly -- the
    constructor does not validate.

    Attributes
    ----------
    data
        Condensed connectivity, length ``n * (n - 1) / 2``.
    area
        Per-vertex area weight, length ``n``.
    mask
        ``True`` where the vertex is cortex; the medial wall is ``False``.
    metadata
        Validated :class:`~sbci.metadata.Metadata`.
    coords
        Vertex coordinates, or ``None`` if the file omitted them.
    endpoints
        :class:`sbci.smoothing.Endpoints` if the file carried them, else
        ``None``. Only a structural connectome has them, and only then can it
        be re-smoothed.
    """

    def __init__(
        self,
        data: np.ndarray,
        area: np.ndarray,
        mask: np.ndarray,
        metadata: Metadata,
        coords: np.ndarray | None = None,
        endpoints: Any = None,
    ) -> None:
        self.data = np.asarray(data, dtype=np.float32)
        self.area = np.asarray(area, dtype=np.float64)
        self.mask = np.asarray(mask, dtype=bool)
        self.metadata = metadata
        self.coords = coords
        self.endpoints = endpoints

    # --- construction ------------------------------------------------------

    @classmethod
    def load(cls, path: str | Path) -> ContinuousConnectome:
        """Read a computational ``.h5`` file and validate it.

        The loader refuses a file whose metadata is missing a required key. The
        ``.dconn.nii`` exchange file is write-only: its resampling to fsLR-32k
        is many-to-one, so it cannot be read back onto the ico4 grid.

        Examples
        --------
        >>> from sbci import ContinuousConnectome
        >>> cc = ContinuousConnectome.load("sub-100307_sc.h5")   # doctest: +SKIP
        """
        path = Path(path)
        # Any case, as the cohort loader finds them: sub-01_sc.H5 is the same file type.
        suffixes = "".join(path.suffixes).lower()
        if is_computational_name(path):
            # Checked here, after the kind of file is known, so that an
            # unrecognized name is reported as such whether or not it exists.
            if not path.exists():
                raise FileNotFoundError(f"no such file: {path}")
            parts = io.read_hdf5(path)
        elif suffixes.endswith((spec.EXCHANGE_SUFFIX, spec.EXCHANGE_SUFFIX + ".gz")):
            raise InvalidFileError(
                f"{path.name!r} is an exchange file, which this package writes but does "
                "not read: the resampling to fsLR-32k is many-to-one, so it cannot be "
                "mapped back onto the ico4 grid. Load the .h5 computational file instead."
            )
        else:
            raise InvalidFileError(
                f"unrecognized connectome file {path.name!r}; "
                "expected a .h5 computational file or a .dconn.nii exchange file"
            )

        parts["metadata"].validate()
        connectome = cls(**parts)
        connectome._check_shapes()
        return connectome

    def _check_shapes(self) -> None:
        """Confirm the arrays agree on the number of vertices."""
        if self.data.size == 0:
            raise InvalidFileError("the connectivity is empty")
        if self.data.ndim != 1:
            # sized right but not flat, every method would fail on it, or index it wrongly
            raise InvalidFileError(f"the connectivity is stored {self.data.shape}, not flat")
        try:
            n = grid.n_from_condensed(self.data.size)
        except ValueError as error:  # not the length of any grid's upper triangle
            raise InvalidFileError(f"the connectivity cannot be a connectome: {error}") from None
        if self.area.size != n or self.mask.size != n:
            raise InvalidFileError(
                f"connectivity implies {n} vertices but area has {self.area.size} "
                f"and mask has {self.mask.size}"
            )
        if self.area.shape != (n,) or self.mask.shape != (n,):
            raise InvalidFileError(
                f"area is stored {self.area.shape} and mask {self.mask.shape}, where each "
                f"is one value a vertex, ({n},)"
            )
        if self.coords is not None and np.shape(self.coords) != (n, 3):
            raise InvalidFileError(f"coordinates are {np.shape(self.coords)}, expected {(n, 3)}")

    # --- properties --------------------------------------------------------

    @property
    def n_vertices(self) -> int:
        """Vertices on the computational grid."""
        return grid.n_from_condensed(self.data.size)

    @property
    def has_endpoints(self) -> bool:
        """Whether this file carries the streamlines it was smoothed from."""
        return self.endpoints is not None

    @property
    def modality(self) -> str:
        """``'sc'`` or ``'fc'``."""
        return self.metadata.modality

    def dense(self, dtype=np.float32) -> np.ndarray:
        """Expand to a symmetric ``n x n`` matrix with a zero diagonal.

        Allocates ``n**2`` of ``dtype``: 105 MB on the ico4 grid as the stored
        float32, 210 MB as float64. Asking for float64 here costs less than
        expanding and then converting, which allocates both.
        """
        return grid.to_dense(self.data.astype(dtype, copy=False), self.n_vertices)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<ContinuousConnectome {self.modality} on {self.n_vertices} vertices>"

    # --- implemented API ---------------------------------------------------

    def to_atlas(self, atlas: Atlas | str, how: str | None = None) -> np.ndarray:
        """Aggregate to a region-by-region matrix for a bundled atlas.

        Parameters
        ----------
        atlas
            An :class:`~sbci.Atlas`, or the name of a bundled one -- anything
            :func:`sbci.load_atlas` accepts, such as ``"Schaefer200"`` or
            ``"Desikan"``.
        how
            ``"mass"`` preserves total connectivity; ``"mean"`` divides by the
            region areas to give a density. The default is ``"mass"`` for a
            structural connectome and ``"mean"`` for a functional one: FC is
            aggregated through Fisher-z, which is an average of correlations
            and has no mass -- asking for ``"mass"`` on FC is refused. Under
            ``"mean"`` a region's diagonal entry is the mean over its distinct
            vertex pairs, so a region with a single cortical vertex has none
            and reads ``NaN``; a region with no cortical vertex at this
            resolution has no pair with anyone and is ``NaN`` along its whole
            row and column (zero under ``"mass"``).

        Vertices outside the cortical mask contribute neither connectivity nor
        area, so an atlas whose regions reach into the medial wall -- the
        PALS-B12 lobes cover 89 of its 439 vertices -- is aggregated over
        cortex only.

        Examples
        --------
        >>> M = cc.to_atlas("Schaefer200")   # doctest: +SKIP
        >>> M.shape                           # doctest: +SKIP
        (200, 200)
        """
        if isinstance(atlas, str):
            atlas = load_atlas(atlas)
        functional = self.modality == "fc"
        if how is None:
            how = "mean" if functional else "mass"
        if functional and how == "mass":
            raise ValueError(
                "a functional connectome holds correlations, which have no mass; "
                "use how='mean' (the default for FC)"
            )
        return parcellation.parcellate(
            self.dense(np.float64),
            atlas,
            np.where(self.mask, self.area, 0.0),
            how=how,
            fisher_z=functional,
        )

    def seed(self, vertex: int | None = None, region: Any = None) -> np.ndarray:
        """Connectivity profile of one seed, as a map over the surface.

        Give either a ``vertex`` index, returning that vertex's density slice
        (a vertex on the medial wall, where a valid file holds no connectivity,
        gives a warning), or a ``region``, returning the area-weighted mean of
        its vertices' profiles, ``sum_i a_i D[i, :] / sum_i a_i`` over the
        region's cortical vertices ``i``. A region is a boolean mask over vertices, of shape
        ``(n_vertices,)``, or an ``(atlas, region)`` pair naming one --
        ``cc.seed(region=("Desikan", "LH_bankssts"))``. Medial-wall vertices
        in the region are left out, as :meth:`to_atlas` leaves them out: their
        rows are zero, so their area would only scale the profile down. A
        region lying entirely in the medial wall is refused.

        Examples
        --------
        >>> p = cc.seed(vertex=1234)    # doctest: +SKIP
        >>> p.shape                      # doctest: +SKIP
        (5124,)
        """
        if (vertex is None) == (region is None):
            raise ValueError("pass exactly one of vertex= or region=")

        n = self.n_vertices
        if vertex is not None:
            if isinstance(vertex, (bool, np.bool_)) or not isinstance(vertex, (int, np.integer)):
                raise TypeError(f"vertex= takes an integer index, got {vertex!r}")
            if not 0 <= vertex < n:
                raise IndexError(f"vertex {vertex} out of range for {n} vertices")
            profile = self._row(int(vertex))
            if not self.mask[vertex]:
                held = (
                    "its profile is all zeros"
                    if not profile.any()
                    else "this one holds some there, which sbci validate fails"
                )
                warnings.warn(
                    f"vertex {vertex} is on the medial wall, where a valid connectome holds "
                    "no connectivity: " + held,
                    UserWarning,
                    stacklevel=2,
                )
            return profile

        if isinstance(region, tuple) and len(region) == 2:
            atlas, which = region
            if isinstance(atlas, str):
                atlas = load_atlas(atlas)
            region = atlas.region_mask(which)

        member = np.asarray(region)
        if member.dtype != bool:
            raise TypeError(
                "region= must be a boolean mask over vertices, or an "
                '(atlas, region) pair such as ("Desikan", "LH_bankssts"); '
                f"got an array of dtype {member.dtype}"
            )
        if member.ndim != 1:
            # a column or row of n entries would broadcast against the grid's arrays
            raise ValueError(
                f"region mask has shape {member.shape}, expected ({n},): one entry per vertex"
            )
        if member.size != n:
            raise ValueError(f"region mask has {member.size} entries, expected {n}")
        if not member.any():
            raise ValueError("region mask selects no vertices")
        cortical = member & self.mask
        if not cortical.any():
            raise ValueError(
                "the region has no cortical vertices: it lies entirely in the medial wall"
            )
        weights = np.where(cortical, self.area, 0.0)
        total = weights.sum()
        if total <= 0:
            raise ValueError("the region's cortical vertices carry no area")
        # Sum the members' rows straight from the condensed vector: no n x n
        # matrix for a region of a few dozen vertices.
        profile = np.zeros(n, dtype=np.float64)
        for vertex in np.flatnonzero(cortical):
            profile += weights[vertex] * self._row(int(vertex))
        return profile / total

    def _row(self, vertex: int) -> np.ndarray:
        """One row of the dense matrix, read from the condensed vector."""
        n = self.n_vertices
        profile = np.zeros(n, dtype=np.float64)
        # Entries (i, vertex) for i < vertex, then (vertex, j) for j > vertex.
        if vertex > 0:
            rows = np.arange(vertex)
            profile[:vertex] = self.data[_condensed_index(rows, vertex, n)]
        if vertex + 1 < n:
            start = _condensed_index(vertex, vertex + 1, n)
            profile[vertex + 1 :] = self.data[start : start + (n - vertex - 1)]
        return profile

    def save(self, path: str | Path) -> Path:
        """Write the computational HDF5 file.

        The name has to end in ``.h5`` or ``.hdf5``, the names :meth:`load`
        reads, and the arrays have to agree on the grid as :meth:`load` checks
        them; anything else is refused before a byte is written, since the file
        would come back unloadable.
        """
        path = Path(path)
        if not is_computational_name(path):
            raise ValueError(
                f"{path.name!r} is not a name load() would read back; name the computational "
                f"file with one of {COMPUTATIONAL_SUFFIXES}"
            )
        self._check_shapes()
        return io.write_hdf5(
            path,
            data=self.data,
            area=self.area,
            mask=self.mask,
            metadata=self.metadata,
            coords=self.coords,
            endpoints=self.endpoints,
        )

    def to_cifti(self, path: str | Path) -> Path:
        """Write the exchange ``.dconn.nii`` on fsLR-32k."""
        return io.write_cifti(path, self)

    # --- analysis methods (each a verified port, see PORTING.md) -----------

    def coupling(self, fc: ContinuousConnectome, scope: str = "global", **kwargs) -> np.ndarray:
        """Structure-function coupling, as defined in the 2021 paper.

        Cosine similarity between the SC and FC profiles, with negative FC
        values kept. ``scope="global"`` gives one map over the surface;
        ``scope="region"`` the within-region pattern, which needs ``labels=``:
        labels per vertex, an :class:`~sbci.Atlas` or a bundled atlas's name,
        ``labels="Desikan"``. ``scope="discrete"`` is the paper's Eq. 8, the
        Pearson correlation of a region's SC and FC profiles over the other
        regions: with ``atlas=``, one value per region, from SC's mean density
        and FC's mean correlation over the regions (SC's default, its mass,
        grows with a region's size); without it, the same form on the grid's
        own matrices, one value per vertex, as the reference was run. See
        :func:`sbci.coupling.structure_function_coupling`.

        Examples
        --------
        >>> whole = sc.coupling(fc)                                       # doctest: +SKIP
        >>> inside = sc.coupling(fc, scope="region", labels="Desikan")    # doctest: +SKIP
        >>> regions = sc.coupling(fc, scope="discrete", atlas="Desikan")  # doctest: +SKIP
        """
        from .coupling import structure_function_coupling

        return structure_function_coupling(self, fc, scope=scope, **kwargs)

    def smooth(
        self,
        kernel: str = "shk",
        bandwidth: float | None = None,
        eigenpairs: Any = None,
        nu: float | None = None,
        **kwargs: Any,
    ):
        """Re-smooth a structural connectome from its stored endpoints.

        Only a structural connectome can be re-smoothed: a functional one has
        no streamlines. Extra keyword arguments -- ``mask_medial_wall``, which
        is ``True`` by default so that the result passes ``sbci validate``,
        and ``progress`` -- pass through to :func:`sbci.smoothing.smooth`.

        Returns a new :class:`ContinuousConnectome` carrying the same endpoints
        and metadata, with ``kernel`` and ``bandwidth`` (and ``nu`` for
        ``matern``) updated to what was used, and its provenance saying it was
        re-smoothed, so a re-smoothed file still says how it was made.

        Parameters
        ----------
        kernel
            One of :data:`sbci.smoothing.KERNELS`. The default, ``shk``, is the
            spherical kernel ``concon`` applies, which is what the released
            cohorts use; see SPEC_QUESTIONS.md item 10 for the decision and
            what each name means.
        bandwidth
            ``sigma`` for ``shk``, a diffusion time on the unit sphere (default
            0.005, the released cohorts' value); ``kappa`` for ``rdk`` and
            ``matern``, in mm on the white surface, by default the value at
            which each smooths at ``shk``'s default scale
            (:data:`sbci.smoothing.DEFAULT_KAPPA`).
        eigenpairs
            The Laplace-Beltrami basis ``rdk`` and ``matern`` use. Left out, the
            grid's own is built from the bundled white surface, with nothing
            to download (:func:`sbci.smoothing.laplace_beltrami_basis`). A
            directory holding the SBCI_Toolkit's ``EV_LBO_ds_ico4_L.mat`` and
            ``EV_LBO_ds_ico4_R.mat`` (``sbci basis`` fetches them), or a pair
            of ``(eigenvalues, eigenvectors)`` tuples for left and right, is
            used instead, for comparisons with the MATLAB; the toolkit's makes
            a signed kernel, and a warning says so.
        nu
            The Matern kernel's smoothness, 3 by default as in the reference
            script; only ``matern`` takes it.

        Examples
        --------
        >>> resmoothed = sc.smooth(kernel="rdk")   # doctest: +SKIP
        """
        from .smoothing import smooth as _smooth

        return _smooth(
            self, kernel=kernel, bandwidth=bandwidth, eigenpairs=eigenpairs, nu=nu, **kwargs
        )

    def reduce(self, rank: int, **kwargs):
        """Rank-``rank`` separable approximation of this one connectome.

        Returns a :class:`sbci.reduction.Reduction`. For a cohort use
        :func:`sbci.reduce`, which estimates one basis shared across subjects;
        a single connectome is the one-subject case of the same fit.

        Examples
        --------
        >>> result = cc.reduce(rank=10)             # doctest: +SKIP
        >>> result.explained[-1]                     # doctest: +SKIP
        0.87
        """
        from .reduction import reduce as _reduce

        return _reduce(self, rank=rank, **kwargs)

    def plot(self, values: np.ndarray, surface: str = "inflated", **kwargs):
        """Render a per-vertex map on a cortical surface.

        Returns the matplotlib figure. Needs the plotting extra; without it the
        ImportError gives the command that installs it.

        Parameters
        ----------
        values
            One number per vertex, such as the output of :meth:`seed` or
            :meth:`coupling`.
        surface
            Which bundled geometry to draw on: ``"inflated"``, ``"white"``,
            ``"pial"`` or ``"sphere"`` (turned into anatomical orientation for
            display; see :func:`sbci.plotting.plot_surface`).
        **kwargs
            Passed to :func:`sbci.plotting.plot_surface`, which describes them
            all, with this connectome as its ``connectome=``, so that its
            medial wall is left uncoloured. Among them: ``title=`` (none by
            default); ``cmap=`` (``"coolwarm"``); ``vmin=`` and ``vmax=``
            (the map's own range by default; on a symmetric scale one given
            alone is mirrored about zero); ``threshold=``, which leaves values
            smaller in magnitude to the shading; ``shading=`` (``True``:
            sulcal depth under the map, the medial wall flat); ``mesh=``,
            ``"ico4"`` (the default, the grid itself), ``"fsaverage5"`` or
            ``"fsaverage"``; and ``engine=``, ``"matplotlib"`` (the default)
            or ``"pyvista"``. ``views=``, ``symmetric=`` and ``bg_map=`` are
            taken too. Any other keyword goes on to nilearn's ``plot_surf``
            under the matplotlib engine; the pyvista engine refuses it.

        Examples
        --------
        >>> figure = sc.plot(sc.seed(vertex=1234), mesh="fsaverage5",
        ...                  title="vertex 1234", threshold=1e-10)   # doctest: +SKIP
        """
        from .plotting import plot_surface

        return plot_surface(values, surface=surface, connectome=self, **kwargs)


def _condensed_index(i, j, n: int):
    """Index into the strict upper triangle for ``i < j``; ``i`` may be an array.

    Examples
    --------
    >>> _condensed_index(0, 1, 3), _condensed_index(0, 2, 3), _condensed_index(1, 2, 3)
    (0, 1, 2)
    """
    return n * i - i * (i + 1) // 2 + j - i - 1

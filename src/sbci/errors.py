"""Exceptions this package raises.

The package's own error classes derive from :class:`SbciError`: those about what a
connectome file holds -- its structure (:class:`FormatError`), its kind and arrays
(:class:`InvalidFileError`), the data it lacks for what was asked
(:class:`MissingDataError`), its metadata (:class:`sbci.metadata.MetadataError`) -- an
unknown atlas or region name, a refused cohort, and pipeline output or a command line that
``sbci convert`` or ``sbci qc`` cannot use. So a caller can wrap a pipeline in one
``except`` and still tell a bad input from a bug in their own script. Not every error the
package raises on purpose is one: a mistake in the arguments passed to a function raises a
plain :class:`ValueError` or :class:`TypeError`, a file that does not exist or cannot be
read an :class:`OSError` (:class:`FileNotFoundError`, :class:`PermissionError`), a failed
download an :class:`OSError`, and terms not yet accepted
:class:`sbci.download.TermsNotAccepted`, a :class:`RuntimeError`::

    try:
        cc = sbci.load(path)
    except sbci.SbciError as exc:
        print(f"{path} is not usable: {exc}")
    except OSError as exc:
        print(f"{path} cannot be read: {exc}")

Each also derives from the built-in exception a reader would reach for first --
:class:`FormatError` is a :class:`KeyError`, :class:`InvalidFileError` and
:class:`MetadataError` are :class:`ValueError` -- so code written against the
built-ins keeps working.
The built-ins are the compatibility promise; :class:`SbciError` is the one to
catch in new code.
"""

from __future__ import annotations


class SbciError(Exception):
    """Base class of the package's own errors, not of every error it raises on purpose.

    Its own: about what a connectome file holds, an atlas or region name, a cohort, and
    what ``sbci convert`` and ``sbci qc`` were given. Not its own: wrong arguments raise
    :class:`ValueError` or :class:`TypeError`, a file missing or unreadable and a failed
    download :class:`OSError`, and terms not yet accepted
    :class:`sbci.download.TermsNotAccepted`, a :class:`RuntimeError`.
    """


class FormatError(SbciError, KeyError):
    """A file does not have the structure the spec requires.

    Derives from :class:`KeyError` because the usual cause is a missing
    dataset, but prints its message plainly rather than with the repr quotes
    :class:`KeyError` would add.

    Examples
    --------
    >>> raise FormatError("sub-01.h5: no /connectivity")  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    sbci.errors.FormatError: sub-01.h5: no /connectivity
    """

    def __str__(self) -> str:
        return " ".join(str(arg) for arg in self.args)


class InvalidFileError(SbciError, ValueError):
    """A file is not a connectome this package can read.

    The wrong kind of file, or one whose arrays disagree with each other.
    Distinct from :class:`FormatError`, which means a file of the right kind
    is missing a piece; this one means the file is not of the right kind at
    all. Derives from :class:`ValueError`, which is what these sites raised
    before the hierarchy existed.
    """


class MissingDataError(SbciError, ValueError):
    """An operation needs data this connectome does not carry.

    Raised where the file is valid but incomplete for what was asked -- for
    instance re-smoothing a connectome saved without its streamline endpoints.
    """

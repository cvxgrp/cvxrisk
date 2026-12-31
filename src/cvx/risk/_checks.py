#    Copyright (c) 2025 Jebel Quant Research
#
#    Licensed under the MIT License. See the LICENSE file in the project root
#    for the full license text.
"""Input checks shared by the risk models."""

from __future__ import annotations

import numpy as np

# Largest accepted |cov - cov.T|, relative to the largest entry of cov.
_SYMMETRY_TOLERANCE = 1e-6


def require_symmetric(cov: np.ndarray) -> None:
    """Reject a covariance matrix that is not symmetric up to rounding.

    The Cholesky factorization reads only one triangle of the matrix, so it
    would accept such a matrix and the model would report a wrong risk.

    Args:
        cov: A square covariance matrix.

    Raises:
        ValueError: If ``cov`` is not symmetric.

    Example:
        >>> import numpy as np
        >>> from cvx.risk._checks import require_symmetric
        >>> require_symmetric(np.array([[1.0, 0.9], [0.0, 4.0]]))
        Traceback (most recent call last):
        ...
        ValueError: cov must be symmetric

    """
    if np.any(np.abs(cov - cov.T) > _SYMMETRY_TOLERANCE * np.abs(cov).max(initial=0.0)):
        msg = "cov must be symmetric"
        raise ValueError(msg)


def require_finite(**arrays: np.ndarray) -> None:
    """Reject risk data or weights containing NaN or infinite entries.

    The norm used to estimate risk counts such entries as zero, so the model
    would report too little risk.

    Args:
        **arrays: The arrays to check, by the name to report.

    Raises:
        ValueError: If an array contains an entry that is not finite.

    Example:
        >>> import numpy as np
        >>> from cvx.risk._checks import require_finite
        >>> require_finite(returns=np.array([[0.1, np.nan]]))
        Traceback (most recent call last):
        ...
        ValueError: returns must not contain NaN or infinite entries

    """
    for name, values in arrays.items():
        if not np.all(np.isfinite(values)):
            msg = f"{name} must not contain NaN or infinite entries"
            raise ValueError(msg)

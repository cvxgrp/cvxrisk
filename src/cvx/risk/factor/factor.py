#    Copyright (c) 2025 Jebel Quant Research
#
#    Licensed under the MIT License. See the LICENSE file in the project root
#    for the full license text.
"""Factor risk model.

This module provides the FactorModel class, which implements a factor-based
risk model for portfolio optimization. Factor models decompose portfolio risk
into systematic (factor) risk and idiosyncratic (residual) risk.

Example:
    Create a factor model and estimate portfolio risk:

    >>> import numpy as np
    >>> from cvx.risk.factor import FactorModel
    >>> # Create factor model with 10 assets and 3 factors
    >>> model = FactorModel(assets=10, k=3)
    >>> # Set up factor exposure and covariance
    >>> np.random.seed(42)
    >>> exposure = np.random.randn(3, 10)  # 3 factors x 10 assets
    >>> factor_cov = np.eye(3)  # Factor covariance matrix
    >>> idio_risk = np.abs(np.random.randn(10))  # Idiosyncratic risk
    >>> model.update(
    ...     exposure=exposure,
    ...     cov=factor_cov,
    ...     idiosyncratic_risk=idio_risk,
    ...     lower_assets=np.zeros(10),
    ...     upper_assets=np.ones(10),
    ...     lower_factors=-0.1 * np.ones(3),
    ...     upper_factors=0.1 * np.ones(3)
    ... )
    >>> # Model is ready for optimization
    >>> w = np.zeros(10)
    >>> w[:5] = 0.2
    >>> risk = model.estimate(w)
    >>> isinstance(risk, float)
    True

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
from cvx.linalg import cholesky, norm
from scipy import sparse

from cvx.core import Bounds, ConeProgramBuilder, Model, Parameter, Variable
from cvx.risk._checks import require_finite, require_symmetric


@dataclass
class FactorModel(Model):
    """Factor risk model for portfolio optimization.

    Factor models decompose portfolio risk into systematic risk (from factor
    exposures) and idiosyncratic risk (residual risk). The total portfolio
    variance is:

        Var(w) = w' @ exposure' @ cov @ exposure @ w + sum((idio_risk * w)^2)

    This implementation uses the Cholesky decomposition of the factor covariance
    matrix for efficient risk computation.

    Attributes:
        assets: Maximum number of assets in the portfolio.
        k: Maximum number of factors in the model.

    Example:
        Create and use a factor model:

        >>> import numpy as np
        >>> from cvx.risk.factor import FactorModel
        >>> # Create model
        >>> model = FactorModel(assets=5, k=2)
        >>> # Factor exposure: 2 factors x 5 assets
        >>> exposure = np.array([[1.0, 0.8, 0.6, 0.4, 0.2],
        ...                      [0.2, 0.4, 0.6, 0.8, 1.0]])
        >>> # Factor covariance
        >>> factor_cov = np.array([[1.0, 0.3], [0.3, 1.0]])
        >>> # Idiosyncratic risk per asset
        >>> idio_risk = np.array([0.1, 0.1, 0.1, 0.1, 0.1])
        >>> model.update(
        ...     exposure=exposure,
        ...     cov=factor_cov,
        ...     idiosyncratic_risk=idio_risk,
        ...     lower_assets=np.zeros(5),
        ...     upper_assets=np.ones(5),
        ...     lower_factors=-0.5 * np.ones(2),
        ...     upper_factors=0.5 * np.ones(2)
        ... )
        >>> w = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
        >>> risk = model.estimate(w)
        >>> isinstance(risk, float)
        True

        Mathematical verification of risk decomposition:

        >>> model = FactorModel(assets=3, k=2)
        >>> # Factor exposure: how much each asset is exposed to each factor
        >>> exposure = np.array([[1.0, 0.5, 0.0],   # Market factor
        ...                      [0.0, 0.5, 1.0]])  # Sector factor
        >>> # Factor covariance (diagonal = uncorrelated factors)
        >>> factor_cov = np.array([[0.04, 0.0],     # Market vol = 20%
        ...                        [0.0, 0.0225]])  # Sector vol = 15%
        >>> # Idiosyncratic risk per asset
        >>> idio = np.array([0.10, 0.12, 0.08])
        >>> model.update(
        ...     exposure=exposure,
        ...     cov=factor_cov,
        ...     idiosyncratic_risk=idio,
        ...     lower_assets=np.zeros(3),
        ...     upper_assets=np.ones(3),
        ...     lower_factors=-np.ones(2),
        ...     upper_factors=np.ones(2)
        ... )
        >>> # Equal weight portfolio
        >>> w = np.array([1/3, 1/3, 1/3])
        >>> model_risk = model.estimate(w)
        >>> # Manual: total_var = y^T @ cov @ y + sum((idio * w)^2)
        >>> y = exposure @ w  # Factor exposures
        >>> systematic_var = y @ factor_cov @ y
        >>> idio_var = np.sum((idio * w)**2)
        >>> manual_risk = np.sqrt(systematic_var + idio_var)
        >>> bool(np.isclose(model_risk, manual_risk, rtol=1e-5))
        True

        Error handling for dimension violations:

        >>> model = FactorModel(assets=3, k=2)
        >>> try:
        ...     model.update(
        ...         exposure=np.random.randn(5, 3),  # 5 factors > k=2
        ...         cov=np.eye(5),
        ...         idiosyncratic_risk=np.ones(3),
        ...         lower_assets=np.zeros(3),
        ...         upper_assets=np.ones(3),
        ...         lower_factors=-np.ones(5),
        ...         upper_factors=np.ones(5)
        ...     )
        ... except ValueError as e:
        ...     print("Caught:", str(e))
        Caught: Too many factors

    """

    supports_factor_exposure: ClassVar[bool] = True
    """The model reports its factor exposures through ``y``."""

    assets: int = 0
    """Maximum number of assets in the portfolio."""

    k: int = 0
    """Maximum number of factors in the model."""

    def __post_init__(self) -> None:
        """Initialize the parameters after the class is instantiated.

        Creates parameters for factor exposure, idiosyncratic risk, and the Cholesky
        decomposition of the factor covariance matrix. Also initializes bounds for
        both assets and factors.

        Example:
            >>> from cvx.risk.factor import FactorModel
            >>> model = FactorModel(assets=10, k=3)
            >>> # Parameters are automatically created
            >>> model.parameter["exposure"].shape
            (3, 10)
            >>> model.parameter["idiosyncratic_risk"].shape
            10
            >>> model.parameter["chol"].shape
            (3, 3)

        """
        self.parameter["exposure"] = Parameter(
            shape=(self.k, self.assets),
            name="exposure",
        )

        self.parameter["idiosyncratic_risk"] = Parameter(shape=self.assets, name="idiosyncratic risk")

        self.parameter["chol"] = Parameter(
            shape=(self.k, self.k),
            name="cholesky of covariance",
        )

        self.bounds_assets = Bounds(m=self.assets, name="assets")
        self.bounds_factors = Bounds(m=self.k, name="factors")

    def estimate(self, weights: np.ndarray, **kwargs: Any) -> float:
        """Compute the total portfolio risk using the factor model.

        Combines systematic risk (from factor exposures) and idiosyncratic risk
        to calculate the total portfolio risk. The formula is:

            risk = sqrt(||chol @ y||^2 + ||idio_risk * w||^2)

        where y = exposure @ weights (factor exposures).

        Args:
            weights: Numpy array representing portfolio weights.
            **kwargs: Additional keyword arguments, may include:
                - y: Factor exposures as a numpy array. If not provided, calculated
                  as exposure @ weights.

        Returns:
            Float representing the total portfolio risk.

        Raises:
            ValueError: If the weights or ``y`` contain NaN or infinite entries.

        Example:
            >>> import numpy as np
            >>> from cvx.risk.factor import FactorModel
            >>> model = FactorModel(assets=3, k=2)
            >>> model.update(
            ...     exposure=np.array([[1.0, 0.5, 0.0], [0.0, 0.5, 1.0]]),
            ...     cov=np.eye(2),
            ...     idiosyncratic_risk=np.array([0.1, 0.1, 0.1]),
            ...     lower_assets=np.zeros(3),
            ...     upper_assets=np.ones(3),
            ...     lower_factors=-np.ones(2),
            ...     upper_factors=np.ones(2)
            ... )
            >>> w = np.array([0.4, 0.3, 0.3])
            >>> risk = model.estimate(w)
            >>> isinstance(risk, float)
            True

        """
        w = np.asarray(weights)
        require_finite(weights=w)
        y = np.asarray(kwargs.get("y", self.parameter["exposure"].value @ w))
        require_finite(y=y)

        var_systematic = norm(self.parameter["chol"].value @ y)
        var_residual = norm(self.parameter["idiosyncratic_risk"].value * w)

        return float(np.sqrt(var_systematic**2 + var_residual**2))

    @staticmethod
    def _require_inputs(kwargs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the ``exposure``, ``cov`` and ``idiosyncratic_risk`` arrays from ``kwargs``.

        Raises:
            ValueError: If any of the three required arguments is missing.

        """
        missing = [key for key in ("exposure", "cov", "idiosyncratic_risk") if key not in kwargs]
        if missing:
            msg = f"update() missing required arguments: {', '.join(missing)}"
            raise ValueError(msg)
        return (
            np.asarray(kwargs["exposure"]),
            np.asarray(kwargs["cov"]),
            np.asarray(kwargs["idiosyncratic_risk"]),
        )

    def _validate_shapes(
        self,
        exposure: np.ndarray,
        cov: np.ndarray,
        idiosyncratic_risk: np.ndarray,
    ) -> tuple[int, int]:
        """Check the input shapes against the model capacity and each other.

        Returns:
            The active ``(num_factors, num_assets)`` read from ``exposure``.

        Raises:
            ValueError: If the number of factors or assets exceeds the model
                capacity, or ``cov``/``idiosyncratic_risk`` are inconsistent
                with ``exposure``.

        """
        num_factors, num_assets = exposure.shape
        if num_factors > self.k:
            msg = "Too many factors"
            raise ValueError(msg)
        if num_assets > self.assets:
            msg = "Too many assets"
            raise ValueError(msg)
        if cov.shape != (num_factors, num_factors):
            msg = f"cov must have shape ({num_factors}, {num_factors}) to match exposure, got {cov.shape}"
            raise ValueError(msg)
        if idiosyncratic_risk.shape != (num_assets,):
            msg = (
                f"idiosyncratic_risk must have shape ({num_assets},) to match exposure, got {idiosyncratic_risk.shape}"
            )
            raise ValueError(msg)
        return num_factors, num_assets

    def update(self, **kwargs: Any) -> None:
        """Update the factor model parameters.

        Updates the factor exposure matrix, idiosyncratic risk vector, and
        factor covariance Cholesky decomposition. The input dimensions can
        be smaller than the maximum dimensions.

        Args:
            **kwargs: Keyword arguments containing:
                - exposure: Factor exposure matrix (k x assets).
                - idiosyncratic_risk: Vector of idiosyncratic risks.
                - cov: Factor covariance matrix. Must be symmetric and
                  positive definite.
                - lower_assets: Array of lower bounds for asset weights.
                - upper_assets: Array of upper bounds for asset weights.
                - lower_factors: Array of lower bounds for factor exposures.
                - upper_factors: Array of upper bounds for factor exposures.

        Raises:
            ValueError: If a required argument is missing, the number of
                factors or assets exceeds the maximum, ``cov`` is not
                symmetric, ``exposure`` or ``idiosyncratic_risk`` contains NaN
                or infinite entries, or the shapes of
                ``cov``, ``idiosyncratic_risk`` and the bounds are inconsistent
                with ``exposure``. The model is left unchanged.

        Example:
            >>> import numpy as np
            >>> from cvx.risk.factor import FactorModel
            >>> model = FactorModel(assets=5, k=3)
            >>> # Update with 2 factors and 4 assets
            >>> model.update(
            ...     exposure=np.random.randn(2, 4),
            ...     cov=np.eye(2),
            ...     idiosyncratic_risk=np.abs(np.random.randn(4)),
            ...     lower_assets=np.zeros(4),
            ...     upper_assets=np.ones(4),
            ...     lower_factors=-np.ones(2),
            ...     upper_factors=np.ones(2)
            ... )

        """
        exposure, cov, idiosyncratic_risk = self._require_inputs(kwargs)
        num_factors, num_assets = self._validate_shapes(exposure, cov, idiosyncratic_risk)
        require_symmetric(cov)
        require_finite(exposure=exposure, idiosyncratic_risk=idiosyncratic_risk)

        self.bounds_assets.check(num_assets, **kwargs)
        self.bounds_factors.check(num_factors, **kwargs)

        # Compute everything before the first write, so a rejected update
        # (e.g. a singular cov) leaves the model unchanged.
        padded_exposure = np.zeros((self.k, self.assets))
        padded_exposure[:num_factors, :num_assets] = exposure
        padded_idiosyncratic_risk = np.zeros(self.assets)
        padded_idiosyncratic_risk[:num_assets] = idiosyncratic_risk
        padded_chol = np.zeros((self.k, self.k))
        padded_chol[:num_factors, :num_factors] = cholesky(cov)

        self.parameter["exposure"].value = padded_exposure
        self.parameter["idiosyncratic_risk"].value = padded_idiosyncratic_risk
        self.parameter["chol"].value = padded_chol
        self.bounds_assets.update(**kwargs)
        self.bounds_factors.update(**kwargs)

    def solve_minrisk(
        self,
        weights: Variable,
        base: np.ndarray,
        extra_constraints: list[tuple[np.ndarray, float | None, float | None]],
        y_var: Variable | None = None,
    ) -> tuple[float | None, float | None, str]:
        """Build and solve the Clarabel SOC problem for this model.

        Raises:
            ValueError: If the weights dimension does not match the model
                capacity ``assets``, or the dimension of ``y_var`` does not
                match ``k``.

        """
        n = weights.n
        if n != self.assets:
            msg = f"weights has dimension {n} but the model capacity is assets={self.assets}"
            raise ValueError(msg)
        k = self.k
        if y_var is not None and y_var.n != k:
            msg = f"y has dimension {y_var.n} but the model capacity is k={k}"
            raise ValueError(msg)

        chol = self.parameter["chol"].value
        exposure = self.parameter["exposure"].value
        idio = self.parameter["idiosyncratic_risk"].value

        lb_w, ub_w = self.bounds_assets.get_bounds()
        lb_y, ub_y = self.bounds_factors.get_bounds()

        # Variables: x = [t, w, y] with t bounding the total volatility
        # and y the factor exposures.
        w_cols = slice(1, 1 + n)
        y_cols = slice(1 + n, 1 + n + k)
        builder = ConeProgramBuilder(n_vars=1 + n + k)

        # SOC: || [chol @ exposure @ (w - base); idio * (w - base)] ||_2 <= t
        # encoded via y = exposure @ w, so the systematic term is chol @ (y - exposure @ base).
        # Built directly in sparse form: the block has only O(n + k^2) nonzeros.
        soc_size = 1 + k + n
        a_soc = sparse.bmat(
            [
                [sparse.csr_matrix(np.array([[-1.0]])), None, None],
                [None, None, sparse.csr_matrix(-chol)],
                [None, sparse.diags(-idio), None],
            ],
            format="csr",
        )
        b_soc = np.zeros(soc_size)
        b_soc[1 : 1 + k] = -chol @ (exposure @ base)
        b_soc[1 + k :] = -idio * base
        builder.add_soc(a_soc, b_soc)

        builder.add_sum_constraint(w_cols)

        # Equality: y = exposure @ w
        a_exp = builder.block(k)
        a_exp[:, w_cols] = -exposure
        a_exp[:, y_cols] = np.eye(k)
        builder.add_zero(a_exp, np.zeros(k))

        builder.add_variable_bounds(w_cols, lb_w, ub_w)
        builder.add_variable_bounds(y_cols, lb_y, ub_y)
        builder.add_linear_constraints(extra_constraints, w_cols)

        q = np.zeros(builder.n_vars)
        q[0] = 1.0
        return self._solve_and_unpack(
            builder,
            q,
            weights,
            w_cols,
            lambda sol: (float(sol.obj_val), float(sol.x[0])),
            y_var=y_var,
            y_cols=y_cols,
        )

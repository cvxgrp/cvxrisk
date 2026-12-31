"""Tests pinning down the behavior of infeasible problems and invalid inputs.

The documented contract on failure is: ``problem.status`` reports the solver
status, ``problem.value`` stays ``None``, and ``weights.value`` is not
populated. These tests make that contract explicit for each model, and pin
the current behavior for degenerate covariance input.
"""

from __future__ import annotations

import numpy as np
import pytest

from cvx.core import Variable
from cvx.risk.cvar import CVar
from cvx.risk.factor import FactorModel
from cvx.risk.portfolio import minrisk_problem
from cvx.risk.sample import SampleCovariance


def assert_solve_failed(problem, weights):
    """Assert the documented failure contract: no value, no weights, informative status."""
    assert problem.status is not None
    assert "Solved" not in problem.status
    assert problem.value is None
    assert weights.value is None


def test_sample_infeasible_bounds():
    """Bounds that cannot sum to one must yield an infeasible status, not garbage weights."""
    n = 3
    model = SampleCovariance(num=n)
    model.update(
        cov=np.eye(n),
        lower_assets=np.zeros(n),
        upper_assets=np.full(n, 0.2),  # sum of upper bounds < 1
    )
    weights = Variable(n)
    problem = minrisk_problem(model, weights)
    problem.solve()
    assert_solve_failed(problem, weights)


def test_sample_contradictory_extra_constraint():
    """An extra constraint contradicting sum(w) == 1 must be reported as infeasible."""
    n = 3
    model = SampleCovariance(num=n)
    model.update(cov=np.eye(n), lower_assets=np.zeros(n), upper_assets=np.ones(n))
    weights = Variable(n)
    # sum(w) == 2 contradicts the built-in budget constraint sum(w) == 1.
    problem = minrisk_problem(model, weights, constraints=[(np.ones(n), 2.0, 2.0)])
    problem.solve()
    assert_solve_failed(problem, weights)


def test_cvar_infeasible_bounds():
    """The CVaR LP must report infeasibility for contradictory weight bounds."""
    n_scenarios, m = 30, 3
    model = CVar(alpha=0.9, n=n_scenarios, m=m)
    model.update(
        returns=np.random.default_rng(0).standard_normal((n_scenarios, m)),
        lower_assets=np.full(m, 0.6),  # sum of lower bounds > 1
        upper_assets=np.ones(m),
    )
    weights = Variable(m)
    problem = minrisk_problem(model, weights)
    problem.solve()
    assert_solve_failed(problem, weights)


def test_factor_infeasible_factor_bounds():
    """Factor exposure bounds that exclude all simplex portfolios must be infeasible."""
    n, k = 3, 2
    model = FactorModel(assets=n, k=k)
    model.update(
        exposure=np.ones((k, n)),
        cov=np.eye(k),
        idiosyncratic_risk=0.1 * np.ones(n),
        lower_assets=np.zeros(n),
        upper_assets=np.ones(n),
        # Any w on the simplex has exposure y = 1 per factor; force y <= 0.5.
        lower_factors=-np.ones(k),
        upper_factors=0.5 * np.ones(k),
    )
    weights = Variable(n)
    problem = minrisk_problem(model, weights)
    problem.solve()
    assert_solve_failed(problem, weights)


def test_singular_covariance_raises():
    """A rank-deficient covariance matrix raises LinAlgError from the Cholesky factorization.

    This pins the current behavior so any future change (e.g. a regularized
    fallback) is a conscious decision.
    """
    n = 2
    model = SampleCovariance(num=n)
    with pytest.raises(np.linalg.LinAlgError):
        model.update(
            cov=np.ones((n, n)),  # rank 1
            lower_assets=np.zeros(n),
            upper_assets=np.ones(n),
        )


def test_update_validation_messages():
    """Invalid update() inputs must raise ValueError with actionable messages."""
    sample = SampleCovariance(num=3)
    with pytest.raises(ValueError, match="requires a 'cov'"):
        sample.update(lower_assets=np.zeros(3), upper_assets=np.ones(3))
    with pytest.raises(ValueError, match="square"):
        sample.update(cov=np.ones((2, 3)), lower_assets=np.zeros(3), upper_assets=np.ones(3))
    with pytest.raises(ValueError, match="Too many assets"):
        sample.update(cov=np.eye(4), lower_assets=np.zeros(4), upper_assets=np.ones(4))
    with pytest.raises(
        ValueError,
        match=r"'lower_assets' has length 4 but the maximum is 3",
    ):
        sample.update(cov=np.eye(3), lower_assets=np.zeros(4), upper_assets=np.ones(4))
    with pytest.raises(ValueError, match="requires a 'lower_assets'"):
        sample.update(cov=np.eye(3), lower_asset=np.zeros(3), upper_assets=np.ones(3))  # typo

    factor = FactorModel(assets=3, k=2)
    with pytest.raises(ValueError, match="missing required arguments: cov"):
        factor.update(
            exposure=np.ones((2, 3)),
            idiosyncratic_risk=np.ones(3),
            lower_assets=np.zeros(3),
            upper_assets=np.ones(3),
            lower_factors=-np.ones(2),
            upper_factors=np.ones(2),
        )
    with pytest.raises(ValueError, match="cov must have shape"):
        factor.update(
            exposure=np.ones((2, 3)),
            cov=np.eye(3),  # should be 2x2
            idiosyncratic_risk=np.ones(3),
            lower_assets=np.zeros(3),
            upper_assets=np.ones(3),
            lower_factors=-np.ones(2),
            upper_factors=np.ones(2),
        )
    with pytest.raises(ValueError, match="idiosyncratic_risk must have shape"):
        factor.update(
            exposure=np.ones((2, 3)),
            cov=np.eye(2),
            idiosyncratic_risk=np.ones(2),  # should have length 3
            lower_assets=np.zeros(3),
            upper_assets=np.ones(3),
            lower_factors=-np.ones(2),
            upper_factors=np.ones(2),
        )

    cvar = CVar(alpha=0.9, n=10, m=3)
    with pytest.raises(ValueError, match="requires a 'returns'"):
        cvar.update(lower_assets=np.zeros(3), upper_assets=np.ones(3))
    with pytest.raises(ValueError, match="2d matrix"):
        cvar.update(returns=np.zeros((10,)), lower_assets=np.zeros(3), upper_assets=np.ones(3))
    with pytest.raises(ValueError, match=r"expects n=10"):
        cvar.update(returns=np.zeros((5, 3)), lower_assets=np.zeros(3), upper_assets=np.ones(3))
    with pytest.raises(
        ValueError,
        match=r"returns must be a 2d matrix of shape \(n, num_assets\), got shape \(10,\)",
    ):
        cvar.update(returns=np.zeros((10,)), lower_assets=np.zeros(3), upper_assets=np.ones(3))
    with pytest.raises(ValueError, match="Too many assets"):
        cvar.update(returns=np.zeros((10, 4)), lower_assets=np.zeros(4), upper_assets=np.ones(4))

    # Bounds.update() length guard: an over-length bound array (length 4 > m=3)
    # reaches Bounds.update() via CVar.update() and must be rejected.
    with pytest.raises(ValueError, match="maximum is"):
        cvar.update(returns=np.zeros((10, 3)), lower_assets=np.zeros(4), upper_assets=np.ones(3))


def test_solve_minrisk_dimension_mismatch():
    """A weights variable that does not fit the model must raise a clear error."""
    sample = SampleCovariance(num=3)
    sample.update(cov=np.eye(3), lower_assets=np.zeros(3), upper_assets=np.ones(3))
    problem = minrisk_problem(sample, Variable(2))
    with pytest.raises(ValueError, match="capacity is num=3"):
        problem.solve()

    factor = FactorModel(assets=3, k=2)
    factor.update(
        exposure=np.ones((2, 3)),
        cov=np.eye(2),
        idiosyncratic_risk=np.ones(3),
        lower_assets=np.zeros(3),
        upper_assets=np.ones(3),
        lower_factors=-np.ones(2),
        upper_factors=np.ones(2),
    )
    problem = minrisk_problem(factor, Variable(4))
    with pytest.raises(ValueError, match="capacity is assets=3"):
        problem.solve()

    for k in (1, 3):
        problem = minrisk_problem(factor, Variable(3), y=Variable(k))
        with pytest.raises(ValueError, match="capacity is k=2"):
            problem.solve()

    cvar = CVar(alpha=0.9, n=10, m=3)
    cvar.update(returns=np.zeros((10, 3)), lower_assets=np.zeros(3), upper_assets=np.ones(3))
    for n in (2, 4):
        problem = minrisk_problem(cvar, Variable(n))
        with pytest.raises(ValueError, match="capacity is m=3"):
            problem.solve()


def test_cvar_empty_tail_rejected():
    """An alpha/n combination with an empty tail (k == 0) must be rejected at construction.

    With ``k = int(n * (1 - alpha)) == 0`` the tail average is undefined:
    ``estimate`` would return ``nan`` and ``solve_minrisk`` would divide by zero.
    Rejecting it up front turns a cryptic downstream failure into a clear error.
    """
    with pytest.raises(ValueError, match=r"alpha=0.99 with n=50 yields an empty CVaR tail \(k=0\)"):
        CVar(alpha=0.99, n=50, m=3)


@pytest.mark.parametrize("alpha", [-1.0, 1.0, 1.5, np.nan])
def test_cvar_alpha_out_of_range_rejected(alpha):
    """An alpha outside [0, 1) has no tail, or one larger than the data."""
    with pytest.raises(ValueError, match="alpha must be at least 0 and less than 1"):
        CVar(alpha=alpha, n=10, m=2)


def test_cvar_zero_alpha_uses_every_scenario():
    """The lower end of the range is valid: the risk is the mean loss."""
    assert CVar(alpha=0.0, n=10, m=2).k == 10


def test_resolve_after_infeasible_recovers():
    """After an infeasible solve, fixing the bounds and re-solving must succeed."""
    n = 3
    model = SampleCovariance(num=n)
    model.update(cov=np.eye(n), lower_assets=np.zeros(n), upper_assets=np.full(n, 0.2))
    weights = Variable(n)
    problem = minrisk_problem(model, weights)
    problem.solve()
    assert "Solved" not in problem.status

    model.update(cov=np.eye(n), lower_assets=np.zeros(n), upper_assets=np.ones(n))
    problem.solve()
    assert "Solved" in problem.status
    assert np.isclose(np.sum(np.array(weights.value)), 1.0, atol=1e-6)


def test_scalar_base_is_broadcast():
    """A non-zero scalar base is broadcast to every asset and solves."""
    n = 3
    model = SampleCovariance(num=n)
    model.update(cov=np.eye(n), lower_assets=np.zeros(n), upper_assets=np.ones(n))
    weights = Variable(n)
    problem = minrisk_problem(model, weights, base=0.1)
    problem.solve()
    assert "Solved" in problem.status
    assert np.isclose(np.sum(np.array(weights.value)), 1.0, atol=1e-6)


def test_overlength_base_rejected():
    """A base longer than the weights must raise rather than be silently truncated."""
    n = 3
    model = SampleCovariance(num=n)
    model.update(cov=np.eye(n), lower_assets=np.zeros(n), upper_assets=np.ones(n))
    weights = Variable(n)
    problem = minrisk_problem(model, weights, base=np.full(5, 0.2))
    with pytest.raises(ValueError, match="base has length 5 but weights has dimension 3"):
        problem.solve()
    assert weights.value is None


def test_wrong_length_constraint_rejected():
    """A constraint whose coefficients do not match the weights must name itself."""
    n = 3
    model = SampleCovariance(num=n)
    constraints = [(np.ones(n), 0.0, 1.0), (np.array([1.0, 0.0]), 0.3, None)]
    with pytest.raises(ValueError, match="constraint 1 has 2 coefficients but weights has dimension 3"):
        minrisk_problem(model, Variable(n), constraints=constraints)


def test_unexpected_kwargs_rejected():
    """Unknown kwargs and a non-Variable ``y`` must raise instead of being ignored."""
    model = SampleCovariance(num=3)
    with pytest.raises(TypeError, match="unexpected keyword argument\\(s\\): 'Y'"):
        minrisk_problem(model, Variable(3), Y=Variable(2))
    with pytest.raises(TypeError, match="y must be a Variable, got ndarray"):
        minrisk_problem(model, Variable(3), y=np.zeros(2))


@pytest.mark.parametrize("model", [SampleCovariance(num=3), CVar(alpha=0.5, n=10, m=3)], ids=["sample", "cvar"])
def test_factor_exposure_rejected_without_factors(model):
    """``y`` must raise for a model that would leave it empty."""
    with pytest.raises(TypeError, match=f"y requires a risk model with factor exposures.*got {type(model).__name__}"):
        minrisk_problem(model, Variable(3), y=Variable(2))


def _sample_case():
    """Return a SampleCovariance for 4 assets and valid data for 2 of them."""
    return SampleCovariance(num=4), {
        "cov": np.eye(2),
        "lower_assets": np.zeros(2),
        "upper_assets": np.ones(2),
    }


def _cvar_case():
    """Return a CVar model for 4 assets and valid data for 2 of them."""
    return CVar(alpha=0.9, n=50, m=4), {
        "returns": np.random.default_rng(0).standard_normal((50, 2)),
        "lower_assets": np.zeros(2),
        "upper_assets": np.ones(2),
    }


def _factor_case():
    """Return a FactorModel for 4 assets and 2 factors, and valid data for 2 assets and 1 factor."""
    return FactorModel(assets=4, k=2), {
        "exposure": np.ones((1, 2)),
        "cov": np.eye(1),
        "idiosyncratic_risk": np.ones(2),
        "lower_assets": np.zeros(2),
        "upper_assets": np.ones(2),
        "lower_factors": -np.ones(1),
        "upper_factors": np.ones(1),
    }


def _state(model):
    """Return a copy of every parameter value the model and its bounds hold."""
    bounds = [getattr(model, name) for name in ("bounds", "bounds_assets", "bounds_factors") if hasattr(model, name)]
    return [parameter.value.copy() for holder in (model, *bounds) for parameter in holder.parameter.values()]


@pytest.mark.parametrize(
    ("case", "change", "error"),
    [
        (
            _sample_case,
            {"lower_assets": np.zeros(4), "upper_assets": np.ones(4)},
            "has length 4 but the risk data has 2",
        ),
        (_sample_case, {"upper_assets": np.ones(1)}, "has length 1 but the risk data has 2"),
        (_sample_case, {"cov": 9 * np.eye(2), "upper_assets": np.ones(5)}, "maximum is 4"),
        (_cvar_case, {"lower_assets": np.zeros(4), "upper_assets": np.ones(4)}, "has length 4 but the risk data has 2"),
        (_cvar_case, {"returns": np.ones((50, 2)), "upper_assets": np.ones(5)}, "maximum is 4"),
        (
            _factor_case,
            {"lower_assets": np.zeros(4), "upper_assets": np.ones(4)},
            "has length 4 but the risk data has 2",
        ),
        (_factor_case, {"lower_factors": -np.ones(2)}, "has length 2 but the risk data has 1 factors"),
        (_factor_case, {"cov": np.zeros((1, 1)), "idiosyncratic_risk": 5 * np.ones(2)}, "positive definite"),
        (_factor_case, {"exposure": np.array([[np.nan, 1.0]])}, "exposure must not contain NaN"),
        (_factor_case, {"idiosyncratic_risk": np.array([1.0, np.nan])}, "idiosyncratic_risk must not contain NaN"),
        (_factor_case, {"idiosyncratic_risk": np.array([1.0, np.inf])}, "idiosyncratic_risk must not contain NaN"),
        (_cvar_case, {"returns": np.full((50, 2), np.nan)}, "returns must not contain NaN"),
        (_sample_case, {"cov": np.array([[1.0, 0.9], [0.0, 4.0]])}, "must be symmetric"),
        (_sample_case, {"cov": 1e-6 * np.array([[1.0, 0.0], [0.9, 4.0]])}, "must be symmetric"),
        (
            _factor_case,
            {
                "exposure": np.ones((2, 2)),
                "cov": np.array([[1.0, 0.9], [0.0, 4.0]]),
                "lower_factors": -np.ones(2),
                "upper_factors": np.ones(2),
            },
            "must be symmetric",
        ),
    ],
)
def test_rejected_update_leaves_model_unchanged(case, change, error):
    """An invalid update must raise and leave every parameter as it was."""
    model, data = case()
    model.update(**data)
    before = _state(model)

    with pytest.raises((ValueError, np.linalg.LinAlgError), match=error):
        model.update(**{**data, **change})

    for old, new in zip(before, _state(model), strict=True):
        np.testing.assert_array_equal(old, new)


def test_rounding_asymmetry_is_accepted():
    """A covariance that is symmetric only up to rounding must still be accepted."""
    model, data = _sample_case()
    cov = np.array([[1.0, 0.3], [0.3 + 1e-9, 1.0]])
    model.update(**{**data, "cov": cov})

    assert model.estimate(np.array([0.5, 0.5, 0.0, 0.0])) == pytest.approx(np.sqrt(0.65))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("case", [_sample_case, _cvar_case, _factor_case])
def test_estimate_rejects_weights_that_are_not_finite(case, bad):
    """The norm counts such weights as zero, so the risk would come out too low."""
    model, data = case()
    model.update(**data)

    with pytest.raises(ValueError, match="weights must not contain NaN"):
        model.estimate(np.array([bad, 1.0, 0.0, 0.0]))


def test_factor_estimate_rejects_y_that_is_not_finite():
    """Factor exposures passed as y get the same check as the weights."""
    model, data = _factor_case()
    model.update(**data)

    with pytest.raises(ValueError, match="y must not contain NaN"):
        model.estimate(np.array([0.5, 0.5, 0.0, 0.0]), y=np.array([np.nan, 0.0]))

"""
The system models accept variables whose names are not strings.

A DataFrame built from an array, such as ``pd.DataFrame(x)``, has integer column
names. The system models joined the equation label and the name of each regressor
with ``+`` to build the names of the parameters, and raised a ``TypeError`` when
the model was created. The summaries of the results also joined the names of the
endogenous variables and the instruments as strings.
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
from pandas.testing import assert_frame_equal
import pytest

from linearmodels.system import IV3SLS, SUR, IVSystemGMM


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    nobs = 250
    z = rng.standard_normal((nobs, 3))
    v = rng.standard_normal((nobs, 2))
    endog = z @ np.array([[1.0, 0.5], [0.5, 1.0], [0.5, 0.5]]) + v
    x = rng.standard_normal((nobs, 2))
    e = rng.standard_normal((nobs, 2))
    y1 = 1 + x[:, 0] + endog.sum(1) + v.sum(1) + e[:, 0]
    y2 = 1 + x[:, 1] + e[:, 1]
    return {
        "dep1": pd.Series(y1, name=10),
        "dep2": pd.Series(y2, name=11),
        "exog1": pd.DataFrame({0: 1.0, 1: x[:, 0]}),
        "exog2": pd.DataFrame({0: 1.0, 7: x[:, 1]}),
        "endog": pd.DataFrame(endog, columns=[2, 3]),
        "instr": pd.DataFrame(z, columns=[4, 5, 6]),
    }


def named(data):
    """The same data with the names converted to strings."""
    out = {}
    for key, value in data.items():
        if isinstance(value, pd.Series):
            out[key] = value.rename(str(value.name))
        else:
            out[key] = value.rename(columns=str)
    return out


def iv_equations(data):
    return {
        "eq1": {
            "dependent": data["dep1"],
            "exog": data["exog1"],
            "endog": data["endog"],
            "instruments": data["instr"],
        },
        "eq2": {"dependent": data["dep2"], "exog": data["exog2"]},
    }


def sur_equations(data):
    return {
        "eq1": {
            "dependent": data["dep1"],
            "exog": pd.concat([data["exog1"], data["endog"]], axis=1),
        },
        "eq2": {"dependent": data["dep2"], "exog": data["exog2"]},
    }


CASES = [
    (SUR, sur_equations),
    (IV3SLS, iv_equations),
    (IVSystemGMM, iv_equations),
]
IDS = ["SUR", "IV3SLS", "IVSystemGMM"]


def without_time(summary):
    """The lines of a summary without the date and time of the estimation."""
    lines = str(summary).split("\n")
    return [line for line in lines if "Date:" not in line and "Time:" not in line]


@pytest.mark.parametrize(("model", "equations"), CASES, ids=IDS)
def test_params_non_string_names(data, model, equations):
    res = model(equations(data)).fit(cov_type="robust")
    expected = model(equations(named(data))).fit(cov_type="robust")
    assert list(res.params.index) == list(expected.params.index)
    assert "eq1_1" in res.params.index
    assert "eq2_7" in res.params.index
    assert_allclose(res.params, expected.params)
    assert_allclose(res.cov, expected.cov)


@pytest.mark.parametrize(("model", "equations"), CASES, ids=IDS)
def test_summary_non_string_names(data, model, equations):
    res = model(equations(data)).fit(cov_type="robust")
    expected = model(equations(named(data))).fit(cov_type="robust")
    assert without_time(res.summary) == without_time(expected.summary)
    for label in res.equation_labels:
        res_eq = res.equations[label].summary
        expected_eq = expected.equations[label].summary
        assert without_time(res_eq) == without_time(expected_eq)


@pytest.mark.parametrize("model", [IV3SLS, IVSystemGMM])
def test_instruments_in_summary_non_string_names(data, model):
    res = model(iv_equations(data)).fit(cov_type="robust")
    assert "4, 5, 6" in str(res.summary)
    text = str(res.equations["eq1"].summary)
    assert "Endogenous: 2, 3" in text
    assert "Instruments: 4, 5, 6" in text


@pytest.mark.parametrize(("model", "equations"), CASES, ids=IDS)
def test_predict_non_string_names(data, model, equations):
    mod = model(equations(data))
    res = mod.fit(cov_type="robust")
    expected = model(equations(named(data))).fit(cov_type="robust")
    assert_frame_equal(res.predict(dataframe=True), expected.predict(dataframe=True))
    assert_frame_equal(res.resids, expected.resids)
    out_of_sample = mod.predict(res.params, equations=equations(data))
    assert_frame_equal(out_of_sample, res.fitted_values)


def test_multivariate_ls_non_string_names(data):
    dep = pd.concat([data["dep1"], data["dep2"]], axis=1)
    exog = pd.concat([data["exog1"], data["endog"]], axis=1)
    res = SUR.multivariate_ls(dep, exog).fit()
    expected = SUR.multivariate_ls(dep.rename(columns=str), exog.rename(columns=str))
    expected_res = expected.fit()
    assert res.equation_labels == ["10", "11"]
    assert list(res.params.index) == list(expected_res.params.index)
    assert_allclose(res.params, expected_res.params)
    assert without_time(res.summary) == without_time(expected_res.summary)

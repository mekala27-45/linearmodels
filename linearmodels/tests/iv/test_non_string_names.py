"""
The summaries of the IV models accept variables whose names are not strings.

A DataFrame built from an array, such as ``pd.DataFrame(x)``, has integer column
names. The models are fit with these names and the parameters keep them, but the
summary of the results joined the names of the endogenous variables and the
instruments as strings and raised a ``TypeError``. The summary of the first stage
looked up its regressions by the names of the endogenous variables, which are stored
as strings, and raised a ``KeyError``, and ``compare`` raised a ``TypeError`` for the
names of the instruments.
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from linearmodels.iv import IV2SLS, IVGMM, IVGMMCUE, IVLIML, compare

MODELS = [IV2SLS, IVLIML, IVGMM, IVGMMCUE]


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    nobs = 250
    z = rng.standard_normal((nobs, 3))
    v = rng.standard_normal((nobs, 2))
    endog = z @ np.array([[1.0, 0.5], [0.5, 1.0], [0.5, 0.5]]) + v
    x = rng.standard_normal(nobs)
    y = 1 + x + endog.sum(1) + v.sum(1) + rng.standard_normal(nobs)
    exog = pd.DataFrame({0: 1.0, 1: x})
    return (
        pd.Series(y, name=10),
        exog,
        pd.DataFrame(endog, columns=[2, 3]),
        pd.DataFrame(z, columns=[4, 5, 6]),
    )


def named(data):
    """The same data with the names converted to strings."""
    dep, exog, endog, instr = data
    dep = dep.rename(str(dep.name))
    return (dep,) + tuple(d.rename(columns=str) for d in (exog, endog, instr))


def without_time(summary):
    """The lines of a summary without the date and time of the estimation."""
    lines = str(summary).split("\n")
    return [line for line in lines if "Date:" not in line and "Time:" not in line]


@pytest.mark.parametrize("model", MODELS)
def test_summary_non_string_names(data, model):
    res = model(*data).fit(cov_type="robust")
    expected = model(*named(data)).fit(cov_type="robust")
    assert_allclose(res.params, expected.params)
    text = str(res.summary)
    assert "Endogenous: 2, 3" in text
    assert "Instruments: 4, 5, 6" in text
    assert without_time(res.summary) == without_time(expected.summary)


@pytest.mark.parametrize("model", MODELS)
def test_first_stage_summary_non_string_names(data, model):
    res = model(*data).fit(cov_type="robust")
    expected = model(*named(data)).fit(cov_type="robust")
    assert str(res.first_stage.summary) == str(expected.first_stage.summary)


def test_compare_non_string_names(data):
    res = IV2SLS(*data).fit()
    expected = IV2SLS(*named(data)).fit()
    comp = str(compare({"a": res, "b": res}).summary)
    assert comp == str(compare({"a": expected, "b": expected}).summary)

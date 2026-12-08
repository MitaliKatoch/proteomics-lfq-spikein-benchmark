# tests on small data where I know the answer
# run: pytest -q

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import lfq  # noqa: E402


def test_label_truth():
    assert lfq.label_truth("P02768ups|ALBU_HUMAN_UPS") == "UPS"
    assert lfq.label_truth("sp|P38915|SPT8_YEAST") == "yeast"
    assert lfq.label_truth("sp|Q3E792|RS25A_YEAST;sp|P0C0T4|RS25B_YEAST") == "yeast"
    assert lfq.label_truth("sp|P38915|SPT8_YEAST;P02768ups|ALBU_HUMAN_UPS") == "mixed"


def test_median_normalise():
    m = pd.DataFrame(np.random.default_rng(0).normal(20, 2, (500, 4)) + [0, 1, -1, 2])
    n = lfq.median_normalise(m)
    assert np.allclose(n.median(), n.median().iloc[0])


def test_median_polish():
    # 4 peptides, samples 3 and 4 are 1.5 higher, one value missing
    row = np.array([0.0, 3.0, -2.0, 1.0])
    col = np.array([0.0, 0.0, 1.5, 1.5])
    x = 20 + row[:, None] + col[None, :]
    x[1, 2] = np.nan
    est = lfq.median_polish(x)
    assert np.allclose(est - est[0], col, atol=1e-6)


def test_bh_same_as_statsmodels():
    from statsmodels.stats.multitest import multipletests
    p = np.random.default_rng(1).uniform(size=200)
    assert np.allclose(lfq.bh_adjust(p), multipletests(p, method="fdr_bh")[1])


def test_prior_estimate():
    # simulate variances with d0 = 6 and s0^2 = 0.04
    rng = np.random.default_rng(2)
    true_var = 6 * 0.04 / rng.chisquare(6, 20000)
    s2 = true_var * rng.chisquare(4, 20000) / 4
    d0, s02 = lfq.fit_f_dist(s2, 4)
    assert d0 == pytest.approx(6, rel=0.15)
    assert s02 == pytest.approx(0.04, rel=0.05)


def test_ordinary_t_same_as_scipy():
    m = pd.DataFrame(np.random.default_rng(3).normal(size=(50, 6)), columns=list("abcdef"))
    res = lfq.moderated_ttest(m, ["A"] * 3 + ["B"] * 3, "A", "B").sort_index()
    p = stats.ttest_ind(m.iloc[:, 3:], m.iloc[:, :3], axis=1).pvalue
    assert np.allclose(res["p_ordinary_t"].values, p)


def test_moderated_t_same_as_limma():
    # compare with inmoose (python version of limma)
    limma = pytest.importorskip("inmoose.limma")
    rng = np.random.default_rng(4)
    true_var = 6 * 0.05 / rng.chisquare(6, 2000)
    y = rng.normal(0, np.sqrt(true_var)[:, None], (2000, 6))
    y[:100, 3:] += 1.5
    m = pd.DataFrame(y, columns=list("abcdef"))
    ours = lfq.moderated_ttest(m, ["A"] * 3 + ["B"] * 3, "A", "B").sort_index()

    design = np.column_stack([np.ones(6), [0, 0, 0, 1, 1, 1]])
    fit = limma.eBayes(limma.lmFit(y, design))
    assert np.allclose(ours["p"].values, np.asarray(fit.p_value)[:, 1], rtol=1e-6, atol=1e-10)

# Functions for the CPTAC spike-in analysis (label-free proteomics, MaxQuant peptides.txt)

import re
import warnings

import numpy as np
import pandas as pd
from scipy import special, stats


# ---- reading and filtering ----

def load_maxquant_peptides(path, prefix="Intensity "):
    df = pd.read_csv(path, sep="\t", low_memory=False)
    cols = [c for c in df.columns if c.startswith(prefix)]
    return df, cols


def filter_peptides(df):
    # remove decoys, contaminants and peptides without protein
    rev = df["Reverse"].eq("+")
    con = df["Potential contaminant"].eq("+")
    noprot = df["Proteins"].isna()
    out = df[~rev & ~con & ~noprot].copy()
    counts = {"peptides_in": len(df), "reverse": int(rev.sum()),
              "contaminants": int((con & ~rev).sum()), "peptides_out": len(out)}
    return out, counts


def label_truth(protein_group):
    # UPS = spiked in (changed), yeast = background (not changed), mixed = leave out
    ids = str(protein_group).split(";")
    if all("UPS" in x for x in ids):
        return "UPS"
    if all(x.endswith("_YEAST") for x in ids):
        return "yeast"
    return "mixed"


def intensity_matrix(df, cols):
    # log2 intensities, MaxQuant writes 0 for missing
    mat = np.log2(df[cols].astype(float).replace(0, np.nan))
    mat.columns = [re.sub("^Intensity ", "", c) for c in cols]
    return mat


# ---- normalisation ----

def median_normalise(mat):
    # same median for all samples
    med = mat.median()
    return mat - med + med.mean()


# ---- peptides to proteins ----

def median_polish(x, max_iter=10, tol=1e-6):
    # Tukey median polish, protein value per sample = overall + column effect
    x = np.asarray(x, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns
        r = x.copy()
        overall = 0.0
        row = np.zeros(x.shape[0])
        col = np.zeros(x.shape[1])
        for _ in range(max_iter):
            rmed = np.nan_to_num(np.nanmedian(r, axis=1))
            r = r - rmed[:, None]
            row = row + rmed
            d = np.nanmedian(col)
            col = col - d
            overall = overall + d

            cmed = np.nan_to_num(np.nanmedian(r, axis=0))
            r = r - cmed[None, :]
            col = col + cmed
            d = np.nanmedian(row)
            row = row - d
            overall = overall + d
            if max(np.abs(rmed).max(), np.abs(cmed).max()) < tol:
                break
    est = overall + col
    est[np.all(np.isnan(x), axis=0)] = np.nan
    return est


def summarise_proteins(mat, groups, method="median_polish"):
    prot = {}
    npep = {}
    for p, idx in groups.groupby(groups).groups.items():
        sub = mat.loc[idx]
        if method == "median_polish":
            prot[p] = median_polish(sub.values)
        else:
            prot[p] = sub.mean().values
        npep[p] = len(sub)
    prot = pd.DataFrame.from_dict(prot, orient="index", columns=mat.columns)
    return prot, pd.Series(npep)


# ---- missing values ----

def impute_minprob(prot, q=0.01, seed=42):
    # left-censored imputation like MinProb in DEP:
    # draw from normal around the 1% quantile of each sample, sd = median protein sd
    rng = np.random.default_rng(seed)
    out = prot.copy()
    sd = np.nanmedian(prot.std(axis=1))
    for c in out.columns:
        miss = out[c].isna()
        out.loc[miss, c] = rng.normal(np.nanquantile(prot[c], q), sd, miss.sum())
    return out


# ---- moderated t-test (empirical Bayes like limma) ----

def trigamma_inverse(x, max_iter=50, tol=1e-8):
    # newton iteration, same as in limma
    x = np.atleast_1d(np.asarray(x, dtype=float))
    y = 0.5 + 1 / x
    for _ in range(max_iter):
        tri = special.polygamma(1, y)
        dif = tri * (1 - tri / x) / special.polygamma(2, y)
        y = y + dif
        if np.all(-dif / y < tol):
            break
    return y


def fit_f_dist(s2, df):
    # prior df (d0) and prior variance (s0^2), method of moments (Smyth 2004)
    s2 = np.asarray(s2, float)
    df = np.broadcast_to(np.asarray(df, float), s2.shape)
    ok = np.isfinite(s2) & (df > 0)
    s2, df = s2[ok], df[ok]
    s2 = np.maximum(s2, 1e-5 * np.median(s2))
    e = np.log(s2) - special.digamma(df / 2) + np.log(df / 2)
    emean = e.mean()
    evar = np.sum((e - emean) ** 2) / (len(e) - 1) - np.mean(special.polygamma(1, df / 2))
    if evar > 0:
        d0 = 2 * trigamma_inverse(evar)[0]
        s02 = np.exp(emean + special.digamma(d0 / 2) - np.log(d0 / 2))
    else:
        d0, s02 = np.inf, np.exp(emean)
    return d0, s02


def moderated_ttest(prot, group, ref, test, min_per_group=2):
    # test vs ref for each protein, needs min_per_group values in both groups
    group = pd.Series(list(group), index=prot.columns)
    a = prot.loc[:, group == ref]
    b = prot.loc[:, group == test]
    na = a.notna().sum(axis=1)
    nb = b.notna().sum(axis=1)
    keep = (na >= min_per_group) & (nb >= min_per_group)
    a, b, na, nb = a[keep], b[keep], na[keep], nb[keep]

    lfc = b.mean(axis=1) - a.mean(axis=1)
    ss = (a.sub(a.mean(axis=1), axis=0) ** 2).sum(axis=1) + (b.sub(b.mean(axis=1), axis=0) ** 2).sum(axis=1)
    d = (na + nb - 2).astype(float)
    s2 = ss / d
    se_unscaled = np.sqrt(1 / na + 1 / nb)

    # shrink variances towards the prior
    d0, s02 = fit_f_dist(s2.values, d.values)
    if np.isinf(d0):
        s2_post = pd.Series(s02, index=s2.index)
        df_total = pd.Series(np.inf, index=s2.index)
    else:
        s2_post = (d0 * s02 + d * s2) / (d0 + d)
        df_total = np.minimum(d + d0, d.sum())

    t = lfc / (se_unscaled * np.sqrt(s2_post))
    t_ord = lfc / (se_unscaled * np.sqrt(s2))
    res = pd.DataFrame({
        "log2FC": lfc,
        "t": t,
        "p": 2 * stats.t.sf(np.abs(t), df_total),
        "p_ordinary_t": 2 * stats.t.sf(np.abs(t_ord), d),
        "n_ref": na,
        "n_test": nb,
    })
    res["q"] = bh_adjust(res["p"].values)
    res["q_ordinary_t"] = bh_adjust(res["p_ordinary_t"].values)
    res.attrs["d0"] = d0
    res.attrs["s0_squared"] = s02
    return res.sort_values("p")


def bh_adjust(p):
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1)
    return out


# ---- compare with the truth ----

def evaluate(res, truth, alpha=0.05, qcol="q"):
    t = truth.reindex(res.index)
    r = res[t.isin(["UPS", "yeast"])]
    t = t[r.index]
    sig = r[qcol] < alpha
    tp = int((sig & (t == "UPS")).sum())
    fp = int((sig & (t == "yeast")).sum())
    n_ups = int((t == "UPS").sum())
    return {
        "proteins_tested": len(r),
        "UPS_tested": n_ups,
        "significant": int(sig.sum()),
        "true_positives": tp,
        "false_positives": fp,
        "observed_FDP": fp / max(tp + fp, 1),
        "sensitivity": tp / max(n_ups, 1),
        "median_log2FC_UPS": float(r.loc[t == "UPS", "log2FC"].median()),
        "median_log2FC_yeast": float(r.loc[t == "yeast", "log2FC"].median()),
    }


def fdp_curve(res, truth, qcol="q"):
    t = truth.reindex(res.index)
    keep = t.isin(["UPS", "yeast"])
    r, t = res[keep], t[keep]
    rows = []
    for a in np.linspace(0.005, 0.2, 40):
        sig = r[qcol] < a
        tp = int((sig & (t == "UPS")).sum())
        fp = int((sig & (t == "yeast")).sum())
        rows.append({"nominal_FDR": a, "observed_FDP": fp / max(tp + fp, 1), "TP": tp, "FP": fp})
    return pd.DataFrame(rows)

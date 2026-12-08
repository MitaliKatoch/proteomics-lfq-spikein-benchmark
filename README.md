# proteomics-lfq-spikein-benchmark

Label-free proteomics analysis of the CPTAC spike-in data, where the true changes are known.
I wanted to see how filtering, missing values, normalisation, summarisation and the statistical test
change the result, and if the FDR is really controlled.

## Data

CPTAC study 6, lab 3, MaxQuant peptides.txt (DDA), from the statOmics teaching material
(https://github.com/statOmics). 48 human UPS1 proteins were spiked into yeast at 0.25 fmol/µl (A) and
0.74 fmol/µl (B), 3 replicates each. UPS proteins changed (expected log2FC 1.57), yeast proteins did not.

I start from the peptide table. I did not process raw MS files.

## Steps

1. remove reverse hits and contaminants, log2, 0 = missing
2. missing values vs intensity
3. peptide filter (at least 2 of 6 samples), median normalisation
4. peptides to proteins: median polish vs mean
5. moderated t-test (limma-style empirical Bayes), BH correction
6. compare with the truth, MinProb imputation with 20 seeds

## Results (5% FDR)

1,530 protein groups (37 UPS). 30 UPS and 1,330 yeast proteins had at least 2 values per condition.

| pipeline | UPS tested | true positives | false positives | median UPS log2FC |
|---|---|---|---|---|
| median polish + moderated t | 30 | 16 | 0 | 1.32 |
| ordinary t-test | 30 | 2 | 0 | 1.32 |
| mean of peptides | 30 | 3 | 0 | 0.87 |
| MinProb imputation | 36 | 13 | 2 | 1.37 |

- missing values depend on intensity, UPS peptides are missing more in A
- median polish estimates the fold change much better than the mean of peptides
- the moderated t-test finds many more UPS proteins than the ordinary t-test
- with imputation, the FDP was 11 to 15% at 5% FDR in all 20 seeds
- all options underestimate the expected log2FC (ratio compression)

![FDR](figures/05_fdr_control.png)

Full analysis: `notebooks/cptac_spikein_analysis.ipynb` (HTML in `reports/`).

## Tests

`tests/test_lfq.py` checks the functions on small data with known results. The moderated t-test
p-values are compared with inmoose (Python version of limma), BH with statsmodels, the t-test with scipy.

## How to run

Python 3.11 or newer.

```
pip install -r requirements.txt
bash data/download_data.sh
pytest -q
jupyter nbconvert --to notebook --execute --inplace notebooks/cptac_spikein_analysis.ipynb
```

## Next

Other CPTAC concentrations and labs, MSstats / DEP / msqrob2 in R, a DIA dataset.

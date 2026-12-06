# Changelog

## 1.1.0 - 2026-12-06
- Added `data/human_labels/independent_ratings_150_five_raters.csv`: ratings of three further raters (raters 3 to 5) on the same 150 pairs, alongside the original raters 1 and 2. Ratings only; free-text notes and rater names are not released. The two-rater file and the 130-pair gold set are unchanged.

## 1.0.0 - 2026-11-25
- First release: 699 file-level records (cut-off 0.91, Sylius replaces Fat Free CRM), 73k scenario-level observations, independent two-rater labels, prediction results and code.

The scenario-level files are shipped as `.csv.gz`; `scen_make_dataset.py` writes plain CSV, so gzip its output to match.

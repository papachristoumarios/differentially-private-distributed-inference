# Datasets

Third-party data used by the experiments. Each item is redistributed under its own license,
stated below; none of it is covered by the repository's MIT license.

| Path | Used by | Source | License |
|---|---|---|---|
| `atcg_study175/AIDS_ClinicalTrial_GroupStudy175.csv` | `clinical_trials.ipynb` (Figures 1, 2, EC runtime; Section 4.1) | AIDS Clinical Trials Group Study 175 (Hammer et al., 1996; ClinicalTrials.gov NCT00000625), as distributed by the UCI Machine Learning Repository / Kaggle. `readme.txt` is the distributor's description. | ODC Open Database License (ODbL) 1.0, per `readme.txt` |
| `41588_2018_312_MOESM3_ESM.xlsx` | `clinical_trials.ipynb` (cancer-cohort figure, Appendix EC) | Supplementary Table 3 of Samstein et al., "Tumor mutational load predicts survival after immunotherapy across multiple cancer types", *Nature Genetics* 51, 202-206 (2019). | Nature Genetics supplementary material; redistributed for reproducibility, cite the article |
| `tmb_mskcc_2018/` | `clinical_trials.ipynb` (survival curves of the cancer cohort) | The same cohort as curated by cBioPortal (study `tmb_mskcc_2018`). `Readme.txt` and `LICENSE` are cBioPortal's. | ODC Open Database License (ODbL) 1.0, per `tmb_mskcc_2018/LICENSE` |
| `nyc_hospitals_w_organizations.csv` | `dp_gwas/run_nyc_region_experiment.py` (Figure 3, Figure EC.5; Section 4.2) | Derived by the authors from the US Hospital Locations dataset (Homeland Infrastructure Foundation-Level Data, via Kaggle, 2020): the 84 open acute-care hospitals of the eight NYC-area counties with their bed counts, coordinates, and parent organization. | Public domain (US government data); the organization mapping is the authors' |

The genotype data of the genetic association study are simulated with `msprime` at run time
(fixed seeds), so no genetic data are shipped.

Large files that some scripts can optionally use but the paper does not (`IHAC_meta/`,
`us_hospital_*.csv`, `datasets.zip`) are intentionally excluded from the repository and from
the reproducibility archive.

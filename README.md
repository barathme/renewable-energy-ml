# Explainable ML for Renewable Energy Share Prediction — 79 Nations

**Paper:** Explainable Machine Learning for Predicting Renewable Energy Share Across 79 Nations: A Dual-Model Framework Addressing Target Leakage, with Panel-Data Comparisons and Implications for India's Energy Transition

**Journal:** *Renewable Energy* (Elsevier, ISSN 0960-1481)

**Authors:** [To be inserted upon acceptance]

---

## Quick Start (Reproduce All Results)

```bash
git clone https://github.com/[repository]
cd [repository]
pip install -r requirements.txt
python code/analysis.py
```

**Runtime:** approximately 8–12 minutes on a standard laptop.
**Seed:** 42 (all stochastic operations fixed).

---

## Data Source

| Item | Detail |
|---|---|
| **Source** | Our World in Data — Global Energy Repository |
| **URL** | https://github.com/owid/energy-data |
| **License** | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| **Primary sources** | Energy Institute Statistical Review of World Energy (2024); IEA |
| **Citation** | Ritchie H., Rosado P., Roser M. (2023). Energy. OurWorldInData.org |

The raw dataset is **downloaded automatically** by `code/analysis.py`. No manual download is required. The processed clean panel (`data/energy_panel_clean.csv`) is also included as a fallback.

---

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── code/
│   └── analysis.py            ← Single script reproducing ALL results
├── data/
│   └── energy_panel_clean.csv ← Processed panel (1,817 obs, 79 countries, 2000–2022)
├── results/
│   ├── tables/
│   │   ├── Table1_descriptives.csv
│   │   ├── Table2_India.csv
│   │   ├── Table3_leakage_demo.csv
│   │   ├── Table4_panel_comparison.csv
│   │   ├── Table5_model_performance.csv
│   │   ├── Table6_rolling_origin.csv
│   │   ├── Table7_SHAP_corrected.csv   ← SHAP with verified bootstrap CIs
│   │   ├── LOCO_results.csv            ← 79-country LOCO validation
│   │   └── key_numbers.json            ← All numbers cited in paper
│   └── figures/
│       ├── Figure1_model_comparison.png
│       ├── Figure2_ModelA_vs_B.png
│       ├── Figure3_panel_comparison.png
│       ├── Figure4_actual_vs_predicted.png
│       ├── Figure5_SHAP_ModelA.png
│       ├── Figure6_SHAP_ModelB.png     ← With verified 95% bootstrap CIs
│       ├── Figure7_ablation.png
│       ├── Figure8_ALE_PDP.png         ← ALE + PDP comparison
│       ├── Figure9_India_trajectory.png
│       ├── Figure10_regional_heatmap.png
│       ├── Figure_LOCO_distribution.png
│       └── Figure_correlation_heatmap.png
└── supplementary/
    └── (see Supplementary Materials section below)
```

---

## Key Results (All Reproducible with seed=42)

| Result | Value |
|---|---|
| Observations | 1,817 (79 countries × 2000–2022) |
| **Leakage demo** (Ridge, solar+wind+hydro only) | **Temporal R² = 0.9162** |
| Model A XGB (with solar/wind/hydro) | Temporal R² = 0.9794 |
| **Model B XGB** (without solar/wind/hydro) | **Temporal R² = 0.9652** [95% CI: 0.9489–0.9760] |
| Pooled OLS (panel benchmark) | Temporal R² = 0.8309 |
| Within Estimator (country FE) | Temporal R² = 0.9647 |
| XGBoost + FE dummies | Temporal R² = 0.9729 |
| Rolling-origin R² (5 windows) | 0.943–0.954 |
| GroupKFold by country | 0.519 ± 0.292 |
| LOCO median R² | −0.409 |
| **Top SHAP predictor (Model B)** | Fossil Fuel Share (mean\|SHAP\| = 8.372; CI: 7.537–9.094) |
| Top ablation impact | Fossil Fuel Share (ΔR² = −0.049) |
| India 2022 renewable share | 9.42% |
| World median 2022 | ~10.5% |

---

## Methodological Notes

### Target Leakage
Solar share, wind share, and hydropower share are **sub-components** of the target variable (renewable energy share = (solar + wind + hydro + biomass + geothermal) / TFEC × 100). Including them as predictors creates definitional leakage. Model B excludes them; Model A retains them for literature comparability.

### Model B Labelling
Model B is described as "free from **direct definitional leakage**" (not "leakage-free"). Carbon intensity (gCO₂/kWh) is acknowledged as a proxy variable for the generation mix; fossil fuel share is acknowledged to have a near-identity relationship with the target. Ablation results for both are reported.

### Bootstrap CI Correction
The SHAP bootstrap CIs in `Table7_SHAP_corrected.csv` use correct paired-bootstrap resampling (same row indices applied to both data and SHAP computation). All mean |SHAP| values are verified to lie strictly inside their 95% CIs. An earlier version contained an indexing error causing means to lie outside CIs; this has been corrected.

### ALE vs PDP
ALE plots (Apley & Zhu, 2020) are reported alongside PDPs. ALE accounts for feature correlations; PDP assumes independence. Both approaches show qualitatively similar results for fossil fuel share and energy per capita.

---

## Supplementary Materials (for Journal Submission)

The following files are submitted as supplementary material to *Renewable Energy*:

| File | Contents |
|---|---|
| `Supplementary_Table_S1_Codebook.xlsx` | Full variable codebook with definitions, units, OWID column names |
| `Supplementary_Table_S2_LOCO_all79.csv` | LOCO R² for all 79 countries |
| `Supplementary_Table_S3_rolling_origin.csv` | Rolling-origin validation (5 windows) |
| `Supplementary_Table_S4_SHAP_corrected.csv` | SHAP with 95% bootstrap CIs (verified) |
| `Supplementary_Figure_S1_LOCO_distribution.png` | LOCO R² histogram |
| `Supplementary_Figure_S2_correlation_heatmap.png` | Predictor correlation matrix |

---

## Software Environment

| Package | Version |
|---|---|
| Python | 3.12 |
| scikit-learn | 1.4.2 |
| XGBoost | 2.1.0 |
| LightGBM | 4.3.0 |
| SHAP | 0.46.0 |
| pandas | ≥ 2.0 |
| numpy | ≥ 1.24 |
| matplotlib | ≥ 3.7 |
| seaborn | ≥ 0.12 |
| statsmodels | ≥ 0.14 |

---

## Citation

If you use this code or data, please cite:

> [BARADESWARAN A, PADMA PRIYA R]. (2025). Explainable Machine Learning for Predicting Renewable Energy Share Across 79 Nations. *Renewable Energy*. [DOI upon acceptance]

And the underlying data:

> Ritchie, H., Rosado, P., & Roser, M. (2023). Energy. Published online at OurWorldInData.org. https://ourworldindata.org/energy [CC BY 4.0]

---

## License

**Code:** MIT License  
**Data:** CC BY 4.0 (Our World in Data)

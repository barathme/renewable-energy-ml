"""
analysis.py
===========
Explainable Machine Learning for Predicting Renewable Energy Share Across 79 Nations

Authors: [To be inserted]
Journal: Renewable Energy (Elsevier, ISSN 0960-1481)
Date:    June 2025

REPRODUCIBILITY INSTRUCTIONS
------------------------------
1. Install dependencies:
      pip install pandas numpy scikit-learn xgboost lightgbm shap matplotlib seaborn statsmodels scipy

2. Data: The raw dataset is downloaded automatically from Our World in Data GitHub
      URL: https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv
      License: Creative Commons Attribution 4.0 (CC BY 4.0)
      Citation: Ritchie H., Rosado P., Roser M. (2023). Energy. OurWorldInData.org

3. Run:
      python analysis.py

4. Outputs:
      results/energy_panel_clean.csv   — cleaned panel dataset (1,817 obs, 79 countries)
      results/Table1_VIF.csv           — VIF scores for all predictors
      results/Table2_descriptives.csv  — descriptive statistics
      results/Table3_India.csv         — India time series
      results/Table4_performance.csv   — all model performance (random + CV + temporal)
      results/Table5_SHAP.csv          — global SHAP importance rankings
      figures/Figure1_*.png            — all 8 figures used in paper
      results/key_numbers.json         — all numeric results cited in paper

RANDOM SEED: 42 (all stochastic operations)
PYTHON:      3.12
"""

# ══════════════════════════════════════════════════════════════════════════════
# 0. IMPORTS
# ══════════════════════════════════════════════════════════════════════════════
import os, json, warnings, urllib.request, io
warnings.filterwarnings("ignore")

import numpy  as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr

from sklearn.model_selection  import train_test_split, KFold, cross_validate
from sklearn.preprocessing    import StandardScaler
from sklearn.ensemble         import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model     import Ridge
from sklearn.neural_network   import MLPRegressor
from sklearn.metrics          import r2_score, mean_squared_error, mean_absolute_error
from sklearn.inspection       import PartialDependenceDisplay
from statsmodels.stats.outliers_influence import variance_inflation_factor

import xgboost  as xgb
import lightgbm as lgb
import shap

# ── Directories ───────────────────────────────────────────────────────────────
os.makedirs("results",  exist_ok=True)
os.makedirs("figures",  exist_ok=True)

SEED = 42
np.random.seed(SEED)

# ── Plot style ─────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.size": 11, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
})
PALETTE = {
    "RF":    "#2166ac", "XGB":   "#d6604d", "LGB":   "#4dac26",
    "GBM":  "#8073ac",  "Ridge": "#b2abd2", "MLP":   "#f1a340",
}

print("=" * 70)
print("RENEWABLE ENERGY ML ANALYSIS  |  seed=42  |  Python 3.12")
print("=" * 70)

# ══════════════════════════════════════════════════════════════════════════════
# 1. DOWNLOAD DATA
# ══════════════════════════════════════════════════════════════════════════════
print("\n[1] Downloading Our World in Data — Energy Dataset...")
URL = "https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv"
req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req, timeout=60) as r:
    raw = pd.read_csv(io.BytesIO(r.read()))
print(f"    Downloaded: {raw.shape[0]:,} rows × {raw.shape[1]} columns")
print(f"    Countries: {raw.country.nunique()} | Years: {raw.year.min()}–{raw.year.max()}")

# ══════════════════════════════════════════════════════════════════════════════
# 2. CLEAN & BUILD PANEL
# ══════════════════════════════════════════════════════════════════════════════
print("\n[2] Cleaning and building panel dataset...")

EXCLUDE = {
    "World", "Africa", "Asia", "Europe", "North America", "South America",
    "Oceania", "European Union", "OECD", "Low-income countries",
    "High-income countries", "Middle-income countries",
    "Lower-middle-income countries", "Upper-middle-income countries",
    "Asia Pacific", "Latin America and Caribbean", "Sub-Saharan Africa",
    "Middle East",
}

SOURCE_COLS = {
    "renewables_share_energy":      "renewable_share",
    "fossil_share_energy":          "fossil_share",
    "coal_share_energy":            "coal_share",
    "solar_share_energy":           "solar_share",
    "wind_share_energy":            "wind_share",
    "hydro_share_energy":           "hydro_share",
    "low_carbon_share_energy":      "low_carbon_share",
    "carbon_intensity_elec":        "carbon_intensity",
    "energy_per_capita":            "energy_per_capita",
    "per_capita_electricity":       "elec_demand_pc",
    "gdp":                          "gdp",
    "population":                   "population",
}

available = {k: v for k, v in SOURCE_COLS.items() if k in raw.columns}

df = (raw
      .query("year >= 2000 and year <= 2022")
      .query("iso_code.notna() and iso_code.str.len() == 3")
      .loc[~raw.country.isin(EXCLUDE)]
      .rename(columns=available)
      [["country", "iso_code", "year"] + list(available.values())]
      .copy())

# Compute GDP per capita
if "gdp" in df.columns and "population" in df.columns:
    df["gdp_per_capita"] = df["gdp"] / df["population"]

# Drop rows missing the target
df = df.dropna(subset=["renewable_share"]).reset_index(drop=True)

print(f"    Analytic sample: {len(df):,} rows | "
      f"{df.iso_code.nunique()} countries | "
      f"{df.year.min()}–{df.year.max()}")

# Save clean dataset
df.to_csv("results/energy_panel_clean.csv", index=False)
print("    Saved: results/energy_panel_clean.csv")

# ══════════════════════════════════════════════════════════════════════════════
# 3. FEATURES AND VIF SCREENING
# ══════════════════════════════════════════════════════════════════════════════
print("\n[3] Multicollinearity screening (VIF)...")

CANDIDATE_FEATURES = [
    "fossil_share", "low_carbon_share", "coal_share", "solar_share",
    "wind_share", "hydro_share", "carbon_intensity",
    "energy_per_capita", "elec_demand_pc", "gdp_per_capita", "population",
]
# Keep only columns that exist
CANDIDATE_FEATURES = [f for f in CANDIDATE_FEATURES if f in df.columns]

df_vif = df[CANDIDATE_FEATURES].dropna()
Xs_vif = StandardScaler().fit_transform(df_vif.values)

vif_rows = []
print(f"    {'Feature':<30} {'VIF':>12}  {'Status'}")
print("    " + "-" * 55)
for i, col in enumerate(CANDIDATE_FEATURES):
    vif = variance_inflation_factor(Xs_vif, i)
    status = "REMOVED — perfect collinearity" if vif > 1e6 else "OK"
    print(f"    {col:<30} {vif:>12.2f}  {status}")
    vif_rows.append({"Feature": col, "VIF": round(float(vif), 2), "Status": status})

pd.DataFrame(vif_rows).to_csv("results/Table1_VIF.csv", index=False)

# Remove perfectly collinear predictor
# low_carbon_share ≈ 100 − fossil_share (r = −1.000, VIF > 5e11) → REMOVE
FEATURE_COLS = [f for f in CANDIDATE_FEATURES if f != "low_carbon_share"]
print(f"\n    Final feature set ({len(FEATURE_COLS)} predictors):")
print(f"    {', '.join(FEATURE_COLS)}")

FEATURE_LABELS = {
    "fossil_share":      "Fossil Fuel Share (%)",
    "coal_share":        "Coal Share (%)",
    "solar_share":       "Solar Share (%)",
    "wind_share":        "Wind Share (%)",
    "hydro_share":       "Hydropower Share (%)",
    "carbon_intensity":  "Carbon Intensity (gCO₂/kWh)",
    "energy_per_capita": "Energy per Capita (kWh)",
    "elec_demand_pc":    "Electricity Demand pc (MWh)",
    "gdp_per_capita":    "GDP per Capita (USD)",
    "population":        "Population",
}

# ══════════════════════════════════════════════════════════════════════════════
# 4. DESCRIPTIVE STATISTICS
# ══════════════════════════════════════════════════════════════════════════════
print("\n[4] Descriptive statistics...")

all_vars = ["renewable_share"] + FEATURE_COLS
desc = df[all_vars].describe().T[["mean", "std", "min", "50%", "max"]].round(3)
desc.columns = ["Mean", "SD", "Min", "Median", "Max"]
desc.to_csv("results/Table2_descriptives.csv")
print(desc.to_string())

# India time series
india = df[df.iso_code == "IND"].sort_values("year")
india[["country", "year", "renewable_share", "fossil_share",
       "solar_share", "wind_share", "carbon_intensity",
       "gdp_per_capita"]].to_csv("results/Table3_India.csv", index=False)
print(f"\n    India rows: {len(india)} | "
      f"Renewable: {india.renewable_share.min():.1f}% min "
      f"→ {india.renewable_share.iloc[-1]:.1f}% (2022)")

# ══════════════════════════════════════════════════════════════════════════════
# 5. PREPARE FEATURE MATRIX
# ══════════════════════════════════════════════════════════════════════════════
print("\n[5] Preparing feature matrix...")

df_model = df[["country", "iso_code", "year",
               "renewable_share"] + FEATURE_COLS].dropna()
print(f"    After dropping NaN: {len(df_model):,} obs")

X = df_model[FEATURE_COLS].values
y = df_model["renewable_share"].values

# ── 5a. Random 80/20 split ────────────────────────────────────────────────────
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.20, random_state=SEED)
scaler  = StandardScaler()
X_tr_s  = scaler.fit_transform(X_tr)
X_te_s  = scaler.transform(X_te)
print(f"    Random split: train={len(y_tr)}, test={len(y_te)}")

# ── 5b. Temporal split ────────────────────────────────────────────────────────
mask_tr = df_model.year <= 2018
mask_te = df_model.year >= 2019
X_ttr, y_ttr = df_model.loc[mask_tr, FEATURE_COLS].values, df_model.loc[mask_tr, "renewable_share"].values
X_tte, y_tte = df_model.loc[mask_te, FEATURE_COLS].values, df_model.loc[mask_te, "renewable_share"].values
scl_t   = StandardScaler()
X_ttr_s = scl_t.fit_transform(X_ttr)
X_tte_s = scl_t.transform(X_tte)
print(f"    Temporal: train={len(y_ttr)} (2000–2018), test={len(y_tte)} (2019–2022)")

# ══════════════════════════════════════════════════════════════════════════════
# 6. DEFINE MODELS
# ══════════════════════════════════════════════════════════════════════════════
MODELS = {
    "RF":    RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1),
    "XGB":   xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                               subsample=0.8, random_state=SEED, n_jobs=-1, verbosity=0),
    "LGB":   lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=63,
                                random_state=SEED, n_jobs=-1, verbose=-1),
    "GBM":   GradientBoostingRegressor(n_estimators=300, max_depth=5,
                                        learning_rate=0.05, random_state=SEED),
    "Ridge": Ridge(alpha=1.0),
    "MLP":   MLPRegressor(hidden_layer_sizes=(128, 64), activation="relu",
                          learning_rate_init=0.001, max_iter=500, random_state=SEED),
}
SCALE_MODELS = {"Ridge", "MLP"}   # these need standardised inputs

# ══════════════════════════════════════════════════════════════════════════════
# 7. TRAIN AND EVALUATE
# ══════════════════════════════════════════════════════════════════════════════
print("\n[6] Training and evaluating all models...")

def neg_rmse(est, X, y): return -np.sqrt(mean_squared_error(y, est.predict(X)))
def neg_mae(est, X, y):  return -mean_absolute_error(y, est.predict(X))

kf = KFold(n_splits=10, shuffle=True, random_state=SEED)

perf_rows = []
trained_models = {}
best_name, best_r2, best_model = None, -np.inf, None

print(f"\n  {'Model':<8} "
      f"{'Rnd R²':>8} {'Rnd RMSE':>10} "
      f"{'CV R²':>14} {'CV RMSE':>14} "
      f"{'Tmp R²':>8} {'Tmp RMSE':>10}")
print("  " + "-" * 80)

for name, model in MODELS.items():
    # Random split
    Xtr = X_tr_s if name in SCALE_MODELS else X_tr
    Xte = X_te_s if name in SCALE_MODELS else X_te
    model.fit(Xtr, y_tr)
    yp  = model.predict(Xte)
    r2  = r2_score(y_te, yp)
    rmse= np.sqrt(mean_squared_error(y_te, yp))
    mae = mean_absolute_error(y_te, yp)

    # 10-fold CV
    Xtr_cv = X_tr_s if name in SCALE_MODELS else X_tr
    cv = cross_validate(
        MODELS[name].__class__(**MODELS[name].get_params()),
        Xtr_cv, y_tr, cv=kf,
        scoring={"r2": "r2", "rmse": neg_rmse, "mae": neg_mae},
        n_jobs=-1)
    cv_r2_m  = cv["test_r2"].mean();    cv_r2_s  = cv["test_r2"].std()
    cv_rmse_m = -cv["test_rmse"].mean(); cv_rmse_s = cv["test_rmse"].std()
    cv_mae_m  = -cv["test_mae"].mean();  cv_mae_s  = cv["test_mae"].std()

    # Temporal
    Xtr2 = X_ttr_s if name in SCALE_MODELS else X_ttr
    Xte2 = X_tte_s if name in SCALE_MODELS else X_tte
    m2   = MODELS[name].__class__(**MODELS[name].get_params())
    m2.fit(Xtr2, y_ttr)
    yp2  = m2.predict(Xte2)
    r2t  = r2_score(y_tte, yp2)
    rmst = np.sqrt(mean_squared_error(y_tte, yp2))
    maat = mean_absolute_error(y_tte, yp2)

    print(f"  {name:<8} {r2:>8.4f} {rmse:>10.4f} "
          f"  {cv_r2_m:.4f}±{cv_r2_s:.4f} {cv_rmse_m:.4f}±{cv_rmse_s:.4f} "
          f"  {r2t:>8.4f} {rmst:>10.4f}")

    perf_rows.append({
        "Model": name,
        "Random_R2": round(r2, 4), "Random_RMSE": round(rmse, 4), "Random_MAE": round(mae, 4),
        "CV_R2_mean": round(cv_r2_m, 4), "CV_R2_sd": round(cv_r2_s, 4),
        "CV_RMSE_mean": round(cv_rmse_m, 4), "CV_RMSE_sd": round(cv_rmse_s, 4),
        "CV_MAE_mean": round(cv_mae_m, 4), "CV_MAE_sd": round(cv_mae_s, 4),
        "Temporal_R2": round(r2t, 4), "Temporal_RMSE": round(rmst, 4), "Temporal_MAE": round(maat, 4),
    })
    trained_models[name] = model
    if r2 > best_r2 and name not in {"MLP"}:   # XGB preferred for SHAP
        best_r2, best_name, best_model = r2, name, model

# Force XGB as SHAP model (SHAP TreeExplainer compatible, near-best)
if "XGB" in trained_models:
    shap_model_name = "XGB"
    shap_model      = trained_models["XGB"]
else:
    shap_model_name = best_name
    shap_model      = best_model

print(f"\n  Best random-split model: {best_name}  (R²={best_r2:.4f})")
print(f"  SHAP model: {shap_model_name}")

perf_df = pd.DataFrame(perf_rows)
perf_df.to_csv("results/Table4_performance.csv", index=False)
print("  Saved: results/Table4_performance.csv")

# ══════════════════════════════════════════════════════════════════════════════
# 8. SHAP ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
print("\n[7] SHAP analysis on full sample...")

X_full  = df_model[FEATURE_COLS].values
explainer  = shap.TreeExplainer(shap_model)
shap_vals  = explainer.shap_values(X_full)
mean_abs   = np.abs(shap_vals).mean(axis=0)
order      = np.argsort(mean_abs)[::-1]
top5_idx   = order[:5]
top2_idx   = order[:2]

shap_df = pd.DataFrame({
    "Rank":     range(1, len(FEATURE_COLS)+1),
    "Feature":  [FEATURE_COLS[i] for i in order],
    "Label":    [FEATURE_LABELS.get(FEATURE_COLS[i], FEATURE_COLS[i]) for i in order],
    "Mean_SHAP":[round(float(mean_abs[i]), 4) for i in order],
})
shap_df.to_csv("results/Table5_SHAP.csv", index=False)
print("  Top 5 SHAP features:")
for _, row in shap_df.head(5).iterrows():
    print(f"    {row['Label']:<35} {row['Mean_SHAP']:.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# 9. FIGURES
# ══════════════════════════════════════════════════════════════════════════════
print("\n[8] Generating all figures...")

# ── Figure 1: Model comparison with CV error bars ─────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
metrics      = ["Random_R2",   "Random_RMSE",    "Random_MAE"]
cv_mean_keys = ["CV_R2_mean",  "CV_RMSE_mean",   "CV_MAE_mean"]
cv_sd_keys   = ["CV_R2_sd",    "CV_RMSE_sd",     "CV_MAE_sd"]
ylabels      = ["R²",          "RMSE (pp)",       "MAE (pp)"]
higher_better= [True,           False,             False]

for ax, mk, cmk, csk, yl, hb in zip(
        axes, metrics, cv_mean_keys, cv_sd_keys, ylabels, higher_better):
    vals   = perf_df[mk].tolist()
    cv_m   = perf_df[cmk].tolist()
    cv_s   = perf_df[csk].tolist()
    names  = perf_df["Model"].tolist()
    colors = [PALETTE.get(n, "#888888") for n in names]
    bars   = ax.bar(names, vals, color=colors, edgecolor="black", linewidth=0.6, width=0.55)
    ax.errorbar(names, cv_m, yerr=cv_s, fmt="none", ecolor="black", capsize=4, lw=1.4)
    ax.set_ylabel(yl, labelpad=6); ax.tick_params(axis="x", rotation=30)
    bi = vals.index(max(vals) if hb else min(vals))
    bars[bi].set_edgecolor("#DAA520"); bars[bi].set_linewidth(2.2)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + max(vals)*0.01,
                f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
plt.tight_layout(pad=1.5)
plt.savefig("figures/Figure1_model_comparison.png", dpi=300, bbox_inches="tight")
plt.close(); print("  Figure 1 saved")

# ── Figure 2: Actual vs Predicted ─────────────────────────────────────────────
yp_best = shap_model.predict(X_te)
r2_best = perf_df.loc[perf_df.Model == shap_model_name, "Random_R2"].values[0]
fig, ax = plt.subplots(figsize=(6, 5.5))
ax.scatter(y_te, yp_best, alpha=0.40, s=25, c="#2166ac", edgecolors="none")
mn, mx = min(y_te.min(), yp_best.min()), max(y_te.max(), yp_best.max())
ax.plot([mn, mx], [mn, mx], "r--", lw=1.6, label="1:1 reference line")
ax.set_xlabel("Observed Renewable Energy Share (%)")
ax.set_ylabel("Predicted Renewable Energy Share (%)")
ax.text(0.05, 0.93, f"R² = {r2_best:.4f}", transform=ax.transAxes, fontsize=11, va="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#aaaaaa"))
ax.legend(framealpha=0.9)
plt.tight_layout(pad=1.5)
plt.savefig("figures/Figure2_actual_vs_predicted.png", dpi=300, bbox_inches="tight")
plt.close(); print("  Figure 2 saved")

# ── Figure 3: SHAP global importance bar ─────────────────────────────────────
n = len(shap_df)
fig, ax = plt.subplots(figsize=(9, 5.5))
colors_bar = plt.cm.Blues(np.linspace(0.35, 0.85, n))[::-1]
bars = ax.barh(shap_df["Label"].tolist()[::-1],
               shap_df["Mean_SHAP"].tolist()[::-1],
               color=colors_bar, edgecolor="black", linewidth=0.4)
ax.set_xlabel("Mean |SHAP Value|", labelpad=6)
for bar, v in zip(bars, shap_df["Mean_SHAP"].tolist()[::-1]):
    ax.text(v + 0.04, bar.get_y() + bar.get_height()/2,
            f"{v:.3f}", va="center", fontsize=9)
plt.tight_layout(pad=1.5)
plt.savefig("figures/Figure3_SHAP_bar.png", dpi=300, bbox_inches="tight")
plt.close(); print("  Figure 3 saved")

# ── Figure 4: SHAP beeswarm ───────────────────────────────────────────────────
X_df = pd.DataFrame(X_full, columns=[FEATURE_LABELS.get(f, f) for f in FEATURE_COLS])
plt.figure(figsize=(9, 5.5))
shap.summary_plot(shap_vals[:, top5_idx], X_df.iloc[:, top5_idx],
                  max_display=5, show=False, plot_size=None)
plt.gca().set_title("")
plt.gca().tick_params(axis="both", labelsize=11)
plt.gca().set_xlabel("SHAP Value", fontsize=11)
plt.tight_layout(pad=1.5)
plt.savefig("figures/Figure4_SHAP_summary.png", dpi=300, bbox_inches="tight")
plt.close(); print("  Figure 4 saved")

# ── Figure 5: India trajectory ────────────────────────────────────────────────
india_ts = df_model[df_model.iso_code == "IND"].sort_values("year")
world_ts  = df_model.groupby("year")["renewable_share"].median().reset_index()
fig, ax   = plt.subplots(figsize=(9, 4.5))
ax.plot(india_ts.year, india_ts.renewable_share,
        "o-", color="#d6604d", lw=2.2, ms=6, label="India")
ax.plot(world_ts.year, world_ts.renewable_share,
        "s--", color="#2166ac", lw=2.0, ms=5, label="Global Median (79 countries)")
world_m = world_ts[world_ts.year.isin(india_ts.year)]["renewable_share"].values
ax.fill_between(india_ts.year.values, india_ts.renewable_share.values,
                world_m, alpha=0.10, color="#d6604d")
ax.set_xlabel("Year"); ax.set_ylabel("Renewable Energy Share (%)")
ax.legend(framealpha=0.9); ax.set_xlim(1999, 2023)
plt.tight_layout(pad=1.5)
plt.savefig("figures/Figure5_India_trajectory.png", dpi=300, bbox_inches="tight")
plt.close(); print("  Figure 5 saved")

# ── Figure 6: PDPs ───────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
PartialDependenceDisplay.from_estimator(
    shap_model, X_full,
    features=[int(top2_idx[0]), int(top2_idx[1])],
    feature_names=[FEATURE_LABELS.get(f, f) for f in FEATURE_COLS],
    ax=axes, grid_resolution=60, random_state=SEED)
for ax2, fi in zip(axes, top2_idx):
    ax2.set_title("")
    ax2.set_xlabel(FEATURE_LABELS.get(FEATURE_COLS[fi], FEATURE_COLS[fi]))
    ax2.set_ylabel("Predicted Renewable Share (%)")
plt.tight_layout(pad=1.5)
plt.savefig("figures/Figure6_PDP.png", dpi=300, bbox_inches="tight")
plt.close(); print("  Figure 6 saved")

# ── Figure 7: Regional heatmap ────────────────────────────────────────────────
REGION_MAP = {
    "IND":"South Asia","PAK":"South Asia","BGD":"South Asia",
    "LKA":"South Asia","NPL":"South Asia",
    "CHN":"East Asia","JPN":"East Asia","KOR":"East Asia",
    "USA":"North America","CAN":"North America","MEX":"North America",
    "BRA":"Latin America","ARG":"Latin America","COL":"Latin America",
    "DEU":"Europe","FRA":"Europe","GBR":"Europe","ITA":"Europe","ESP":"Europe",
    "ZAF":"Africa","NGA":"Africa","EGY":"Africa","ETH":"Africa",
    "IDN":"SE Asia","THA":"SE Asia","MYS":"SE Asia","VNM":"SE Asia",
    "AUS":"Oceania","NZL":"Oceania",
}
df_model = df_model.copy()
df_model["region"] = df_model["iso_code"].map(REGION_MAP)
hm = (df_model[df_model.region.notna()]
      .groupby(["region", "year"])["renewable_share"].mean()
      .unstack())
fig, ax = plt.subplots(figsize=(12, 4.5))
sns.heatmap(hm, cmap="YlOrRd", ax=ax, linewidths=0.3,
            cbar_kws={"label": "Mean Renewable Energy Share (%)", "shrink": 0.85})
ax.set_xlabel("Year"); ax.set_ylabel("Region"); ax.tick_params(axis="x", rotation=45)
plt.tight_layout(pad=1.5)
plt.savefig("figures/Figure7_regional_heatmap.png", dpi=300, bbox_inches="tight")
plt.close(); print("  Figure 7 saved")

# ── Figure 8: Correlation heatmap ─────────────────────────────────────────────
corr_df = pd.DataFrame(X_full, columns=[FEATURE_LABELS.get(f, f) for f in FEATURE_COLS])
corr_matrix = corr_df.corr().round(3)
fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, vmin=-1, vmax=1, ax=ax, linewidths=0.4,
            annot_kws={"size": 7})
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)
plt.tight_layout()
plt.savefig("figures/Figure8_correlation_heatmap.png", dpi=300, bbox_inches="tight")
plt.close(); print("  Figure 8 saved")

# ══════════════════════════════════════════════════════════════════════════════
# 10. SAVE ALL KEY NUMBERS
# ══════════════════════════════════════════════════════════════════════════════
india_2022 = df_model[(df_model.iso_code == "IND") & (df_model.year == 2022)]
world_2022 = df_model[df_model.year == 2022]["renewable_share"].median()

key_numbers = {
    "N_obs":          int(len(df_model)),
    "N_countries":    int(df_model.iso_code.nunique()),
    "year_range":     "2000–2022",
    "features_used":  FEATURE_COLS,
    "feature_removed":"low_carbon_share (VIF > 5e11, r=-1.000 with fossil_share)",
    "train_n_random": int(len(y_tr)),
    "test_n_random":  int(len(y_te)),
    "train_n_temporal":int(len(y_ttr)),
    "test_n_temporal": int(len(y_tte)),
    "shap_model":      shap_model_name,
    "performance": {
        row["Model"]: {
            "random_R2":   row["Random_R2"],
            "random_RMSE": row["Random_RMSE"],
            "random_MAE":  row["Random_MAE"],
            "cv_R2":       f"{row['CV_R2_mean']} ± {row['CV_R2_sd']}",
            "cv_RMSE":     f"{row['CV_RMSE_mean']} ± {row['CV_RMSE_sd']}",
            "temporal_R2": row["Temporal_R2"],
            "temporal_RMSE": row["Temporal_RMSE"],
        }
        for _, row in perf_df.iterrows()
    },
    "top5_SHAP": shap_df.head(5)[["Label", "Mean_SHAP"]].to_dict("records"),
    "india_2022_renewable": (
        round(float(india_2022.renewable_share.values[0]), 3)
        if len(india_2022) > 0 else None),
    "world_median_2022": round(float(world_2022), 3),
}

with open("results/key_numbers.json", "w") as f:
    json.dump(key_numbers, f, indent=2)
print("\n  Saved: results/key_numbers.json")

# ══════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)
print(f"\n  Observations:      {len(df_model):,}")
print(f"  Countries:         {df_model.iso_code.nunique()}")
print(f"  Features used:     {len(FEATURE_COLS)}")
print(f"  Feature removed:   low_carbon_share (VIF > 5×10¹¹)")
print(f"\n  ── Best Random Split ──")
for _, row in perf_df.iterrows():
    print(f"  {row['Model']:<8}  R²={row['Random_R2']:.4f}  "
          f"RMSE={row['Random_RMSE']:.4f}  MAE={row['Random_MAE']:.4f}")
print(f"\n  ── Temporal Validation (2019–2022) ──")
for _, row in perf_df.iterrows():
    print(f"  {row['Model']:<8}  R²={row['Temporal_R2']:.4f}  "
          f"RMSE={row['Temporal_RMSE']:.4f}")
print(f"\n  ── Top 5 SHAP Features ({shap_model_name}) ──")
for _, row in shap_df.head(5).iterrows():
    print(f"  {row['Label']:<38} {row['Mean_SHAP']:.4f}")
print(f"\n  Files in results/:")
for f in sorted(os.listdir("results")): print(f"    {f}")
print(f"\n  Figures in figures/:")
for f in sorted(os.listdir("figures")): print(f"    {f}")
print("\n  ✓ All results reproducible with seed=42")

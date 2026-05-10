# Kidney Disease Risk Analysis

A two-part statistical modelling project that combines clinical and water-quality data to identify the strongest risk factors for kidney disease and to compare three modelling approaches: linear logistic regression, polynomial logistic regression, and a cross-validated pruned classification tree. Includes Principal Component Analysis to map the latent structure of the predictor space.

**Author:** Ritika Bhagat — Master of Business Analytics, Western Sydney University
**Course context:** COMP 7006 Data Science (Q4 2025), Master of Business Analytics
**Stack:** R · `glm` · `tree` · `prcomp` · base graphics



## Dataset

`KidneyData.csv` - 500 patient records, 18 variables. Per the assignment brief, this is *simulated data generated to resemble real-world data for academic purposes* — not actual patient records. The structure mirrors a public-health study combining patient demographics, clinical markers, and water-quality measurements.

**Variables:**

- **Demographics:** Age, Gender, BMI
- **Clinical:** BloodPressure, BloodSugar, Cholesterol, SmokingStatus
- **Water-quality:** ElectricConductivity, pH, DissolvedOxygen, Turbidity, TotalDissolvedSolids, NitriteLevel, NitrateLevel, LeadConcentration, ArsenicConcentration
- **Environmental:** Humidity
- **Target:** KidneyDisease (0/1)

The dataset is split 70/30 into train/test with a fixed seed (123) for reproducibility.



## Part A — Logistic Regression (October 2025)

### What I did

1. **Cleaning:** converted categoricals to factors, dropped the non-predictive `PatientID` column, removed rows with missing values, split 70/30 train/test.
2. **Exploratory analysis:** histograms of key clinical variables, boxplots of clinical and water-quality variables grouped by disease status, categorical breakdowns by Gender and SmokingStatus, full numeric correlation matrix.
3. **Logistic regression:** fit a full model with all 17 predictors, then ran **eleven rounds of iterative manual term removal** using `drop1()` with chi-square tests, removing the least significant predictor at each step until every remaining term was statistically significant.

### Final model (Part A)

Six predictors retained:

| Predictor | Direction | Odds Ratio (95% CI) | Interpretation |
|---|---|---|---|
| BloodPressure | + | 1.036 (1.013 – 1.060) | Each additional unit of BP raises odds by ~3.6% |
| ElectricConductivity | − | 0.962 (0.949 – 0.975) | Higher EC is protective |
| pH | − | 0.447 (0.208 – 0.962) | More neutral/basic water reduces risk |
| DissolvedOxygen | − | 0.523 (0.336 – 0.816) | Each unit DO drops odds by ~48% |
| Turbidity | + | 36.21 (5.39 – 243.34) | Murkier water is the strongest risk amplifier |
| TotalDissolvedSolids | − | 0.967 (0.951 – 0.984) | Higher TDS slightly protective |

**Test-set performance:** **84% accuracy** on 150 hold-out observations (126 correct, 10 false negatives, 14 false positives). Null deviance 347.49 → Residual deviance 168.49; AIC 206.49.

---

## Part B — Polynomial regression, classification tree, and PCA (November 2025)

### 1. Polynomial logistic regression

Extended the Part A model with quadratic polynomial terms (`poly(., 2)`) for **ElectricConductivity**, **pH**, and **Turbidity** — the three variables whose box plots and partial-residual patterns suggested non-linearity.

- **Result:** residual deviance fell from **519 → 246**; AIC dropped to **272.19** vs **289.28** for the linear baseline. The quadratic term for ElectricConductivity is highly significant (p ≈ 6 × 10⁻⁶), confirming a real curved relationship.
- **Significant linear effects** retained from Part A: BloodPressure, TotalDissolvedSolids, DissolvedOxygen.

### 2. Classification tree (with cross-validated pruning)

Built a tree on the full feature set using the `tree` package — initial tree had **13 terminal nodes**, then `cv.tree()` cross-validation identified **4 nodes** as the optimal complexity. Pruned tree uses just three predictors: **ElectricConductivity**, **Turbidity**, **BloodPressure**.

The four terminal-node rules:

1. `EC < 319.8` → 96% diseased (high-risk)
2. `EC ≥ 319.8 & Turbidity < 1.005` → 83% non-diseased (low-risk)
3. `EC ≥ 319.8 & Turbidity ≥ 1.005 & BP < 140` → 92% non-diseased
4. `EC ≥ 319.8 & Turbidity ≥ 1.005 & BP ≥ 140` → 100% diseased (highest-risk subgroup)

Pruned-tree misclassification rate ≈ **4.8%**.

### 3. Principal Component Analysis

Standardised PCA over the numeric features:

- **PC1 (~12% of variance)** — dominated by water-quality variables (TotalDissolvedSolids, ElectricConductivity, Turbidity). Separates patients exposed to cleaner vs. more contaminated water environments.
- **PC2** — dominated by physiological variables (Age, BloodPressure, BMI, Cholesterol, BloodSugar). Separates older / higher-risk profiles from younger / healthier ones.

Variance is spread across many components — no single dominant pattern — which justifies keeping a multivariate model rather than reducing aggressively.

### Final model selected: **Polynomial Logistic Regression**

Best fit-vs-complexity trade-off (lowest AIC, lowest residual deviance), captures the genuinely non-linear water-quality relationships, and retains statistical interpretability via odds ratios.



## Repository structure

```
.
├── README.md
├── Part A.Rmd     # Cleaning, EDA, iterative logistic regression
└── PART B.Rmd     # Polynomial logistic, classification tree + pruning, PCA
```

## How to reproduce

```r
install.packages(c("tree"))   # the rest is base R
# Open each .Rmd in RStudio and Knit, or run chunks individually
# Place KidneyData.csv next to the .Rmd files (or update the read.csv path)
```

## Key takeaways

- **Turbidity is the single strongest amplifier of disease odds** in this sample — a clear environmental health signal worth investigating beyond this dataset.
- **Water-quality variables explain more variance than clinical variables** in PC1, reinforcing that environmental exposure deserves equal weight with clinical screening.
- **Different models tell complementary stories:** logistic gives effect sizes, the pruned tree gives field-deployable rules, PCA shows latent structure. Comparing all three is the right discipline.

## What I learned

- Iterative model selection using `drop1()` and chi-square tests — when to stop removing terms and when to stop trusting the next p-value.
- Diagnosing non-linearity from EDA + residuals and addressing it with `poly()` rather than throwing more predictors at the problem.
- Choosing tree size honestly via cross-validation rather than picking the most accurate but over-fit model.
- Communicating three different model outputs (coefficients, decision rules, principal-component loadings) in a single coherent narrative.

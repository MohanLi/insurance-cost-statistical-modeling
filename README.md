# Statistical Modeling of Medical Insurance Charges

A statistical-modeling study of what drives individual medical insurance costs,
working through OLS regression and its diagnostics into a **Gamma GLM with a log
link** (the right tool for skewed, strictly-positive cost data), stepwise variable
selection, smoker stratification, and a Generalized Additive Model comparison.
Built for the *Statistical Models* final project.

---

## Overview

The target, `charges`, is heavily right-skewed (skew ≈ 3.2), which makes ordinary
least squares a poor fit out of the box. The project treats this as a modeling
problem in its own right: diagnose the violations, then move to a distribution and
link function that match the data-generating process.

**Dataset** — the [Medical Cost Personal](https://www.kaggle.com/datasets/mirichoi0218/insurance)
dataset (1,338 individuals): `age`, `sex`, `bmi`, `children`, `smoker`, `region`,
and the response `charges`. A copy is bundled in `data/`.

## Approach

1. **EDA & OLS baseline** — fit OLS on `charges`, inspect residuals, QQ plots, and
   normality tests (Omnibus, Jarque–Bera). The diagnostics expose strong skew and
   non-normal residuals, motivating a different model family.
2. **Gamma GLM (log link)** — model `charges` with a Gamma family, appropriate for
   positive, right-skewed costs, with **forward / backward / both-direction stepwise
   selection** to choose predictors.
3. **Smoker stratification** — a separate Gamma GLM for smokers, since smoking is by
   far the dominant cost driver and interacts with the other variables.
4. **GAM / GAMLSS-style comparison** — flexible additive (Legendre-polynomial) models
   to capture non-linear effects of `age` and `bmi`.
5. **Model comparison** — held-out RMSE across the simple, hybrid, and additive models.

## Results

| Model                         | RMSE   | Notes                                  |
|-------------------------------|:------:|----------------------------------------|
| Simple linear regression      | 5,897  | baseline                               |
| **Hybrid Gamma-GLM model**    | **4,749** | best; Train Adjusted R² ≈ **0.84**  |
| Legendre GAMLSS-style (GAM)   | 5,074  | flexible non-linear terms              |

Key takeaways:

- A plain OLS on raw `charges` explains only ~43% of variance (Adj. R² ≈ 0.43) and
  badly violates normality assumptions — the diagnostics, not just the R², tell the story.
- Switching to a **Gamma GLM with a log link** plus stepwise selection and smoker
  stratification lifts the hybrid model to **Adjusted R² ≈ 0.84** and the lowest RMSE,
  a large improvement over the linear baseline.
- **Smoking** is the single most important predictor, followed by `age` and `bmi`;
  the smoker-stratified model captures interactions a single pooled model misses.

## Repository structure

```
.
├── notebooks/
│   └── insurance_charges_modeling.ipynb   # full analysis: OLS → GLM → GAM → comparison
├── data/
│   └── insurance.csv                      # Medical Cost Personal dataset (bundled)
├── docs/
│   ├── report.pdf                         # written report
│   └── slides.pptx                        # presentation
├── requirements.txt
├── .gitignore
└── LICENSE
```

## Getting started

> Developed on **Google Colab**. The notebook downloads the dataset via `kagglehub`,
> but a copy is also committed in `data/` so it runs without any Kaggle setup.

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Open `notebooks/insurance_charges_modeling.ipynb` and run top to bottom. To skip
   the Kaggle download, point the load step at the bundled file:
   ```python
   df = pd.read_csv("data/insurance.csv")
   ```

## Notes

- The detailed written analysis and figures live in `docs/report.pdf` and
  `docs/slides.pptx`; the notebook itself is code-focused.
- No credentials are stored in this repository.

## License

Released under the [MIT License](LICENSE).

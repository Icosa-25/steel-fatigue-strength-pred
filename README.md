# Steel Fatigue Strength Prediction

Predicting the fatigue strength (MPa) of steel from its chemical composition and heat-treatment route, with honest validation, calibrated uncertainty ranges and an out-of-domain warning.

**Live demo:** https://steel-fatigue-strength.streamlit.app/  |  **Notebook:** [notebooks/fatigue_strength.ipynb](notebooks/fatigue_strength.ipynb)  |  **Data:** [data/fatigue_data.csv](data/fatigue_data.csv)

![App screenshot](figures/app_screenshot.png)

> Learning project. Not for real design decisions.

## Why this project

Fatigue tests take weeks and real money, and the original study this project builds on notes that fatigue is reported to account for over 90% of mechanical failures of structural components. A model that predicts fatigue strength from composition and processing can help screen candidate steels before physical testing. The goal here was not only a good score, but an honest answer to "when can this model be trusted?"

## Data

NIMS (MatNavi) steel fatigue dataset as preprocessed by Agrawal et al. (2014): 437 samples, 25 inputs, target = rotating-bending fatigue strength at 10^7 cycles, room temperature (225 to 1190 MPa). The samples are 371 carbon and low-alloy steels, 48 carburising steels and 18 spring steels, covering several heats of each grade under different processing conditions.

- 9 composition features: C, Si, Mn, P, S, Ni, Cr, Cu, Mo
- 12 processing features: normalising, through-hardening, carburising, quenching and tempering temperatures, times and cooling rates
- 4 further features: RedRatio (reduction ratio), dA, dB, dC (inclusion area proportions)

In this copy of the data, a processing step that did not take place has time = 0 and temperature = 30 (room temperature), so 30 is treated as a "step not performed" code, not a real temperature. The original authors also note that temperature and time are treated as independent variables although they only make sense together.

The CSV is included at [`data/fatigue_data.csv`](data/fatigue_data.csv) for reproducibility (437 rows, 27 columns including a row-number column that is dropped in the analysis because it leaks the target). It is a cleaned copy, obtained from Kaggle (labelled [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) there), of the preprocessed NIMS MatNavi data that the authors published as Additional file 1 of their open-access paper (CC BY 2.0). All credit belongs to NIMS and the authors.

**Original study:** Agrawal, A., Deshpande, P.D., Cecen, A., Basavarsu, G.P., Choudhary, A.N. and Kalidindi, S.R. (2014). Exploration of data science techniques to predict fatigue strength of steel from composition and processing parameters. *Integrating Materials and Manufacturing Innovation*, 3, 90-108. https://doi.org/10.1186/2193-9772-3-8

## Approach

1. **Data audit.** No missing values or duplicates. An ordered row-ID column (`Sl. No.`) leaked the target and was removed.
2. **Two regimes.** Carburised steels (48 rows) average about 1004 MPa; the rest (389 rows) about 497 MPa. The high values are real physics, so they were kept.
3. **Models.** Linear, Ridge, Lasso, KNN, Decision Tree, Random Forest and a neural network (MLP).
4. **Validation.** Shuffled 5-fold CV, plus grouped CV that holds out whole process routes (and, separately, whole compositions). Hyperparameters tuned with nested CV.
5. **Uncertainty.** Ensemble of 8 neural networks, 90% prediction ranges from a conformal correction.
6. **Novelty check.** Nearest-neighbour distance in scaled feature space flags inputs far from the training data.

## Results

### Regression, shuffled 5-fold CV

| Model | R² | RMSE (MPa) |
|---|---|---|
| Linear | 0.964 ± 0.012 | 34.5 |
| Ridge | 0.965 | 34.2 |
| Lasso | 0.965 | 34.0 |
| KNN (k=5, scaled) | 0.927 | 49.4 |
| Random Forest | 0.977 ± 0.006 | 27.3 |
| Neural network (untuned, 5 seeds) | about 0.977 | 27.4 ± 1.45 |

After nested-CV tuning: Random Forest RMSE 26.1 MPa; neural network RMSE 24.1 MPa (single seed, so treat the gap to Random Forest as suggestive, not proven).

The deployed model is an ensemble of 8 neural networks. On out-of-fold predictions its 3-network version reached 22.5 MPa RMSE, but its settings were chosen outside the nested search, so the nested 24.1 MPa is the more honest estimate.

### Comparison with the original study

| Model | R² | RMSE (MPa) |
|---|---|---|
| Paper: linear regression (leave-one-out CV) | 0.963 | 35.7 |
| Paper: neural network (leave-one-out CV) | 0.972 | 31.1 |
| Paper: best model, multivariate polynomial regression (leave-one-out CV) | 0.980 | 26.4 |
| This project: linear (shuffled 5-fold) | 0.964 | 34.5 |
| This project: Random Forest (shuffled 5-fold) | 0.977 | 27.3 |
| This project: tuned neural network (nested 5-fold) | n/a | 24.1 |

The numbers are close, but the validation schemes and preprocessing differ, so this is not a like-for-like contest. The original study used random leave-one-out CV; this project adds route-grouped splits, which are much stricter (next section).

### Does it generalise to a new process route?

Grouped CV (whole process routes held out):

| Model | R² |
|---|---|
| Linear | 0.748 |
| Random Forest | 0.681 |
| Neural network | seed-dependent: worst fold ranged from -1.11 to 0.44 over 10 seeds |

Four of five folds scored 0.95 to 0.98. One fold failed: a single route (untempered plain steel, 11 rows) that never appears in training was predicted about 640 MPa too high. No model, feature set or seed fixed it, because the information is not in the training data.

New compositions are much easier than new processes: Random Forest RMSE rose only from 27.3 to 31.0 MPa when whole compositions were held out.

### Uncertainty

- 90% prediction range covers 90.4% of steels overall (89.5% ordinary steels, 97.9% carburised, n=48).
- Calibrated with cross-validation on the same data and random splits, so it does not cover unseen process routes.
- The novelty check separated the failing route (distance 8.4) from typical routes (about 0.3).

### Classification variant (High = fatigue strength above 600 MPa)

85 of 437 steels are "High" (19.5%). A model that always says "Low" scores 0.805 accuracy, so accuracy alone is misleading here.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Random Forest | 0.963 | 1.00 | 0.81 | 0.90 |
| Logistic regression | 0.959 | 1.00 | 0.79 | 0.88 |
| KNN | 0.947 | 0.98 | 0.74 | 0.85 |
| Naive Bayes | 0.920 | 0.86 | 0.71 | 0.77 |
| Rule: "carburised" | 0.915 | 1.00 | 0.57 | 0.72 |

Precision matters most: calling a weak steel "High" is the dangerous error. Random Forest found 69 of 85 high-strength steels against 48 for the one-line rule. These numbers use random stratified folds, so they are optimistic for new processes.

## Key findings

- Random CV overstated performance: R² 0.98 under shuffled folds against 0.68 to 0.75 when whole process routes were held out.
- Without shuffling, ordered data gave R² as low as -8.
- Strength is driven mainly by whether the steel was carburised. The correlation ranking (Tt, CT and DT on top) agrees with the original paper, which also notes that tempering temperature ranks high only because it separates the grades.
- Correlated features made linear coefficients flip sign; Lasso dropped 6 of 26 features at no cost in score.
- Permutation importance ranked Cr first, yet dropping Cr barely changed RMSE: other features carry the same information.
- A neural network's apparent robustness on an unseen route was a seed artefact.

## Limitations

- 437 samples and 42 process routes; the model cannot be trusted on routes outside them.
- RedRatio, dA, dB and dC are set to typical values in the app unless a real steel is chosen.
- The 90% range and the novelty thresholds (2 and 5) are provisional and were calibrated with random splits.
- Preset steels in the app come from the training data, so matching them is not a test.
- Spring steels are only 18 rows and carburising steels 48, so accuracy differs by steel type (as the original authors also observed).
- The notebook was run on Kaggle; to run it locally, point `pd.read_csv` to `data/fatigue_data.csv`.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Repository structure

```
app.py                      Streamlit app
fatigue_model.joblib        trained ensemble, ranges, routes and presets
requirements.txt            pinned versions (scikit-learn 1.6.1)
data/fatigue_data.csv       NIMS steel fatigue dataset
notebooks/                  full analysis with outputs
figures/                    plots used in this README
```

## Acknowledgements

Dataset: NIMS (Japan), preprocessed and published by Agrawal et al. (2014). Built as a learning project in machine learning for materials engineering.

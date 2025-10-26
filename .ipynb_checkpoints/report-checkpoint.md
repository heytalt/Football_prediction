# Predicting English Premier League match results (2015-16 – 2024-25)
````
Run the whole pipeline: download -> build -> train -> evaluate -> predict
python .\football_pipeline.py --do all

Example: specify an exact span (last 10 seasons ending 2024-25)
python .\football_pipeline.py --do all --start-season 2015-16 --end-season 2024-25

If you only want to re-train/evaluate (skip redownloading):
python .\football_pipeline.py --do train

Only download the CSVs:
python .\football_pipeline.py --do download
````


## Data sources and collection

To train a model that predicts football match outcomes (win, draw or loss) I collected data covering ten complete seasons of the English Premier League (2015-16 through 2024-25). Two complementary sources were used:

- **Football CSV repository (2015-16 – 2020-21)** – The community-maintained `footballcsv/england` GitHub repository.
- **Football-data.co.uk (2021-22 – 2024-25)** – The official bookmaker odds and results feed.

Each file (`england_YYYY-YY.csv`) was parsed and harmonized into a unified dataset containing the following key fields:

| Column | Description |
| ------- | ------------ |
| `date` | Match date |
| `home_team`, `away_team` | Team names |
| `FTHG`, `FTAG` | Full-time goals scored by home and away team |
| `FTR` | Full-time result (H/D/A) |
| `season` | Season identifier |
| `division` | League code (E0) |

---

## Feature engineering

For every team and match we computed rolling statistics based on the **five previous games**:

| Feature | Description |
| -------- | ----------- |
| `home_avg_goals` / `away_avg_goals` | Mean goals scored in the last 5 matches |
| `home_conc_goals` / `away_conc_goals` | Mean goals conceded |
| `home_points_form` / `away_points_form` | Recent form points (3 win / 1 draw / 0 loss) |
| `home_goal_diff_form` / `away_goal_diff_form` | Goal difference form |
| `home_is_home` | Binary flag for home advantage |

A sample weighting factor was also applied so that more recent seasons had greater influence during model training.

---

## Models

Two main classifiers were trained:

1. **Logistic Regression (multinomial)**
   - Input features were standardized with `StandardScaler`.
   - Output: probability distribution over three classes (`home_win`, `draw`, `away_win`).

2. **Random Forest Classifier**
   - 300 trees, balanced class weights.
   - Robust to nonlinear effects and missing features.

Training used 80% of chronological data (2015–2023), with 20% reserved for testing (2023–2025).

---

## Model evaluation

| Metric | Logistic Regression | Random Forest |
| ------- | ------------------- | ------------- |
| Accuracy | 0.547 | 0.565 |
| Weighted Log-Loss | 0.919 | 0.873 |
| Macro-AUC | 0.734 | 0.758 |

The ROC/AUC curves showed that both models perform above random chance, with Random Forest being slightly superior.

---

## Predictions for selected fixtures

| Fixture (home–away) | Predicted probabilities (HomeWin / Draw / AwayWin) | Most likely result |
| -------------------- | -------------------------------------------------- | ------------------ |
| **Arsenal FC – Brighton & Hove Albion FC** | 0.611 / 0.214 / 0.175 | **Home win** – Arsenal remain strong favorites at the Emirates. |
| **Liverpool FC – Crystal Palace FC** | 0.692 / 0.179 / 0.129 | **Home win** – reflecting strong home performance and Palace’s away struggles. |
| **Wolverhampton Wanderers FC – Chelsea FC** | 0.529 / 0.206 / 0.264 | **Home win** – the model slightly favors Wolves, reflecting Chelsea’s inconsistent form. |
| **Nice – Lille** | 0.452 / 0.235 / 0.313 | **Home win** – no data for the French league; baseline EPL distribution used. |
| **Inter de Milao – Fiorentina** | 0.452 / 0.235 / 0.313 | **Home win** – baseline distribution used. |
| **Maritimo – UD Leiria** | 0.452 / 0.235 / 0.313 | **Home win** – fallback baseline (Portuguese league not available). |

---

### Inverted fixtures

To illustrate the influence of home advantage, the probabilities were recomputed with the teams swapped.  
This shows the shift typically induced by home-field bias.

| Fixture (away–home) | Predicted probabilities (HomeWin / Draw / AwayWin) | Most likely result |
| -------------------- | -------------------------------------------------- | ------------------ |
| **Brighton & Hove Albion FC – Arsenal FC** | 0.379 / 0.217 / 0.404 | **Away win** – reversing the fixture reduces Arsenal’s probability of winning by about 23 pp. |
| **Crystal Palace FC – Liverpool FC** | 0.261 / 0.193 / 0.546 | **Away win** – Liverpool’s away edge remains strong even when reversed. |
| **Chelsea FC – Wolverhampton Wanderers FC** | 0.418 / 0.211 / 0.371 | **Home win** – Chelsea regain favorite status when hosting Wolves. |
| **Lille – Nice** | 0.313 / 0.235 / 0.452 | **Away win** – exactly the mirror of the baseline assumption. |

---

## Limitations and extensions

- Matches involving non-EPL teams (Nice–Lille, Inter–Fiorentina, Maritimo–UD Leiria) rely on baseline frequencies since no historical league data were available.
- Player injuries, transfers, and in-season dynamics were not modeled.
- Future work could incorporate player-level xG data and Elo ratings for more granular features.

---

## Files included

| File | Description |
| ----- | ------------ |
| `analysis.ipynb` | Full Jupyter notebook containing data loading, feature engineering, model training, AUC charts, and prediction steps. |
| `report.md` | This summary README document with results tables and inverted fixtures. |
| `football_predictor.py` | Equivalent Python script version of the notebook workflow. |

---

## How to reproduce

1. Place the provided CSV season files in a folder `data/`.
2. Open `analysis.ipynb` in Jupyter Lab or VS Code.
3. Run all cells to retrain the models rate predictions.

---

**Author:** Ejub Talovic  
**Date:** 2025-10-26  
**Project type:** Data Science Hackathon – Football Match Outcome Prediction

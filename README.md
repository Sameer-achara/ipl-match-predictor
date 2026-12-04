# 🏏 IPL Win Predictor

A Streamlit app that predicts live win probabilities for both teams during an IPL run chase. It uses a Logistic Regression pipeline trained on ball-by-ball data from IPL 2008–2017, and it also includes an analytics tab.

## 🚀 Live Demo

👉 **[Open the App](https://e-commer-vgld6cebn4e86qkldvtrqq.streamlit.app/)**

## Overview

During a second-innings chase, the result depends on runs needed, balls remaining, the venue and the two teams. This project combines match-level and ball-by-ball IPL data in MySQL, engineers match-state features for every delivery, and trains a classifier that outputs the win probability of the batting and bowling sides.

## Key Features & Workflow

**Data Pipeline** (`train.ipynb`)
- Loaded `matches.csv` (636 matches, 2008–2017) and `deliveries.csv` (150,460 deliveries)
- Inserted both tables into a **MySQL** database with SQLAlchemy and joined them with a SQL query

**Feature Engineering**
- `target_runs` = first-innings total + 1
- Kept only second-innings deliveries
- Computed `current_score` (cumulative runs), `runs_left` and `balls_left` (out of 120)
- Target `result` = 1 if the batting team won the match, else 0

**Modeling**
- Features: `batting_team`, `bowling_team`, `city`, `venue`, `runs_left`, `balls_left`, `target_runs`
- `ColumnTransformer`: OneHotEncoder on the categorical features and MinMaxScaler on the numeric ones
- `LogisticRegression` pipeline, 80/20 split. **Test accuracy: 80.5%**
- Saved as `model.pkl`

**Streamlit App** (`engine.py`)
- **🔍 Prediction Model tab:** select the teams, city and venue, then enter the target, current score, overs completed and wickets fallen. The app converts overs to balls left and shows both teams' win probabilities.
- **📊 Graphical Analysis tab:** matches won by each team, matches per city, toss decisions, toss winner vs match winner, matches per season, top 10 Player of the Match winners, and season-wise team wins

## Tech Stack

- **Language:** Python
- **Data:** Pandas, NumPy, MySQL, SQLAlchemy (mysql-connector)
- **ML:** scikit-learn (Pipeline, ColumnTransformer, OneHotEncoder, MinMaxScaler, LogisticRegression)
- **Visualization:** Matplotlib (notebook), Streamlit native charts (app)
- **Deployment UI:** Streamlit
- **Serialization:** Pickle

## Project Structure

```
ipl-match-predictor/
└── IPL_MATCH_PREDICTION/
    ├── matches.csv         # Match-level data (636 matches, 2008–2017)
    ├── deliveries.csv      # Ball-by-ball data (150,460 rows)
    ├── train.ipynb         # MySQL ingestion, feature engineering, training
    ├── model.pkl           # Trained Logistic Regression pipeline
    ├── engine.py           # Streamlit app
    ├── ipl.jpg             # Page icon
    └── requirements.txt
```

## How to Run Locally

```bash
git clone https://github.com/Sameer-achara/ipl-match-predictor.git
cd ipl-match-predictor/IPL_MATCH_PREDICTION
pip install -r requirements.txt
streamlit run engine.py
```

> Re-running `train.ipynb` requires a local MySQL server, plus `sqlalchemy`, `mysql-connector-python` and `matplotlib`. Update the CSV paths and the connection string in the notebook before running it.

## Author

**Sameer Achara**
GitHub: https://github.com/Sameer-achara | LinkedIn: https://www.linkedin.com/in/sameer-achara-9a894b3ba

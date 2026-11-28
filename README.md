# 🚦 Road Safety Intelligence

An interactive dashboard that explores road accident data and predicts whether an accident is likely to be **Severe** (Serious or Fatal) or **Slight**, using a CatBoost machine learning model.

**🔗 Live app:** https://road-safety-intelligence-97.streamlit.app/

> The app may be asleep if nobody has visited recently. If you see a "wake up" button or a loading screen, click it and wait a few seconds.

---

## Features

The app has six pages, chosen from the sidebar:

| Page | What it shows |
|---|---|
| **Overview** | Key numbers, severity distribution, accidents by day of week and month, with sidebar filters |
| **Time Analysis** | How accidents and severity change by hour, day and month |
| **Road Analysis** | Road type, speed limit, junction details and urban/rural patterns |
| **Environmental Analysis** | Weather, lighting and road surface conditions, and their severity rates |
| **Severity Prediction** | Enter accident conditions and get a predicted severity with a probability |
| **Model Performance** | Accuracy, precision, recall, confusion matrix and feature importance |

## Screenshots

### Overview
![Overview](screenshots/01-overview.png)

![Severity distribution and accidents by day of week](screenshots/02-severity-and-days.png)

### Time Analysis
![Accidents by hour of day](screenshots/03-time-analysis.png)

### Road Analysis
![Accidents by junction type](screenshots/04-road-analysis.png)

### Environmental Analysis
![Accidents and severe rate by lighting conditions](screenshots/05-environmental-analysis.png)

### Severity Prediction
![Prediction inputs](screenshots/06-prediction-inputs.png)

![Prediction result](screenshots/07-prediction-result.png)

### Model Performance
![Confusion matrix](screenshots/08-confusion-matrix.png)

---

## Dataset

- About **308,000** UK road accident records covering **2021 and 2022**
- Each record has the date and time, road and junction details, speed limit, weather, lighting, road surface, and vehicle type
- Severity is recorded as Slight, Serious or Fatal

## Model

- **Algorithm:** CatBoost classifier
- **Target:** `Severe` (Serious + Fatal combined) vs `Slight`
- **12 input features:** day of week, month, hour, junction control, junction detail, light conditions, road surface conditions, road type, speed limit, urban/rural area, weather conditions, vehicle type
- Casualty counts are deliberately **not** used as inputs, because they would leak the outcome into the prediction

### Results (held-out test set, about 61,600 accidents)

| Metric | Value |
|---|---|
| Accuracy | 64.5% |
| Severe precision | 20.3% |
| Severe recall | 49.4% |

Severe accidents make up only about 14.5% of the data, so the model's severe precision is roughly **1.4× better than guessing at random**. It is better than chance at flagging risky conditions, but it is **not accurate enough to predict individual accidents**. Treat the predictions as a risk indicator for exploration, not as a safety decision tool.

## Tech stack

Python · Streamlit · pandas · Plotly · CatBoost

## Run locally

```bash
git clone https://github.com/sujitfarkade2006-creator/road-safety-intelligence.git
cd road-safety-intelligence

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

python -m pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501.

## Project structure

```
road-safety-intelligence/
├── app.py                  # Streamlit app (all pages)
├── utils/
│   ├── __init__.py
│   └── data_loader.py      # Loads data, model and config
├── catboost_model.cbm      # Trained model
├── config.json             # Features, target and threshold
├── road_safety_data.csv    # Accident dataset
├── requirements.txt        # Pinned dependencies
└── .gitignore
```

## Possible improvements

- Tune the decision threshold or use class weights to improve severe recall and precision
- Add ROC-AUC and PR-AUC to the Model Performance page
- Add a map of accident hotspots using latitude and longitude
- Convert the CSV to Parquet for faster loading

## Author

Built by YOUR NAME (replace this line).

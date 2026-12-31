# REST Countries Project

Data Engineering Project

## Team Members
- Yahia Fawwaz - 20250581
- Feras Yaghi - 20250578
- Joud Himo - 20250400

## About the Project
**Milestone 1:** We collected data from the REST Countries API, checked for
missing values, duplicates and outliers, cleaned the data and made 5 charts.
We have 254 rows and 26 columns after cleaning.

**Milestone 2:** We created 5 new features, answered 3 analytical questions,
trained a baseline model that predicts population and built an interactive
dashboard.

## How to Run

Install the libraries:

```
pip install pandas requests matplotlib scikit-learn streamlit plotly
```

### Milestone 1
Save your API key in api_key.txt and run:

```
python src/extract.py
python src/profiling.py
python src/clean.py
python src/visualize.py
```

### Milestone 2
The cleaned data is already in the repository, so no API key is needed.
Run these in order:

```
python src/features.py
python src/analysis.py
python src/model.py
python -m streamlit run src/dashboard.py
```

On Windows, use `py` if `python` is not found.

## Data Cleaning
- Checked for duplicates.
- Handled missing values.
- Kept countries with missing ISO codes and flagged them.
- Kept countries with zero population.
- Used IQR to flag outliers without removing them.

## New Features
- `is_island`: the country has no land borders
- `distance_from_equator`: latitude without the minus sign
- `size_category`: Small, Medium or Large by population
- `languages_per_million`: languages divided by population in millions
- `shares_currency`: another country or territory uses the same currency

## Results
- Island countries have much smaller populations than countries with land borders.
- Asia and Africa have the highest share of large countries.
- Area and population are strongly related (correlation 0.88 on log values).
- The linear regression model has an R squared of 0.81 on the testing data (log population).

## Folders
- `data`: raw, cleaned and feature datasets, and model predictions
- `src`: all Python scripts and the dashboard
- `reports`: PDF reports, results and charts
- `ai-logs`: AI usage disclosure for each milestone

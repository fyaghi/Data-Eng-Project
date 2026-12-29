import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict

df = pd.read_csv("data/features/countries_features.csv",
                 keep_default_na=False, na_values=[""])

# Sovereign countries only
countries = df[df["sovereign"] == True].copy()

# Inputs. We do not use density, size_category or languages_per_million
# because they are calculated from population (data leakage)
inputs = ["log_area", "distance_from_equator", "is_island", "shares_currency"]

X = countries[inputs].astype(float)
y = countries["log_population"]

# 5-fold cross-validation: every country is predicted by a model
# that did not see it during training
folds = KFold(n_splits=5, shuffle=True, random_state=42)

# Baseline: always predict the average
baseline = cross_val_predict(DummyRegressor(), X, y, cv=folds)

# Our model: linear regression
predicted = cross_val_predict(LinearRegression(), X, y, cv=folds)

results = "Countries used: " + str(len(countries))
results += "\n\nBaseline (always the average)"
results += "\nR squared: " + str(round(r2_score(y, baseline), 3))
results += "\nMean absolute error (log10): " + str(round(mean_absolute_error(y, baseline), 3))
results += "\n\nLinear regression"
results += "\nR squared: " + str(round(r2_score(y, predicted), 3))
results += "\nMean absolute error (log10): " + str(round(mean_absolute_error(y, predicted), 3))

# Train on all countries to see the effect of each input
model = LinearRegression()
model.fit(X, y)

results += "\n\nCoefficients"
for name, value in zip(inputs, model.coef_):
    results += "\n" + name + ": " + str(round(value, 4))

# Save predictions for the dashboard
countries["predicted_population"] = (10 ** predicted).round()
countries["times_off"] = 10 ** (y - predicted).abs()

columns = ["name_common", "cca3", "region", "population",
           "predicted_population", "times_off"]
countries[columns].to_csv("data/features/predictions.csv", index=False)

results += "\n\nMedian times off: " + str(round(countries["times_off"].median(), 2))

print(results)

print("\nLargest errors:")
print(countries.sort_values("times_off", ascending=False)[columns].head(8))
print("\nJordan:")
print(countries[countries["name_common"] == "Jordan"][columns])

with open("reports/model_results.txt", "w", encoding="utf-8") as f:
    f.write(results)

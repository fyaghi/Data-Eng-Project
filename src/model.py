import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/features/countries_features.csv",
                 keep_default_na=False, na_values=[""])

# Sovereign countries only
countries = df[df["sovereign"] == True].copy()

# Step 1: separate the features from the target
# We do not use density, size_category or languages_per_million because
# they are calculated from population and would give the model the answer
inputs = ["log_area", "distance_from_equator", "is_island", "shares_currency"]

X = countries[inputs].astype(float)
y = countries["log_population"]

# Step 2: split into 80% training data and 20% testing data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                    random_state=1)

# Step 3: train a multiple linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 4: evaluate the model on the test data, which it did not see
# R squared: 1 is perfect, 0 is no better than predicting the average
results = "Training countries: " + str(len(X_train))
results += "\nTesting countries: " + str(len(X_test))
results += "\n\nR squared (training): " + str(round(model.score(X_train, y_train), 3))
results += "\nR squared (testing): " + str(round(model.score(X_test, y_test), 3))

# Step 5: predict every country and save the results for the dashboard
# 10 ** changes the log value back to a normal population
predicted = model.predict(X)

countries["predicted_population"] = (10 ** predicted).round()
countries["times_off"] = 10 ** (y - predicted).abs()

countries["data_split"] = "Training"
countries.loc[X_test.index, "data_split"] = "Testing"

test = countries[countries["data_split"] == "Testing"]
results += "\nMedian times off (testing): " + str(round(test["times_off"].median(), 2))

results += "\n\nCoefficients"
for name, value in zip(inputs, model.coef_):
    results += "\n" + name + ": " + str(round(value, 4))

columns = ["name_common", "cca3", "region", "population",
           "predicted_population", "times_off", "data_split"]
countries[columns].to_csv("data/features/predictions.csv", index=False)

print(results)

print("\nLargest errors in the testing data:")
print(test.sort_values("times_off", ascending=False)[columns].head())
print("\nJordan:")
print(countries[countries["name_common"] == "Jordan"][columns])

with open("reports/model_results.txt", "w", encoding="utf-8") as f:
    f.write(results)

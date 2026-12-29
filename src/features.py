import pandas as pd
import numpy as np

df = pd.read_csv("data/clean/countries_clean.csv",
                 keep_default_na=False, na_values=[""])

# Feature 1: is_island
# True when the country has no land borders
df["is_island"] = df["n_borders"] == 0

# Feature 2: distance_from_equator
# Latitude without the minus sign (0 = equator, 90 = pole)
df["distance_from_equator"] = df["lat"].abs()

# Feature 3: size_category
# Small: under 1 million, Medium: 1 to 10 million, Large: 10 million or more
df["size_category"] = pd.cut(df["population"],
                             bins=[0, 1000000, 10000000, np.inf],
                             labels=["Small", "Medium", "Large"],
                             right=False)

# Places with zero population become missing here,
# because we cannot divide by zero or take the log of zero
population = df["population"].where(df["population"] > 0)

# Feature 4: languages_per_million
df["languages_per_million"] = df["n_languages"] / (population / 1000000)

# Feature 5: shares_currency
# True when at least one other country or territory uses the same currency
currency_lists = df["currency_codes"].str.split("; ")
currency_counts = currency_lists.explode().value_counts()

shares = []

for currencies in currency_lists:
    shared = False
    for code in currencies:
        if code != "Not listed" and currency_counts[code] > 1:
            shared = True
    shares.append(shared)

df["shares_currency"] = shares

# Helper columns for the model (not counted as new features)
df["log_population"] = np.log10(population)
df["log_area"] = np.log10(df["area_km2"])

df.to_csv("data/features/countries_features.csv", index=False)

new_columns = ["is_island", "distance_from_equator", "size_category",
               "languages_per_million", "shares_currency",
               "log_population", "log_area"]

print(df.shape)
print(df[["name_common"] + new_columns].head())
print("\nMissing values:")
print(df[new_columns].isnull().sum())
print("\nSize categories:")
print(df["size_category"].value_counts())

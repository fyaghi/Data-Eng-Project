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

# Feature 4: languages_per_million
# Places with zero population stay missing, because we cannot divide by zero
df.loc[df["population"] > 0, "languages_per_million"] = df["n_languages"] / (df["population"] / 1000000)

# Feature 5: shares_currency
# True when at least one other country or territory uses the same currency
# Step 1: collect the currency codes of all countries in one list
all_codes = []

for codes in df["currency_codes"]:
    for code in codes.split("; "):
        all_codes.append(code)

# Step 2: count how many times each currency appears
currency_counts = pd.Series(all_codes).value_counts()

# Step 3: check if any currency of the country appears more than once
shares = []

for codes in df["currency_codes"]:
    shared = False
    for code in codes.split("; "):
        if code != "Not listed" and currency_counts[code] > 1:
            shared = True
    shares.append(shared)

df["shares_currency"] = shares

# Helper columns for the model (not counted as new features)
# Population and area are positively skewed, so we use their log values
# We cannot take the log of zero, so zero populations stay missing
has_people = df["population"] > 0
df.loc[has_people, "log_population"] = np.log10(df.loc[has_people, "population"])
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

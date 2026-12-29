import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

df = pd.read_csv("data/features/countries_features.csv",
                 keep_default_na=False, na_values=[""])

# We use sovereign countries only, so small territories
# (for example Guam or Bermuda) do not affect the results
countries = df[df["sovereign"] == True]

results = "Sovereign countries used: " + str(len(countries))


# Question 1: Do islands have smaller populations
# than countries with land borders?
islands = countries[countries["is_island"] == True]["population"]
bordered = countries[countries["is_island"] == False]["population"]

# Mann-Whitney test compares two groups and works with skewed data
test = stats.mannwhitneyu(islands, bordered)

results += "\n\nQuestion 1: Island vs bordered countries"
results += "\nNumber of islands: " + str(len(islands))
results += "\nNumber of bordered countries: " + str(len(bordered))
results += "\nMedian island population: " + str(islands.median())
results += "\nMedian bordered population: " + str(bordered.median())
results += "\nMann-Whitney p-value: " + format(test.pvalue, ".2e")

plt.figure()
plt.boxplot([islands, bordered])
plt.xticks([1, 2], ["Island", "Has land borders"])
plt.yscale("log")
plt.title("Population of Island and Bordered Countries")
plt.ylabel("Population (log scale)")
plt.tight_layout()
plt.savefig("reports/figures/q1_islands_population.png")
plt.close()


# Question 2: Which regions have the most small,
# medium and large countries?
sizes = ["Small", "Medium", "Large"]

counts = pd.crosstab(countries["region"], countries["size_category"])[sizes]
percent = pd.crosstab(countries["region"], countries["size_category"],
                      normalize="index")[sizes] * 100

results += "\n\nQuestion 2: Country sizes by region"
results += "\nCounts:\n" + str(counts)
results += "\nPercentages:\n" + str(percent.round(1))

counts.plot(kind="bar", stacked=True)
plt.title("Country Size Categories by Region")
plt.xlabel("Region")
plt.ylabel("Number of countries")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("reports/figures/q2_sizes_by_region.png")
plt.close()


# Question 3: How strongly is area related to population?
# We use the log columns because the original values are very skewed
r, p = stats.pearsonr(countries["log_area"], countries["log_population"])

results += "\n\nQuestion 3: Area and population"
results += "\nCorrelation (log values): " + str(round(r, 3))
results += "\nR squared: " + str(round(r ** 2, 3))
results += "\np-value: " + format(p, ".2e")

plt.figure()
plt.scatter(countries["area_km2"], countries["population"])
plt.xscale("log")
plt.yscale("log")
plt.title("Area vs Population (log scales)")
plt.xlabel("Area (km2)")
plt.ylabel("Population")
plt.tight_layout()
plt.savefig("reports/figures/q3_area_population.png")
plt.close()

print(results)

with open("reports/analysis_results.txt", "w", encoding="utf-8") as f:
    f.write(results)

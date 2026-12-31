import pandas as pd
import matplotlib.pyplot as plt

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

# We compare medians because population is skewed
# and the median is robust to outliers
results += "\n\nQuestion 1: Island vs bordered countries"
results += "\nNumber of islands: " + str(len(islands))
results += "\nNumber of bordered countries: " + str(len(bordered))
results += "\nMedian island population: " + str(islands.median())
results += "\nMedian bordered population: " + str(bordered.median())
results += "\nIsland Q1 and Q3: " + str(islands.quantile(0.25)) + " and " + str(islands.quantile(0.75))
results += "\nBordered Q1 and Q3: " + str(bordered.quantile(0.25)) + " and " + str(bordered.quantile(0.75))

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

regions = sorted(countries["region"].unique())

counts = pd.DataFrame(index=regions)

for size in sizes:
    group = countries[countries["size_category"] == size]
    counts[size] = group.groupby("region")["name_common"].count()

counts = counts.fillna(0).astype(int)

# Percentage of each size inside its region
percent = pd.DataFrame(index=regions)

for size in sizes:
    percent[size] = counts[size] / counts.sum(axis=1) * 100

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
r = countries["log_area"].corr(countries["log_population"])

results += "\n\nQuestion 3: Area and population"
results += "\nCorrelation (log values): " + str(round(r, 3))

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

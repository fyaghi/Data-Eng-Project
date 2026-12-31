import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/features/countries_features.csv",
                 keep_default_na=False, na_values=[""])


countries = df[df["sovereign"] == True]

results = "Sovereign countries used: " + str(len(countries))

islands = countries[countries["is_island"] == True]["population"]
bordered = countries[countries["is_island"] == False]["population"]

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

sizes = ["Small", "Medium", "Large"]

regions = sorted(countries["region"].unique())

counts = pd.DataFrame(index=regions)

for size in sizes:
    group = countries[countries["size_category"] == size]
    counts[size] = group.groupby("region")["name_common"].count()

counts = counts.fillna(0).astype(int)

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

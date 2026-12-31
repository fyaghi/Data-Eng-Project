import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import r2_score

st.set_page_config(page_title="Countries Dashboard", layout="wide")

# Load the data
df = pd.read_csv("data/features/countries_features.csv",
                 keep_default_na=False, na_values=[""])
predictions = pd.read_csv("data/features/predictions.csv",
                          keep_default_na=False, na_values=[""])

# Same order and same colors in every chart
sizes = ["Small", "Medium", "Large"]
regions = sorted(df["region"].unique())
region_colors = dict(zip(regions, px.colors.qualitative.Safe))
size_colors = {"Small": "#9ecae1", "Medium": "#4292c6", "Large": "#084594"}

df["border_type"] = df["is_island"].map({True: "Island",
                                         False: "Has land borders"})

st.title("REST Countries Dashboard")
st.write("Data Engineering Project - Milestone 2")

# Filters in the sidebar
st.sidebar.header("Filters")
chosen_regions = st.sidebar.multiselect("Region", regions, default=regions)
chosen_sizes = st.sidebar.multiselect("Size category", sizes, default=sizes)
sovereign_only = st.sidebar.checkbox("Sovereign countries only", value=True)

data = df[df["region"].isin(chosen_regions) &
          df["size_category"].isin(chosen_sizes)]

if sovereign_only:
    data = data[data["sovereign"] == True]

if len(data) == 0:
    st.warning("No countries match these filters.")
    st.stop()

# Summary numbers
col1, col2, col3 = st.columns(3)
col1.metric("Countries", len(data))
col2.metric("Total population", format(data["population"].sum() / 1e9, ".2f") + " B")
col3.metric("Islands", int(data["is_island"].sum()))

tab1, tab2, tab3 = st.tabs(["Map and table", "Findings", "Model"])


with tab1:
    # Name of each option and the column it shows
    options = {
        "Population": "population",
        "Area (km2)": "area_km2",
        "Population density": "density",
        "Number of languages": "n_languages",
        "Distance from equator": "distance_from_equator"
    }

    choice = st.selectbox("Color the map by", list(options.keys()))
    column = options[choice]

    # Countries without an ISO code cannot be drawn on the map
    map_data = data[data["cca3"].notnull()].copy()

    # Very skewed columns are colored on a log scale
    if column in ["population", "area_km2", "density"]:
        map_data = map_data[map_data[column] > 0]
        map_data["color"] = np.log10(map_data[column])
        color_title = "log10"
    else:
        map_data["color"] = map_data[column]
        color_title = ""

    fig = px.choropleth(map_data, locations="cca3", color="color",
                        hover_name="name_common",
                        hover_data={column: ":,.0f", "region": True,
                                    "color": False, "cca3": False},
                        color_continuous_scale="Blues",
                        labels={"color": color_title, column: choice},
                        title=choice + " by country")
    fig.update_layout(height=550)
    st.plotly_chart(fig)

    st.subheader("Country table")
    search = st.text_input("Search for a country")

    table = data
    if search:
        table = data[data["name_common"].str.contains(search, case=False,
                                                      regex=False)]

    st.dataframe(table[["name_common", "region", "population", "area_km2",
                        "is_island", "distance_from_equator", "size_category",
                        "languages_per_million", "shares_currency"]],
                 hide_index=True)


with tab2:
    st.write("These charts change with the filters. The results in our "
             "report use all sovereign countries.")

    # Zero cannot be drawn on a log scale
    chart_data = data[data["population"] > 0]

    st.subheader("1. Do islands have smaller populations?")
    fig = px.box(chart_data, x="border_type", y="population", log_y=True,
                 points="all", hover_name="name_common",
                 category_orders={"border_type": ["Island", "Has land borders"]},
                 labels={"border_type": "", "population": "Population (log scale)"})
    st.plotly_chart(fig)

    medians = chart_data.groupby("border_type")["population"].median()
    for name in medians.index:
        st.write("Median population, " + name + ": " + format(medians[name], ",.0f"))

    st.subheader("2. Which regions have the most small, medium and large countries?")
    counts = data.groupby(["region", "size_category"]).size().reset_index(name="countries")
    fig = px.bar(counts, x="region", y="countries", color="size_category",
                 category_orders={"size_category": sizes},
                 color_discrete_map=size_colors,
                 labels={"region": "Region", "countries": "Number of countries",
                         "size_category": "Size"})
    st.plotly_chart(fig)

    st.subheader("3. How strongly is area related to population?")
    fig = px.scatter(chart_data, x="area_km2", y="population", color="region",
                     log_x=True, log_y=True, hover_name="name_common",
                     color_discrete_map=region_colors,
                     labels={"area_km2": "Area in km2 (log scale)",
                             "population": "Population (log scale)",
                             "region": "Region"})
    st.plotly_chart(fig)

    if len(chart_data) > 2:
        r = chart_data["log_area"].corr(chart_data["log_population"])
        st.write("Correlation (log values): " + format(r, ".2f"))


with tab3:
    st.write("A multiple linear regression predicts population from area, "
             "distance from the equator, being an island and sharing a currency. "
             "We trained it on 80% of the sovereign countries and tested it on "
             "the other 20%. The filters do not change this page.")

    # Evaluate on the testing countries only, which the model did not see
    test = predictions[predictions["data_split"] == "Testing"]
    r2 = r2_score(np.log10(test["population"]),
                  np.log10(test["predicted_population"]))

    col1, col2, col3 = st.columns(3)
    col1.metric("Testing countries", len(test))
    col2.metric("R squared (log scale)", format(r2, ".2f"))
    col3.metric("Typical error", format(test["times_off"].median(), ".1f") + " times")

    st.subheader("Actual and predicted population (testing countries)")
    fig = px.scatter(test, x="population", y="predicted_population",
                     color="region", log_x=True, log_y=True,
                     hover_name="name_common",
                     color_discrete_map=region_colors,
                     labels={"population": "Actual population (log scale)",
                             "predicted_population": "Predicted population (log scale)",
                             "region": "Region"})

    # Points on this line are perfect predictions
    low = test[["population", "predicted_population"]].min().min()
    high = test[["population", "predicted_population"]].max().max()
    fig.add_shape(type="line", x0=low, y0=low, x1=high, y1=high,
                  line=dict(color="gray", dash="dash"))
    st.plotly_chart(fig)
    st.caption("Points on the dashed line are perfect predictions.")

    st.subheader("Check one country")
    names = sorted(predictions["name_common"])
    country = st.selectbox("Country", names, index=names.index("Jordan"))
    row = predictions[predictions["name_common"] == country].iloc[0]

    st.write("This country was in the " + row["data_split"].lower() + " data.")

    col1, col2, col3 = st.columns(3)
    col1.metric("Actual population", format(row["population"], ",.0f"))
    col2.metric("Predicted population", format(row["predicted_population"], ",.0f"))
    col3.metric("Times off", format(row["times_off"], ".1f"))

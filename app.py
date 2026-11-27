import streamlit as st
import pandas as pd
import plotly.express as px

from utils.data_loader import load_data, load_model, load_config

st.set_page_config(
    page_title="Road Safety Intelligence",
    page_icon="🚦",
    layout="wide"
)

# Load project resources
df = load_data()
model = load_model()
config = load_config()

# Sidebar
st.sidebar.title("🚦 Road Safety Intelligence")
st.sidebar.caption("UK Road Accident Analytics")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Time Analysis",
        "Road Analysis",
        "Environmental Analysis",
        "Severity Prediction",
        "Model Performance"
    ]
)
# Sidebar Filters
st.sidebar.divider()
st.sidebar.subheader("Data Filters")

# Year Filter
year_options = sorted(df["Year"].dropna().unique().tolist())

selected_years = st.sidebar.multiselect(
    "Select Year",
    options=year_options,
    default=year_options
)

# Month Filter
month_order = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
]

month_options = [
    month for month in month_order
    if month in df["Month"].dropna().unique()
]

selected_months = st.sidebar.multiselect(
    "Select Month",
    options=month_options,
    default=month_options
)

# Severity Filter
severity_options = sorted(
    df["Accident_Severity"].dropna().unique().tolist()
)

selected_severity = st.sidebar.multiselect(
    "Accident Severity",
    options=severity_options,
    default=severity_options
)

# Area Filter
area_options = sorted(
    df["Urban_or_Rural_Area"].dropna().unique().tolist()
)

selected_areas = st.sidebar.multiselect(
    "Urban / Rural",
    options=area_options,
    default=area_options
)

# Apply Filters
filtered_df = df[
    (df["Year"].isin(selected_years)) &
    (df["Month"].isin(selected_months)) &
    (df["Accident_Severity"].isin(selected_severity)) &
    (df["Urban_or_Rural_Area"].isin(selected_areas))
].copy()

# Header
st.title("🚦 Road Safety Intelligence")
st.caption("UK Road Accident Analysis | Machine Learning Dashboard")

st.divider()

if page == "Overview":

    st.header("Accident Overview")

    # Use filtered dataset
    overview_df = filtered_df

    if overview_df.empty:
        st.warning("No records match the selected filters. Please change your filters.")

    else:
        # Calculate KPIs
        total = len(overview_df)
        fatal = (overview_df["Accident_Severity"] == "Fatal").sum()
        serious = (overview_df["Accident_Severity"] == "Serious").sum()
        slight = (overview_df["Accident_Severity"] == "Slight").sum()

        # KPI Cards
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            with st.container(border=True):
                st.metric("Total Accidents", f"{total:,}")

        with col2:
            with st.container(border=True):
                st.metric("Slight Accidents", f"{slight:,}")

        with col3:
            with st.container(border=True):
                st.metric("Serious Accidents", f"{serious:,}")

        with col4:
            with st.container(border=True):
                st.metric("Fatal Accidents", f"{fatal:,}")

        st.caption(
            "Note: the prediction model groups Serious and Fatal accidents "
            "together as **Severe**."
        )

        st.divider()

        # Dataset Summary
        st.subheader("Dataset Summary")

        col1, col2, col3 = st.columns(3)

        with col1:
            with st.container(border=True):
                st.caption("Dataset")
                st.markdown("**UK Road Accidents**")

        with col2:
            with st.container(border=True):
                st.metric("Filtered Records", f"{total:,}")

        with col3:
            with st.container(border=True):
                st.metric("Model Features", len(config["features"]))

       
# Severity Distribution and Day Analysis
        left, right = st.columns(2)

        with left:
            st.subheader("Accident Severity Distribution")

            severity_df = pd.DataFrame({
                "Severity": ["Slight", "Serious", "Fatal"],
                "Count": [slight, serious, fatal]
            })

            # Remove categories with zero records
            severity_df = severity_df[severity_df["Count"] > 0]

            fig = px.pie(
                severity_df,
                names="Severity",
                values="Count",
                hole=0.45,
                color_discrete_sequence=["#64B5F6", "#FFB3B3", "#EF5350"]
            )

            fig.update_layout(
                showlegend=True
            )

            st.plotly_chart(fig, width="stretch")

        with right:
            st.subheader("Accidents by Day of Week")

            day_order = [
                "Monday", "Tuesday", "Wednesday",
                "Thursday", "Friday", "Saturday", "Sunday"
            ]

            day_df = (
                overview_df["Day_of_Week"]
                .value_counts()
                .reindex(day_order, fill_value=0)
                .reset_index()
            )

            day_df.columns = ["Day", "Accidents"]

            fig = px.bar(
                day_df,
                x="Day",
                y="Accidents",
                color_discrete_sequence=["#64B5F6"]
            )

            fig.update_layout(
                showlegend=False,
                xaxis_title="Day",
                yaxis_title="Number of Accidents"
            )

            st.plotly_chart(fig, width="stretch")

        st.divider()

        # Monthly Accident Trend
        st.subheader("Monthly Accident Trend")

        month_df = (
            overview_df["Month"]
            .value_counts()
            .reindex(month_order, fill_value=0)
            .reset_index()
        )

        month_df.columns = ["Month", "Accidents"]

        fig = px.line(
            month_df,
            x="Month",
            y="Accidents",
            markers=True
        )

        st.plotly_chart(fig, width="stretch")


elif page == "Time Analysis":

    st.header("Time-Based Accident Analysis")

    # Use filtered dataset
    time_df = filtered_df.copy()

    if time_df.empty:
        st.warning("No records match the selected filters.")

    else:
        # Accidents by hour
        st.subheader("Accidents by Hour of Day")

        hourly_df = (
            time_df["Hour"]
            .value_counts()
            .sort_index()
            .reindex(range(24), fill_value=0)
            .reset_index()
        )

        hourly_df.columns = ["Hour", "Accidents"]

        fig = px.bar(
            hourly_df,
            x="Hour",
            y="Accidents",
            title="Accident Frequency Across 24 Hours",
            color_discrete_sequence=["#64B5F6"]
        )

        fig.update_layout(
            showlegend=False,
            xaxis_title="Hour (0–23)",
            yaxis_title="Number of Accidents"
        )

        st.plotly_chart(fig, width="stretch")

        st.divider()

        # Severe accident rate by hour
        st.subheader("Severe Accident Rate by Hour")

        # Apply year, month and area filters,
        # but do NOT apply the severity filter.
        severity_rate_df = df[
            (df["Year"].isin(selected_years)) &
            (df["Month"].isin(selected_months)) &
            (df["Urban_or_Rural_Area"].isin(selected_areas))
        ].copy()

        severity_rate_df["Severe_Flag"] = (
            severity_rate_df["Accident_Severity"]
            .isin(["Serious", "Fatal"])
            .astype(int)
        )

        hourly_severity = (
            severity_rate_df.groupby("Hour")["Severe_Flag"]
            .mean()
        .mul(100)
        .reindex(range(24))
        .reset_index()
        )

        hourly_severity.columns = ["Hour", "Severe Rate (%)"]

        fig = px.line(
            hourly_severity,
            x="Hour",
            y="Severe Rate (%)",
            markers=True,
            title="Percentage of Serious and Fatal Accidents"
        )

        fig.update_layout(
            xaxis_title="Hour (0–23)",
            yaxis_title="Severe Accident Rate (%)"
        )

        st.plotly_chart(fig, width="stretch")


elif page == "Road Analysis":

    st.header("Road and Location Analysis")

    road_data = filtered_df.copy()

    # Separate data for severity-rate calculations.
    # Exclude severity filter to avoid biased rates.
    severity_data = df[
        (df["Year"].isin(selected_years)) &
        (df["Month"].isin(selected_months)) &
        (df["Urban_or_Rural_Area"].isin(selected_areas))
    ].copy()

    if road_data.empty:
        st.warning("No records match the selected filters.")

    else:
        severity_data["Severe_Flag"] = (
            severity_data["Accident_Severity"]
            .isin(["Serious", "Fatal"])
            .astype(int)
        )

        # 1. Urban vs Rural
        st.subheader("Accidents: Urban vs Rural")

        area_df = (
            road_data["Urban_or_Rural_Area"]
            .value_counts()
            .reset_index()
        )

        area_df.columns = ["Area", "Accidents"]

        col1, col2 = st.columns(2)

        with col1:
            fig = px.pie(
                area_df,
                names="Area",
                values="Accidents",
                hole=0.4,
                title="Accident Distribution by Area"
            )
            st.plotly_chart(fig, width="stretch")

        with col2:
            area_severity = (
                severity_data.groupby("Urban_or_Rural_Area")["Severe_Flag"]
                .mean()
                .mul(100)
                .reset_index()
            )

            area_severity.columns = ["Area", "Severe Rate (%)"]

            fig = px.bar(
                area_severity,
                x="Area",
                y="Severe Rate (%)",
                title="Severe Accident Rate by Area",
                color_discrete_sequence=["#64B5F6"]
            )

            st.plotly_chart(fig, width="stretch")

        st.divider()

        # 2. Road Type
        st.subheader("Accidents by Road Type")

        road_df = (
            road_data["Road_Type"]
            .value_counts()
            .reset_index()
        )

        road_df.columns = ["Road Type", "Accidents"]

        fig = px.bar(
            road_df,
            x="Road Type",
            y="Accidents",
            title="Accident Distribution Across Road Types",
            color="Accidents"
        )

        st.plotly_chart(fig, width="stretch")

        st.divider()

        # 3. Speed Limit
        st.subheader("Severe Accident Rate by Speed Limit")

        speed_df = (
            severity_data.groupby("Speed_limit")["Severe_Flag"]
            .mean()
            .mul(100)
            .reset_index()
        )

        speed_df.columns = ["Speed Limit", "Severe Rate (%)"]

        fig = px.bar(
            speed_df,
            x="Speed Limit",
            y="Severe Rate (%)",
            title="Severity Rate Across Speed Limits",
            color_discrete_sequence=["#64B5F6"]
        )

        st.plotly_chart(fig, width="stretch")


        st.divider()

        # 4. Junction Analysis
        st.subheader("Accidents by Junction Type")

        junction_df = (
            road_data["Junction_Detail"]
            .value_counts()
            .reset_index()
        )

        junction_df.columns = ["Junction Type", "Accidents"]

        fig = px.bar(
            junction_df,
            x="Junction Type",
            y="Accidents",
            title="Accident Distribution by Junction Type",
            color_discrete_sequence=["#64B5F6"]
        )

        fig.update_layout(
            xaxis_title="Junction Type",
            yaxis_title="Number of Accidents",
            xaxis_tickangle=-30,
            showlegend=False
        )

        st.plotly_chart(fig, width="stretch")

        # Junction Control
        st.subheader("Accidents by Junction Control")

        control_df = (
            road_data["Junction_Control"]
            .value_counts()
            .reset_index()
        )

        control_df.columns = ["Junction Control", "Accidents"]

        fig = px.bar(
            control_df,
            x="Junction Control",
            y="Accidents",
            title="Accidents Across Junction Control Types",
            color_discrete_sequence=["#64B5F6"]
        )

        fig.update_layout(
            xaxis_tickangle=-30,
            showlegend=False
        )

        st.plotly_chart(fig, width="stretch")

        st.caption(
            "These are observational associations. "
            "They do not establish that road type, area, "
            "or speed limit caused an accident."
        )





elif page == "Environmental Analysis":

    st.header("Environmental Accident Analysis")

    # ==========================================
    # DATA FILTERING
    # ==========================================

    # Frequency analysis: apply all sidebar filters
    env_df = filtered_df.copy()

    # Severity analysis: ignore severity filter
    env_rate_df = df[
        (df["Year"].isin(selected_years)) &
        (df["Month"].isin(selected_months)) &
        (df["Urban_or_Rural_Area"].isin(selected_areas))
    ].copy()

    if env_df.empty or env_rate_df.empty:

        st.warning(
            "No records available for the selected filters. "
            "Please change your sidebar filters."
        )

    else:

        # Create severe accident flag
        env_rate_df["Severe_Flag"] = (
            env_rate_df["Accident_Severity"]
            .isin(["Serious", "Fatal"])
            .astype(int)
        )

        chart_color = "#64B5F6"

        # ==========================================
        # 1. LIGHTING CONDITIONS
        # ==========================================

        st.subheader("Accidents by Lighting Conditions")

        col1, col2 = st.columns(2)

        # Accident frequency
        with col1:

            light_counts = (
                env_df["Light_Conditions"]
                .dropna()
                .value_counts()
                .reset_index()
            )

            light_counts.columns = [
                "Lighting", "Accidents"
            ]

            fig = px.bar(
                light_counts,
                x="Lighting",
                y="Accidents",
                title="Accident Frequency by Lighting",
                color_discrete_sequence=[chart_color]
            )

            fig.update_layout(
                showlegend=False,
                xaxis_title="Lighting Condition",
                yaxis_title="Number of Accidents",
                xaxis_tickangle=-30
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

        # Severe accident rate
        with col2:

            light_severity = (
                env_rate_df
                .groupby("Light_Conditions")["Severe_Flag"]
                .mean()
                .mul(100)
                .reset_index()
            )

            light_severity.columns = [
                "Lighting", "Severe Rate (%)"
            ]

            fig = px.bar(
                light_severity,
                x="Lighting",
                y="Severe Rate (%)",
                title="Severe Accident Rate by Lighting",
                color_discrete_sequence=[chart_color]
            )

            fig.update_layout(
                showlegend=False,
                xaxis_title="Lighting Condition",
                yaxis_title="Severe Accident Rate (%)",
                xaxis_tickangle=-30
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

        st.divider()

        # ==========================================
        # 2. WEATHER CONDITIONS
        # ==========================================

        st.subheader("Accidents by Weather Conditions")

        col1, col2 = st.columns(2)

        # Accident frequency
        with col1:

            weather_counts = (
                env_df["Weather_Conditions"]
                .dropna()
                .value_counts()
                .reset_index()
            )

            weather_counts.columns = [
                "Weather", "Accidents"
            ]

            fig = px.bar(
                weather_counts,
                x="Weather",
                y="Accidents",
                title="Accident Frequency by Weather",
                color_discrete_sequence=[chart_color]
            )

            fig.update_layout(
                showlegend=False,
                xaxis_title="Weather Condition",
                yaxis_title="Number of Accidents",
                xaxis_tickangle=-30
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

        # Severe accident rate
        with col2:

            weather_severity = (
                env_rate_df
                .groupby("Weather_Conditions")["Severe_Flag"]
                .mean()
                .mul(100)
                .reset_index()
            )

            weather_severity.columns = [
                "Weather", "Severe Rate (%)"
            ]

            fig = px.bar(
                weather_severity,
                x="Weather",
                y="Severe Rate (%)",
                title="Severe Accident Rate by Weather",
                color_discrete_sequence=[chart_color]
            )

            fig.update_layout(
                showlegend=False,
                xaxis_title="Weather Condition",
                yaxis_title="Severe Accident Rate (%)",
                xaxis_tickangle=-30
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

        st.divider()

        # ==========================================
        # 3. ROAD SURFACE CONDITIONS
        # ==========================================

        st.subheader("Accidents by Road Surface Conditions")

        col1, col2 = st.columns(2)

        # Accident frequency
        with col1:

            surface_counts = (
                env_df["Road_Surface_Conditions"]
                .dropna()
                .value_counts()
                .reset_index()
            )

            surface_counts.columns = [
                "Road Surface", "Accidents"
            ]

            fig = px.bar(
                surface_counts,
                x="Road Surface",
                y="Accidents",
                title="Accident Frequency by Road Surface",
                color_discrete_sequence=[chart_color]
            )

            fig.update_layout(
                showlegend=False,
                xaxis_title="Road Surface Condition",
                yaxis_title="Number of Accidents",
                xaxis_tickangle=-30
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

        # Severe accident rate
        with col2:

            surface_severity = (
                env_rate_df
                .groupby("Road_Surface_Conditions")["Severe_Flag"]
                .mean()
                .mul(100)
                .reset_index()
            )

            surface_severity.columns = [
                "Road Surface", "Severe Rate (%)"
            ]

            fig = px.bar(
                surface_severity,
                x="Road Surface",
                y="Severe Rate (%)",
                title="Severe Accident Rate by Road Surface",
                color_discrete_sequence=[chart_color]
            )

            fig.update_layout(
                showlegend=False,
                xaxis_title="Road Surface Condition",
                yaxis_title="Severe Accident Rate (%)",
                xaxis_tickangle=-30
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

        st.divider()

        # ==========================================
        # ENVIRONMENTAL ANALYSIS INSIGHTS
        # ==========================================

        st.subheader("Environmental Analysis Insights")

        st.markdown("""
        - Lighting conditions can be examined in relation to
          accident frequency and severity.
        - Weather conditions may show different accident patterns
          across recorded categories.
        - Road surface conditions provide additional context
          for understanding accident severity.

        **Note:** These results represent observational
        associations in the dataset. They do not establish
        causation or prove that an environmental condition
        directly caused an accident.
        """)



elif page == "Severity Prediction":

    st.header("Accident Severity Prediction")

    st.write(
        "Enter the recorded circumstances of an accident "
        "to estimate whether its outcome is likely to be Severe or Slight."
    )

    st.info(
        "Severe = Serious or Fatal accident. Slight = all other recorded accidents."
    )

    st.warning(
        "This model classifies accident severity. "
        "It does not predict whether an accident will occur."
    )

    # Input form
    with st.form("prediction_form"):

        st.subheader("1. Time Information")

        col1, col2 = st.columns(2)

        with col1:
            day = st.selectbox(
                "Day of Week",
                ["Monday", "Tuesday", "Wednesday", "Thursday",
                 "Friday", "Saturday", "Sunday"]
            )

            month = st.selectbox(
                "Month",
                ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                 "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            )

        with col2:
            hour = st.slider("Hour of Day", 0, 23, 12)

            speed = st.selectbox(
                "Speed Limit (mph)",
                [10, 20, 30, 40, 50, 60, 70]
            )

        st.divider()

        st.subheader("2. Road Information")

        col1, col2 = st.columns(2)

        with col1:
            junction_control = st.selectbox(
                "Junction Control",
                [
                    "Authorised person",
                    "Auto traffic signal",
                    "Data missing or out of range",
                    "Give way or uncontrolled",
                    "Not at junction or within 20 metres",
                    "Stop sign"
                ]
            )

            junction_detail = st.selectbox(
                "Junction Detail",
                [
                    "Crossroads",
                    "Mini-roundabout",
                    "More than 4 arms (not roundabout)",
                    "Not at junction or within 20 metres",
                    "Other junction",
                    "Private drive or entrance",
                    "Roundabout",
                    "Slip road",
                    "T or staggered junction"
                ]
            )

        with col2:
            road_type = st.selectbox(
                "Road Type",
                [
                    "Dual carriageway",
                    "One way street",
                    "Roundabout",
                    "Single carriageway",
                    "Slip road"
                ]
            )

            area = st.selectbox(
                "Area Type",
                ["Urban", "Rural"]
            )

        st.divider()

        st.subheader("3. Environmental Conditions")

        col1, col2 = st.columns(2)

        with col1:
            lighting = st.selectbox(
                "Light Conditions",
                [
                    "Darkness - lighting unknown",
                    "Darkness - lights lit",
                    "Darkness - lights unlit",
                    "Darkness - no lighting",
                    "Daylight"
                ]
            )

            surface = st.selectbox(
                "Road Surface",
                [
                    "Dry",
                    "Flood over 3cm. deep",
                    "Frost or ice",
                    "Snow",
                    "Wet or damp"
                ]
            )

        with col2:
            weather = st.selectbox(
                "Weather Conditions",
                [
                    "Fine + high winds",
                    "Fine no high winds",
                    "Fog or mist",
                    "Other",
                    "Raining + high winds",
                    "Raining no high winds",
                    "Snowing + high winds",
                    "Snowing no high winds"
                ]
            )

            vehicle = st.selectbox(
                "Vehicle Type",
                [
                    "Agricultural vehicle",
                    "Bus or coach (17 or more pass seats)",
                    "Car",
                    "Goods 7.5 tonnes mgw and over",
                    "Goods over 3.5t. and under 7.5t",
                    "Minibus (8 - 16 passenger seats)",
                    "Motorcycle 125cc and under",
                    "Motorcycle 50cc and under",
                    "Motorcycle over 125cc and up to 500cc",
                    "Motorcycle over 500cc",
                    "Other vehicle",
                    "Pedal cycle",
                    "Ridden horse",
                    "Taxi/Private hire car",
                    "Van / Goods 3.5 tonnes mgw or under"
                ]
            )

        submitted = st.form_submit_button(
            "Predict Accident Severity",
            width="stretch"
        )

    # Prediction
    if submitted:

        input_data = pd.DataFrame([{
            "Day_of_Week": day,
            "Month": month,
            "Hour": hour,
            "Junction_Control": junction_control,
            "Junction_Detail": junction_detail,
            "Light_Conditions": lighting,
            "Road_Surface_Conditions": surface,
            "Road_Type": road_type,
            "Speed_limit": speed,
            "Urban_or_Rural_Area": area,
            "Weather_Conditions": weather,
            "Vehicle_Type": vehicle
        }])

        # Maintain exact training feature order
        input_data = input_data[config["features"]]

        try:
            probabilities = model.predict_proba(input_data)

            severe_index = list(model.classes_).index(config["positive_class"])
            severe_probability = probabilities[0][severe_index]

            threshold = config["threshold"]

            st.divider()
            st.subheader("Prediction Result")

            if severe_probability >= threshold:

                st.error("Predicted Outcome: Severe")

            else:

                st.success("Predicted Outcome: Slight")

            st.metric(
                "Estimated Severe Class Probability",
                f"{severe_probability * 100:.2f}%"
            )

            st.progress(float(severe_probability))

            st.caption(
                f"Classification threshold: {threshold:.2f} "
                f"({threshold * 100:.0f}%)"
            )

            st.info(
                "This is a model estimate based on historical data, "
                "not a guarantee or a real-time safety assessment."
            )

        except Exception as e:
            st.error("Prediction failed.")
            st.exception(e)

elif page == "Model Performance":

    st.header("CatBoost Model Performance")

    st.write(
        "Evaluation results on the held-out test dataset "
        "using a classification threshold of 0.50."
    )

    # Confusion matrix from the final test evaluation
    cm = [
        [4415, 4524],
        [17314, 35342]
    ]

    # Calculate metrics directly from confusion matrix
    severe_tp = cm[0][0]
    severe_fn = cm[0][1]
    severe_fp = cm[1][0]
    severe_tn = cm[1][1]

    accuracy = (
        severe_tp + severe_tn
    ) / sum(sum(row) for row in cm)

    severe_precision = severe_tp / (severe_tp + severe_fp)
    severe_recall = severe_tp / (severe_tp + severe_fn)

    severe_f1 = (
        2 * severe_precision * severe_recall
        / (severe_precision + severe_recall)
    )

    # KPI cards
    st.subheader("Overall Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
    col2.metric("Severe Precision", f"{severe_precision * 100:.2f}%")
    col3.metric("Severe Recall", f"{severe_recall * 100:.2f}%")
    col4.metric("Severe F1 Score", f"{severe_f1:.3f}")

    severe_prevalence = (severe_tp + severe_fn) / sum(sum(row) for row in cm)

    st.caption(
        f"Baseline for context: {severe_prevalence * 100:.1f}% of test accidents are Severe, "
        f"so guessing 'Severe' at random would give about {severe_prevalence * 100:.1f}% precision. "
        f"The model's precision is {severe_precision / severe_prevalence:.1f}x that baseline."
    )

    st.divider()

    # Confusion matrix
    st.subheader("Confusion Matrix")

    fig = px.imshow(
        cm,
        x=["Predicted Severe", "Predicted Slight"],
        y=["Actual Severe", "Actual Slight"],
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="auto",
        title="CatBoost Test Confusion Matrix"
    )

    st.plotly_chart(fig, width="stretch")

    st.divider()

    # Class-wise performance
    st.subheader("Class-wise Performance")

    slight_precision = cm[1][1] / (cm[0][1] + cm[1][1])
    slight_recall = cm[1][1] / (cm[1][0] + cm[1][1])

    slight_f1 = (
        2 * slight_precision * slight_recall
        / (slight_precision + slight_recall)
    )

    performance_df = pd.DataFrame({
        "Class": ["Severe", "Slight"],
        "Precision": [severe_precision, slight_precision],
        "Recall": [severe_recall, slight_recall],
        "F1 Score": [severe_f1, slight_f1]
    })

    fig = px.bar(
        performance_df,
        x="Class",
        y=["Precision", "Recall", "F1 Score"],
        barmode="group",
        title="Class-wise Evaluation Metrics",
        range_y=[0, 1]
    )

    st.plotly_chart(fig, width="stretch")

    st.divider()

    # Interpretation

    # Feature importance
    st.divider()

    st.subheader("Feature Importance")

    importance_values = model.get_feature_importance()

    importance_df = pd.DataFrame({
        "Feature": model.feature_names_,
        "Importance": importance_values
    }).sort_values(
        by="Importance",
        ascending=True
    )

    fig = px.bar(
        importance_df,
        x="Importance",
        y="Feature",
        orientation="h",
        title="CatBoost Feature Importance",
        labels={
            "Importance": "Importance Score",
            "Feature": "Input Feature"
        }
    )

    st.plotly_chart(fig, width="stretch")

    st.caption(
        "Feature importance indicates how much features contribute "
        "to the model's predictions. It does not establish causation."
    )

    st.subheader("Performance Interpretation")

    st.markdown("""
    **What the results indicate:**

    - The model identifies approximately 49% of actual severe accidents.
    - Severe-class precision is approximately 20%.
    - A substantial number of slight accidents are incorrectly classified as severe.
    - Overall accuracy alone does not adequately represent performance
      because the dataset is imbalanced.

    **Confusion matrix interpretation:**

    - True Severe: 4,415
    - Missed Severe: 4,524
    - False Severe Alarms: 17,314
    - Correct Slight: 35,342
    """)

    st.warning(
        "The model is a portfolio-level experimental classifier, "
        "not a validated road-safety decision system."
    )





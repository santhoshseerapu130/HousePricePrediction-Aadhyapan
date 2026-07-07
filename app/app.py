import streamlit as st
import pandas as pd
import numpy as np
import joblib
import datetime
import os

st.set_page_config(
    page_title="Smart Real Estate Analytics", 
    page_icon=":house:", 
    layout="wide"
)



from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "notebook" / "model"

model = joblib.load(MODEL_DIR / "random_forest.pkl")
feature_columns = joblib.load(MODEL_DIR / "feature_columns.pkl")
importance = pd.read_csv(MODEL_DIR / "feature_importance.csv")

print(importance.head())
print(importance.columns)

DATA_PATH = BASE_DIR / "Dataset" / "train.csv"

data = pd.read_csv(DATA_PATH)


print("BASE_DIR:", BASE_DIR)
print("MODEL_DIR:", MODEL_DIR)
print("Exists:", (MODEL_DIR / "random_forest.pkl").exists())

st.title("🏠 Smart Real Estate Investment Analytics")

st.markdown(
"""
Predict Indian house prices using Machine Learning.

**Best Model:** Random Forest

**R² Score:** 91.75%
"""
)

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go to",
    [
        "Dashboard",
        "Prediction",
        "History",
        "Model Performance",
        "About"
    ]
    
)

st.sidebar.markdown("---")

st.sidebar.info(
"""
Developed By

Santhosh

Computer Science and Engineering

Data Science  Project for Aadhyapan
"""
)

st.markdown("---")

st.caption(
"© 2026 Smart Real Estate Investment Analytics | Data Science Minor Project"
)


if page == "Dashboard":

    st.title("🏠 Smart Real Estate Investment Analytics")

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Best Model",
            "Random Forest"
        )

    with col2:
        st.metric(
            "R² Score",
            "91.75%"
        )

    with col3:
        st.metric(
            "Dataset Size",
            "29,050 Houses"
        )

    


    dashboard_df = data.copy()

    dashboard_df["City"] = dashboard_df["ADDRESS"].str.split(",").str[-1]

    city_price = (
        dashboard_df
        .groupby("City")["TARGET(PRICE_IN_LACS)"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )
    import matplotlib.pyplot as plt

    city_price_df = city_price.reset_index()

    st.subheader("🏙 Average House Price by City")

    st.bar_chart(
        city_price_df.set_index("City")
    )

    

    import matplotlib.pyplot as plt

    st.subheader("⭐ Feature Importance")

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    st.bar_chart(
        importance.set_index("Feature")
    )

    st.subheader("📍 Area vs House Price")

    fig, ax = plt.subplots(figsize=(8,5))

    ax.scatter(
        data["SQUARE_FT"],
        data["TARGET(PRICE_IN_LACS)"],
        alpha=0.3
    )

    ax.set_xlabel("Square Feet")

    ax.set_ylabel("Price (Lakhs)")

    st.pyplot(fig)

    import seaborn as sns

    st.subheader("🔥 Correlation Heatmap")

    numeric = data.select_dtypes(include=["number"])

    corr = numeric.corr()

    fig, ax = plt.subplots(figsize=(10,8))

    sns.heatmap(
        corr,
        cmap="coolwarm",
        ax=ax
    )

    st.pyplot(fig)



    

    st.subheader("📈 House Price Distribution")

    fig, ax = plt.subplots(figsize=(8,4))

    ax.hist(
        data["TARGET(PRICE_IN_LACS)"],
        bins=30
    )

    ax.set_xlabel("Price (Lakhs)")
    ax.set_ylabel("Number of Houses")

    st.pyplot(fig)

    st.subheader("📋 Dataset Overview")

    st.dataframe(data.describe())

    st.markdown("---")

    st.subheader("📌 Project Overview")

    st.write("""
This project predicts Indian house prices using Machine Learning.

The application compares multiple regression models and uses the
Random Forest model for final prediction.

The system also provides investment recommendations,
feature importance analysis,
and prediction history.
""")
    
elif page == "Prediction":

    st.title("🏠 House Price Prediction")

    col1, col2 = st.columns(2)

    with col1: 
        posted_by = st.selectbox(
            "Posted By",
            ["Builder","Dealer","Owner"]
        )

        under_construction = st.selectbox(
            "Under Construction",
            [0,1]
        )

        rera = st.selectbox(
            "RERA Approved",
            [0,1]
        )

        resale = st.selectbox(
            "Resale",
            [0,1]
        )

        bhk = st.slider(
            "BHK",
            1,
            10,
            2
        )

    with col2:

        sqft = st.number_input(
            "Square Feet",
            min_value=200,
            value=1200
        )

        area = np.log(sqft)

        bhk_or_rk = 0

        latitude = st.number_input(
            "Latitude",
            value=17.3850,
            format="%.6f"
        )

        longitude = st.number_input(
            "Longitude",
            value=78.4867,
            format="%.6f"
        )

        city = st.selectbox(
            "City",
            [
                "Mumbai",
                "Delhi",
                "Bangalore",
                "Hyderabad",
                "Chennai",
                "Kolkata",
                "Pune",
                "Ahmedabad",
                "Lucknow",
                "Noida",
                "Jaipur",
                "Other"
            ]
        )

        tier1 = [
        "Mumbai","Delhi","Bangalore","Hyderabad",
        "Chennai","Kolkata","Pune","Ahmedabad"
    ]

    tier2 = [
        "Lucknow","Noida","Jaipur"
    ]

    if city in tier1:

        tier2_value = 0
        tier3_value = 0

    elif city in tier2:

        tier2_value = 1
        tier3_value = 0

    else:

        tier2_value = 0
        tier3_value = 1
    
    if posted_by == "Dealer":

        dealer = 1
        owner = 0

    if posted_by == "Dealer":

        dealer = 1
        owner = 0

    elif posted_by == "Owner":

        dealer = 0
        owner = 1

    else:

        dealer = 0
        owner = 0

    if st.button("Predict Price"):        
        input_data = pd.DataFrame({

            "UNDER_CONSTRUCTION":[under_construction],

            "RERA":[rera],

            "BHK_NO.":[bhk],

            "RESALE":[resale],

            "LONGITUDE":[longitude],

            "LATITUDE":[latitude],

            "area":[area],

            "POSTED_BY Dealer":[dealer],

            "POSTED_BY Owner":[owner],

            "BHK_OR_RK":[bhk_or_rk],

            "city_tier tier2":[tier2_value],

            "city_tier tier3":[tier3_value]

        })

        prediction = model.predict(input_data)

        price = np.exp(prediction[0])

        st.success(
            f"""
            ## Estimated Price

            ### ₹ {price:.2f} Lakhs
            """
        )

        # Investment Recommendation

        if price < 50:
            st.success("🟢 Investment Recommendation: Undervalued Property")

        elif price < 100:
            st.warning("🟡 Investment Recommendation: Fairly Priced Property")

        else:
            st.error("🔴 Investment Recommendation: Premium / High Value Property")



        history = pd.DataFrame({

            "Date":[datetime.datetime.now()],

            "City":[city],

            "Posted By":[posted_by],

            "BHK":[bhk],

            "Area":[sqft],

            "Predicted Price (Lakhs)":[round(price,2)]
        })

        csv_file = "prediction_history.csv"

        csv = history.to_csv(index=False).encode()

        st.download_button(

            "⬇ Download Prediction",

            csv,

            "prediction.csv",

            "text/csv"
        )

        if os.path.exists(csv_file):

            history.to_csv(
                csv_file,
                mode="a",
                header=False,
                index=False
            )

        else:

            history.to_csv(
                csv_file,
                index=False
            )

elif page == "History":

    st.title("📜 Prediction History")

    if os.path.exists("prediction_history.csv"):

        history = pd.read_csv("prediction_history.csv")

        st.dataframe(history)

    else:

        st.info("No predictions yet.")

elif page == "Model Performance":

    st.title("📊 Model Comparison")

    comparison = pd.DataFrame({

        "Model":[
            "Linear Regression",
            "Random Forest",
            "XGBoost"
        ],

        "R² Score":[
            51.84,
            91.75,
            88.41
        ]

    })

    st.dataframe(comparison)

    st.bar_chart(
        comparison.set_index("Model")
    )

elif page == "Feature Importance":

    st.title("⭐ Feature Importance")

    importance = pd.read_csv(
        "../notebook/model/feature_importance.csv"
    )

    st.dataframe(
        importance.head(10)
    )

    st.bar_chart(
        importance.head(10).set_index("Feature")
    )

elif page == "About":

    st.title("ℹ️ About Project")

    st.write("""

### Smart Real Estate Investment Analytics

This project predicts Indian house prices using Machine Learning.

### Dataset

• 29,050 Houses

### Algorithms

• Linear Regression

• Random Forest

• XGBoost

### Best Model

Random Forest

R² Score = 91.75%

Developed using:

• Python

• Streamlit

• Scikit-Learn

• XGBoost

""")
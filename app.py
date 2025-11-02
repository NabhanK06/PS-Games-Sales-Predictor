import streamlit as st
import pandas as pd
import joblib
from datetime import datetime

# Load Model and Encoder

model = joblib.load("C:/Users/Nabha/anaconda_projects/60cb9b0b-c71e-4a31-a302-2acd80208199/playstation_sales_model.pkl")
mlb = joblib.load("C:/Users/Nabha/anaconda_projects/60cb9b0b-c71e-4a31-a302-2acd80208199/genre_encoder.pkl")

st.set_page_config(page_title="🎮 PlayStation Sales Predictor", page_icon="🎮")
st.title("🎮 PlayStation Game Sales Predictor")
st.markdown("Enter game details below to predict estimated total sales (in millions).")

# User Inputs


console = st.selectbox("Console", ["PS4", "PS5", "PS3", "PS Vita", "PSP"])
publisher = st.text_input("Publisher", "Sony")
developer = st.text_input("Developer", "Naughty Dog")
ratings_count = st.text_input("Ratings Count", "1000")
rating = st.slider("Average User Rating (0–5)", 0.0, 5.0, 4.5, 0.1)
metacritic = st.slider("Metacritic Score (0–100)", 0, 100, 90, 1)
release_year = st.number_input("Release Year", 2000, 2025, 2016)
game_age = datetime.now().year - release_year

genres = st.multiselect(
    "Select Genres",
    mlb.classes_.tolist(),
    ["Action", "Adventure"]
)

st.markdown("Enter regional sales")
na_sales = st.number_input("NA Sales (millions)", 0.0, 10.0, 0.0, 0.1)
pal_sales = st.number_input("PAL Sales (millions)", 0.0, 10.0, 0.0, 0.1)
japan_sales = st.number_input("Japan Sales (millions)", 0.0, 10.0, 0.0, 0.1)
other_sales = st.number_input("Other Sales (millions)", 0.0, 10.0, 0.0, 0.1)


# Prepare Data for Prediction

if st.button("Predict Sales"):
    regional_sum = na_sales + pal_sales + japan_sales + other_sales
    if regional_sum == 0:
        regional_sum = 1e-6  # avoid division by zero

    combined_rating = (rating * 20 + metacritic) / 2

    input_dict = {
        "Console": console,
        "Publisher": publisher,
        "Developer": developer,
        "rating": rating,
        "ratings_count": ratings_count,
        "metacritic": metacritic,
        "Release_Year": release_year,
        "Game_Age_Years": game_age,
        "NA Sales": na_sales,
        "PAL Sales": pal_sales,
        "Japan Sales": japan_sales,
        "Other Sales": other_sales,
        "Regional_Sum": regional_sum,
        "NA Sales_Share": na_sales / regional_sum,
        "PAL Sales_Share": pal_sales / regional_sum,
        "Japan Sales_Share": japan_sales / regional_sum,
        "Other Sales_Share": other_sales / regional_sum,
        "Combined_Rating": combined_rating,
        "Top_Publisher": publisher if publisher in ["Sony", "EA", "Ubisoft", "Square Enix", "Capcom"] else "Other",
        "genres": genres
    }

    # Encode genres
    genres_encoded = pd.DataFrame(
        [mlb.transform([input_dict["genres"]])[0]],
        columns=mlb.classes_
    )

    user_df = pd.DataFrame([input_dict]).drop(columns=["genres"])
    user_df = pd.concat([user_df, genres_encoded], axis=1)

    # Predict
    predicted_sales = model.predict(user_df)[0]

    st.success(f"💰 **Estimated Total Sales:** {predicted_sales:.2f} million units")




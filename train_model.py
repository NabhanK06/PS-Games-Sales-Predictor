import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

file_path = "C:/Users/Nabha/anaconda_projects/60cb9b0b-c71e-4a31-a302-2acd80208199/playstationSales.csv"
df = pd.read_csv(file_path)

df = df.dropna(subset=['rating', 'Total Sales']).reset_index()
df['Release Date'] = pd.to_datetime(df['Release Date'], errors='coerce')
df['Last Update'] = pd.to_datetime(df['Last Update'], errors='coerce')

#Time Based Features
df["Release Date"] = pd.to_datetime(df["Release Date"], errors="coerce")
df["Last Update"] = pd.to_datetime(df["Last Update"], errors="coerce")

df["Release_Year"] = df["Release Date"].dt.year
df["Game_Age_Years"] = (datetime.now() - df["Release Date"]).dt.days / 365

#Regional Sales Ratios
sales_cols = ["NA Sales", "PAL Sales", "Japan Sales", "Other Sales"]
df["Regional_Sum"] = df[sales_cols].sum(axis=1)
for col in sales_cols:
    df[f"{col}_Share"] = df[col] / df["Regional_Sum"]

#Scaling Ratings
df["Combined_Rating"] = (df["rating"] * 20 + df["metacritic"]) / 2

#Publisher Grouping
publisher_sales = df.groupby("Publisher")["Total Sales"].mean().sort_values(ascending=False)
top_publishers = publisher_sales.head(10).index

df["Top_Publisher"] = df["Publisher"].apply(lambda x: x if x in top_publishers else "Other")

df['genres'] = df['genres'].fillna('').apply(lambda x: [g.strip() for g in x.split(',')])
mlb = MultiLabelBinarizer()
genres_encoded = pd.DataFrame(mlb.fit_transform(df['genres']), columns=mlb.classes_, index = df.index)
df = pd.concat([df.drop(columns=['genres']), genres_encoded], axis=1)
X = df.drop(columns=['Total Sales'])
y = df['Total Sales']

numeric_features = [
    'rating', 'metacritic', 'ratings_count',
    'NA Sales', 'PAL Sales', 'Japan Sales', 'Other Sales',
    'Release_Year', 'Game_Age_Years',
    'NA Sales_Share', 'PAL Sales_Share', 'Japan Sales_Share', 'Other Sales_Share',
    'Combined_Rating'
] + list(genres_encoded.columns)
categorical_features = ['Console', 'Publisher', 'Developer']
text_features = ['genres', 'platforms']
date_features = ['Release Date']

def extract_year(df):
    return pd.DataFrame(df).apply(lambda col: pd.to_datetime(col, errors='coerce').dt.year)

date_transformer = FunctionTransformer(extract_year)

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
        
    ],
    remainder='drop'
)

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(random_state=42))
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

joblib.dump(model, "playstation_sales_model.pkl")
joblib.dump(mlb, "genre_encoder.pkl")



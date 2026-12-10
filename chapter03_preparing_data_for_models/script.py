"""Chapter 3: Preparing Data for Models -- the code from the book, run top to bottom."""


# What a Model Needs from Its Data

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
n = 300
age = rng.integers(1, 15, size=n)
km = (age * rng.normal(12000, 3000, size=n)).round(-2)

fuel = rng.choice(["petrol", "diesel", "electric"], size=n, p=[0.5, 0.3, 0.2])
gearbox = rng.choice(["manual", "automatic"], size=n)
noise = rng.normal(0, 1500, size=n)
price = (32000 - 1200 * age - 0.04 * km
         + 4000 * (fuel == "electric") + 1500 * (gearbox == "automatic") + noise)

cars = pd.DataFrame({"age": age, "km": km, "fuel": fuel,
                     "gearbox": gearbox, "price": price.round(-1)})
missing = rng.choice(n, size=24, replace=False)
cars.loc[missing, "km"] = np.nan
print(cars.head())

try:
    from sklearn.linear_model import LinearRegression

    X = cars[["age", "km", "fuel", "gearbox"]]
    y = cars["price"]
    LinearRegression().fit(X, y)
except Exception as error:  # this cell fails on purpose
    print(type(error).__name__ + ":", error)


# Training, Validation and Test Sets

from sklearn.model_selection import train_test_split

X_rest, X_test, y_rest, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

X_train, X_val, y_train, y_val = train_test_split(
    X_rest, y_rest, test_size=0.25, random_state=42)
print(X_train.shape, X_val.shape, X_test.shape)  # (180, 4) (60, 4) (60, 4)


# Scaling Numbers So They Compare Fairly

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
scaler.fit(X_train[["age", "km"]])
print(scaler.mean_.round(1).tolist())
print(scaler.scale_.round(1).tolist())

print(scaler.transform(X_train[["age", "km"]].head(3)).round(2))


# Turning Categories into Numbers

from sklearn.preprocessing import OneHotEncoder

encoder = OneHotEncoder(sparse_output=False)
encoder.fit(X_train[["fuel", "gearbox"]])
print(encoder.get_feature_names_out())

print(encoder.transform(X_train[["fuel", "gearbox"]].head(3)))


# Handling Missing Values Before Modelling

print(X_train["km"].isna().sum(), X_val["km"].isna().sum(),
      X_test["km"].isna().sum())

from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy="median")
imputer.fit(X_train[["km"]])
print(imputer.statistics_)  # [89900.]


# Practice and Review

print(round((2 - scaler.mean_[0]) / scaler.scale_[0], 2))  # -1.36

X_rest7, X_test7, y_rest7, y_test7 = train_test_split(
    X, y, test_size=0.2, random_state=7)
X_train7, X_val7, y_train7, y_val7 = train_test_split(
    X_rest7, y_rest7, test_size=0.25, random_state=7)
print(X_train7["km"].isna().sum(), X_val7["km"].isna().sum(),
      X_test7["km"].isna().sum())

noted = SimpleImputer(strategy="median", add_indicator=True)
noted.fit(X_train[["km"]])
print(noted.transform(X_train[["km"]].head(3)).tolist())

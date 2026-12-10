"""Chapter 4: Building Your First Pipeline -- the code from the book, run top to bottom."""


# Opening

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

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
cars.loc[rng.choice(n, size=24, replace=False), "km"] = np.nan

X = cars[["age", "km", "fuel", "gearbox"]]
y = cars["price"]
X_rest, X_test, y_rest, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(
    X_rest, y_rest, test_size=0.25, random_state=42)


# Treating Different Columns Differently

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

first_try = ColumnTransformer([
    ("numbers", StandardScaler(), ["age", "km"]),
    ("categories", OneHotEncoder(), ["fuel", "gearbox"]),
])

prepared = first_try.fit_transform(X_train)
print(prepared.shape)
print(prepared[:3].round(2))


# Chaining Steps into a Pipeline

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

number_steps = Pipeline([
    ("fill", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])

prepare = ColumnTransformer([
    ("numbers", number_steps, ["age", "km"]),
    ("categories", OneHotEncoder(handle_unknown="ignore"),
     ["fuel", "gearbox"]),
])

from sklearn.linear_model import LinearRegression

model = Pipeline([
    ("prepare", prepare),
    ("regress", LinearRegression()),
])

model.fit(X_train, y_train)

from sklearn.metrics import mean_absolute_error

print(round(mean_absolute_error(y_val, model.predict(X_val))))  # 1236
print(round(mean_absolute_error(y_val, [y_train.mean()] * len(y_val))))  # 5695


# Fitting, Predicting and Saving a Pipeline

print(round(mean_absolute_error(y_test, model.predict(X_test))))  # 966

new_cars = pd.DataFrame({
    "age": [3, 10],
    "km": [np.nan, 140000],
    "fuel": ["electric", "hybrid"],
    "gearbox": ["automatic", "manual"],
})
print(model.predict(new_cars).round(-1))  # [30720. 15880.]

import joblib

joblib.dump(model, "car_price_model.joblib")
loaded = joblib.load("car_price_model.joblib")
print(loaded.predict(new_cars).round(-1))  # [30720. 15880.]


# Practice and Review

from sklearn.tree import DecisionTreeRegressor

tree_pipe = Pipeline([
    ("prepare", prepare),
    ("regress", DecisionTreeRegressor(max_depth=4)),
])
tree_pipe.fit(X_train, y_train)
print(round(mean_absolute_error(y_val, tree_pipe.predict(X_val))))  # 2278

strict = Pipeline([
    ("prepare", ColumnTransformer([
        ("numbers", number_steps, ["age", "km"]),
        ("categories", OneHotEncoder(), ["fuel", "gearbox"]),
    ])),
    ("regress", LinearRegression()),
])
strict.fit(X_train, y_train)
try:
    strict.predict(new_cars)
except ValueError as error:
    print(error)

print(cars["km"].median(), X_train["km"].median())  # 90250.0 89900.0

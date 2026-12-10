"""Chapter 6: Regularisation and the Bias-Variance Trade-off -- the code from the book, run top to bottom."""


# Opening

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression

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

number_steps = Pipeline([
    ("fill", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])
prepare = ColumnTransformer([
    ("numbers", number_steps, ["age", "km"]),
    ("categories", OneHotEncoder(handle_unknown="ignore"),
     ["fuel", "gearbox"]),
])


# Learning Too Much: Overfitting

rng = np.random.default_rng(11)
speed = rng.uniform(20, 130, size=30).round()

litres = (5 + 0.0012 * (speed - 70) ** 2
          + rng.normal(0, 0.5, size=30)).round(1)
trips = pd.DataFrame({"speed": speed, "litres": litres})

from sklearn.model_selection import train_test_split

speed_train, speed_val, fuel_train, fuel_val = train_test_split(
    trips[["speed"]], trips["litres"], test_size=0.5, random_state=0)


# Polynomial Features: Letting the Line Bend

from sklearn.preprocessing import PolynomialFeatures

bend = PolynomialFeatures(degree=3, include_bias=False)
print(bend.fit_transform([[2], [10]]))

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

def bent_line(degree, regress):
    return Pipeline([
        ("bend", PolynomialFeatures(degree=degree, include_bias=False)),
        ("scale", StandardScaler()),
        ("regress", regress),
    ])

from sklearn.metrics import mean_absolute_error

for degree in [1, 2, 12]:
    curve = bent_line(degree, LinearRegression())
    curve.fit(speed_train, fuel_train)
    train_error = mean_absolute_error(fuel_train, curve.predict(speed_train))
    val_error = mean_absolute_error(fuel_val, curve.predict(speed_val))
    print(degree, round(train_error, 2), round(val_error, 2))


# Ridge: Keeping Weights Small

wild = bent_line(12, LinearRegression()).fit(speed_train, fuel_train)
print(wild.named_steps["regress"].coef_.round(0))

from sklearn.linear_model import Ridge

calm = bent_line(12, Ridge(alpha=0.1)).fit(speed_train, fuel_train)
print(calm.named_steps["regress"].coef_.round(2))
print(round(mean_absolute_error(fuel_val, calm.predict(speed_val)), 2))  # 0.46

for alpha in [0.01, 0.1, 1, 10]:
    calm = bent_line(12, Ridge(alpha=alpha)).fit(speed_train, fuel_train)
    print(alpha, round(mean_absolute_error(fuel_val, calm.predict(speed_val)), 2))


# Lasso: Letting Weights Fall to Zero

rng = np.random.default_rng(1)
junk = pd.DataFrame(rng.normal(0, 1, size=(len(cars), 5)).round(2),
                    columns=["junk1", "junk2", "junk3", "junk4", "junk5"])
noisy = pd.concat([cars[["age", "km"]], junk], axis=1)

noisy_train = noisy.loc[X_train.index]
noisy_val = noisy.loc[X_val.index]

from sklearn.linear_model import Lasso

for regress in [LinearRegression(), Lasso(alpha=300)]:
    pipe = Pipeline([("fill", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()), ("regress", regress)])
    pipe.fit(noisy_train, y_train)
    print(round(mean_absolute_error(y_val, pipe.predict(noisy_val))))
    print(pipe.named_steps["regress"].coef_.round(0))


# Practice and Review

for degree in range(1, 13):
    curve = bent_line(degree, LinearRegression())
    curve.fit(speed_train, fuel_train)
    train_error = mean_absolute_error(fuel_train, curve.predict(speed_train))
    val_error = mean_absolute_error(fuel_val, curve.predict(speed_val))
    print(degree, round(train_error, 2), round(val_error, 2))

for alpha in [50, 150, 300]:
    pipe = Pipeline([("fill", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()), ("regress", Lasso(alpha=alpha))])
    pipe.fit(noisy_train, y_train)
    print(alpha, pipe.named_steps["regress"].coef_.round(0))

from sklearn.linear_model import Ridge

ridge_cars = Pipeline([("prepare", prepare), ("regress", Ridge(alpha=1))])
ridge_cars.fit(X_train, y_train)
print(round(mean_absolute_error(y_val, ridge_cars.predict(X_val))))  # 1242

"""Chapter 15: Clustering and Dimensionality Reduction -- the code from the book, run top to bottom."""


# Finding Groups Without Answers

import numpy as np
import pandas as pd

rng = np.random.default_rng(15)
kinds = [(150, 6, 2.5, 25, 7), (110, 46, 6, 28, 6),
         (80, 12, 3, 135, 22), (60, 44, 6, 105, 18)]

parts = []
for size, visit_mean, visit_spread, basket_mean, basket_spread in kinds:
    visits = rng.normal(visit_mean, visit_spread, size).round().clip(1, 70)
    basket = rng.normal(basket_mean, basket_spread, size).clip(8, None)
    parts.append(pd.DataFrame({"visits": visits,
                               "spend": (visits * basket).round(-1)}))
shop = pd.concat(parts).sample(frac=1, random_state=0).reset_index(drop=True)
print(shop.head())


# The K-Means Algorithm

from sklearn.cluster import KMeans

raw = KMeans(n_clusters=4, n_init=10, random_state=0).fit(shop)
print(raw.cluster_centers_.round(0))

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

grouper = Pipeline([("scale", StandardScaler()),
                    ("cluster", KMeans(n_clusters=4, n_init=10, random_state=0))])
groups = grouper.fit_predict(shop)

summary = shop.assign(group=groups).groupby("group").agg(
    customers=("visits", "size"), visits=("visits", "mean"),
    spend=("spend", "mean"))
print(summary.round(0))

points = StandardScaler().fit_transform(shop)
rng = np.random.default_rng(3)
centres = points[rng.choice(len(points), size=4, replace=False)]
print(centres.round(2))

for step in range(1, 51):
    distances = np.linalg.norm(points[:, None] - centres[None, :], axis=2)
    nearest = distances.argmin(axis=1)
    moved = np.array([points[nearest == j].mean(axis=0) for j in range(4)])
    if np.allclose(moved, centres):
        break
    centres = moved
print(step, np.bincount(nearest))

inertia = ((points - centres[nearest]) ** 2).sum()
print(round(inertia, 1), round(grouper["cluster"].inertia_, 1))  # 50.5 50.5

for seed in range(10):
    single = KMeans(n_clusters=4, init="random", n_init=1, random_state=seed)
    print(seed, round(single.fit(points).inertia_, 1))


# Choosing the Number of Clusters

for k in range(1, 9):
    model = KMeans(n_clusters=k, n_init=10, random_state=0).fit(points)
    print(k, round(model.inertia_, 1))

from sklearn.metrics import silhouette_score

for k in range(2, 9):
    labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(points)
    print(k, round(silhouette_score(points, labels), 3))


# Too Many Columns

from sklearn.datasets import load_wine

wine = load_wine(as_frame=True)
X = wine.data
print(X.shape)
print(list(X.columns[:5]))

print(X[["total_phenols", "flavanoids", "proanthocyanins"]].corr().round(2))


# Principal Component Analysis

from sklearn.decomposition import PCA

squeeze = Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=2))])
flat = squeeze.fit_transform(X)
print(flat.shape)
print(flat[:3].round(2))

print(squeeze["pca"].explained_variance_ratio_.round(3))  # [0.362 0.192]

full = PCA().fit(StandardScaler().fit_transform(X))
print(full.explained_variance_ratio_.cumsum().round(2))

keep90 = PCA(n_components=0.9).fit(StandardScaler().fit_transform(X))
print(keep90.n_components_)  # 8

weights = pd.Series(squeeze["pca"].components_[0], index=X.columns)
print(weights.sort_values().round(2))

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

for columns in [2, 5, 13]:
    model = Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=columns)),
                      ("classify", LogisticRegression())])
    print(columns, cross_val_score(model, X, wine.target, cv=5).mean().round(3))


# Practice and Review

shop3 = shop.assign(basket=shop["spend"] / shop["visits"])
grouper3 = Pipeline([("scale", StandardScaler()),
                     ("cluster", KMeans(n_clusters=4, n_init=10, random_state=0))])
groups3 = grouper3.fit_predict(shop3)
print((pd.crosstab(groups, groups3).max(axis=1)).sum())  # 393
print(np.bincount(groups3))  # [ 60 150 110  80]

scaled = StandardScaler().fit_transform(X)
wine_groups = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(scaled)
print(pd.crosstab(wine_groups, wine.target))

from sklearn.model_selection import GridSearchCV

model = Pipeline([("scale", StandardScaler()), ("pca", PCA()),
                  ("classify", LogisticRegression())])
search = GridSearchCV(model, {"pca__n_components": list(range(1, 14))}, cv=5)
search.fit(X, wine.target)
print(search.best_params_, round(search.best_score_, 3))

"""Chapter 2: The Machine Learning Workflow and Types of Learning -- the code from the book, run top to bottom."""


# Learning from Examples with Answers

temperature = [[22], [25], [28], [30], [33], [35], [38]]
glasses = [45, 52, 60, 68, 80, 88, 99]
sold_out = [0, 0, 0, 0, 1, 1, 1]

from sklearn.linear_model import LinearRegression

sales_model = LinearRegression()
sales_model.fit(temperature, glasses)
print(sales_model.predict([[31]]).round(1))  # [73.3]

from sklearn.linear_model import LogisticRegression

soldout_model = LogisticRegression()
soldout_model.fit(temperature, sold_out)
print(soldout_model.predict([[31], [36]]))  # [0 1]

print(soldout_model.predict_proba([[31]]).round(2))  # [[0.61 0.39]]


# Finding Patterns Without Answers

customers = [[2, 300], [3, 420], [2, 380],
             [9, 1800], [11, 2100], [10, 1950],
             [25, 5200], [23, 4800]]

from sklearn.cluster import KMeans

grouper = KMeans(n_clusters=3, n_init=10, random_state=0)
grouper.fit(customers)
print(grouper.labels_)  # [2 2 2 0 0 0 1 1]

print(grouper.cluster_centers_.round().astype(int))


# The Scikit-learn Pattern

from sklearn.tree import DecisionTreeRegressor

tree_model = DecisionTreeRegressor(max_depth=2)
tree_model.fit(temperature, glasses)
print(tree_model.predict([[31]]).round(1))  # [64.]

print(round(sales_model.score(temperature, glasses), 3))  # 0.99
print(round(tree_model.score(temperature, glasses), 3))  # 0.962


# Practice and Review

print(sales_model.predict([[20], [45]]).round(1))  # [ 35.1 121.8]

for k in [2, 4]:
    grouper = KMeans(n_clusters=k, n_init=10, random_state=0)
    grouper.fit(customers)
    print(k, grouper.cluster_centers_.round().astype(int).tolist())

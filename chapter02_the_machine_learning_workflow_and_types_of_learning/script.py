"""Chapter 2: The Machine Learning Workflow and Types of Learning -- code from the book, run top to bottom."""


# Learning from Examples with Answers

temperature = [[22], [25], [28], [30], [33], [35], [38]]
glasses     = [45, 52, 60, 68, 80, 88, 99]
sold_out    = [0, 0, 0, 0, 1, 1, 1]

from sklearn.linear_model import LinearRegression

sales_model = LinearRegression()
sales_model.fit(temperature, glasses)
print(sales_model.predict([[31]]).round(1))

from sklearn.linear_model import LogisticRegression

soldout_model = LogisticRegression()
soldout_model.fit(temperature, sold_out)
print(soldout_model.predict([[31], [36]]))

print(soldout_model.predict_proba([[31]]).round(2))

# Finding Patterns Without Answers

customers = [[2, 300], [3, 420], [2, 380],
             [9, 1800], [11, 2100], [10, 1950],
             [25, 5200], [23, 4800]]

from sklearn.cluster import KMeans

grouper = KMeans(n_clusters=3, n_init=10, random_state=0)
grouper.fit(customers)
print(grouper.labels_)

print(grouper.cluster_centers_.round(0))

# Learning from Rewards

# Framing a Real Problem

# Meeting Scikit Learn

from sklearn.tree import DecisionTreeRegressor

tree_model = DecisionTreeRegressor(max_depth=2)
tree_model.fit(temperature, glasses)
print(tree_model.predict([[31]]).round(1))

print(sales_model.score(temperature, glasses))
print(tree_model.score(temperature, glasses))

# Practice and Review

# What Comes Next

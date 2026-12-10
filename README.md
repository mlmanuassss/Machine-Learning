# Machine Learning -- Code Companion

This repository holds the code for every chapter of *Machine Learning*, the fourth book in the [ML Manuals](https://github.com/MLManuals) series: a plain-English introduction to machine learning that explains every idea before it writes a line of code.

Each chapter gets its own folder with a runnable Jupyter notebook and an equivalent plain Python script, so you can follow along in Colab, in Jupyter, or from the command line.

## Chapters

| # | Chapter | Open in Colab |
|---|---|---|
| 1 | [Welcome to Machine Learning](chapter01_welcome_to_machine_learning/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Machine-Learning/blob/main/chapter01_welcome_to_machine_learning/notebook.ipynb) |
| 2 | [The Machine Learning Workflow and Types of Learning](chapter02_the_machine_learning_workflow_and_types_of_learning/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Machine-Learning/blob/main/chapter02_the_machine_learning_workflow_and_types_of_learning/notebook.ipynb) |
| 3 | [Preparing Data for Models](chapter03_preparing_data_for_models/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Machine-Learning/blob/main/chapter03_preparing_data_for_models/notebook.ipynb) |
| 4 | [Building Your First Pipeline](chapter04_building_your_first_pipeline/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Machine-Learning/blob/main/chapter04_building_your_first_pipeline/notebook.ipynb) |
| 5 | [Linear Regression](chapter05_linear_regression/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Machine-Learning/blob/main/chapter05_linear_regression/notebook.ipynb) |
| 6 | [Regularisation and the Bias-Variance Trade-off](chapter06_regularization_and_the_bias_variance_tradeoff/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Machine-Learning/blob/main/chapter06_regularization_and_the_bias_variance_tradeoff/notebook.ipynb) |
| 7 | [Logistic Regression](chapter07_logistic_regression/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Machine-Learning/blob/main/chapter07_logistic_regression/notebook.ipynb) |
| 8 | [K-Nearest Neighbours](chapter08_k_nearest_neighbours/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Machine-Learning/blob/main/chapter08_k_nearest_neighbours/notebook.ipynb) |
| 9 | [Naive Bayes](chapter09_naive_bayes/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Machine-Learning/blob/main/chapter09_naive_bayes/notebook.ipynb) |
| 10 | [Decision Trees](chapter10_decision_trees/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Machine-Learning/blob/main/chapter10_decision_trees/notebook.ipynb) |
| 11 | [Support Vector Machines](chapter11_support_vector_machines/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Machine-Learning/blob/main/chapter11_support_vector_machines/notebook.ipynb) |
| 12 | [Random Forests and Bagging](chapter12_random_forests_and_bagging/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Machine-Learning/blob/main/chapter12_random_forests_and_bagging/notebook.ipynb) |
| 13 | [Evaluating Models the Right Way](chapter13_evaluating_models_the_right_way/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Machine-Learning/blob/main/chapter13_evaluating_models_the_right_way/notebook.ipynb) |
| 14 | [Tuning Your Model](chapter14_tuning_your_model/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Machine-Learning/blob/main/chapter14_tuning_your_model/notebook.ipynb) |
| 15 | [Clustering and Dimensionality Reduction](chapter15_clustering_and_dimensionality_reduction/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Machine-Learning/blob/main/chapter15_clustering_and_dimensionality_reduction/notebook.ipynb) |
| 16 | [Your First Complete Machine Learning Project](chapter16_your_first_complete_machine_learning_project/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Machine-Learning/blob/main/chapter16_your_first_complete_machine_learning_project/notebook.ipynb) |

## What's in each folder

- `notebook.ipynb` -- the chapter's code as a Jupyter notebook, with the same section headings, explanations, Key Points, exercises and worked solutions as the book. Open the Colab badge above and it runs with nothing to install. Lines such as `print(x)  # 5` show the value the cell prints.
- `script.py` -- the same code as a plain Python script, with a comment for each section, in case you would rather run it from the command line.

## Running locally instead of Colab

```
git clone https://github.com/MLManuals/Machine-Learning.git
cd Machine-Learning
pip install -r requirements.txt
jupyter notebook
```

## Regenerating the data

Unlike a book that works from a fixed table of real-world data, every dataset in *Machine Learning* is generated in code with a fixed random seed, right there in the chapter that introduces it: the gym members in Chapter 7, the used cars in Chapter 3, the fuel trips in Chapter 6, and so on. There is no separate data file to regenerate -- running a chapter's own setup cells rebuilds its data exactly, every time.

A handful of later chapters build directly on an earlier chapter's data and fitted model, exactly as the book itself does when it says "run that chapter's cells first." Where that happens, the chapter's notebook and script include a short setup section, copied verbatim from the earlier chapter, so every notebook here still runs on its own from top to bottom.

## About the book

*Machine Learning* teaches each algorithm the same way: a true story first, then the idea in plain words, then the code, one small explained cell at a time, and finally practice questions to check what stuck. It is the fourth book in the ML Manuals series, after *Python for Machine Learning*, *Mathematics for Machine Learning* and *Data Analysis with Python*, and it is followed by *Advanced Machine Learning*.

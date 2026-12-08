# Reusable GridSearchCV Helper

## Project Overview
This project demonstrates a reusable Python function that performs hyperparameter tuning using Scikit-learn's GridSearchCV.

The function receives a model, parameter grid, feature data, and target values. It returns the best parameter combination and the best cross-validation score.

## Objectives
- Create a reusable hyperparameter tuning function.
- Use GridSearchCV to test parameter combinations.
- Apply cross-validation to evaluate models.
- Return the best parameters and score.
- Demonstrate the function with a Random Forest Regressor.

## Technologies Used
- Python
- Scikit-learn

## How It Works
1. Load a regression dataset.
2. Create a machine learning model.
3. Define a parameter grid.
4. Pass the model, parameter grid, and dataset to the reusable function.
5. Run GridSearchCV with 5-fold cross-validation.
6. Return and display the best parameters and score.

## Installation
Install the required libraries:

```bash
pip install scikit-learn pandas
```

## How to Run
Run the Python script:

```bash
python grid_search_helper.py
```

## Output
The program displays:
- Best parameter combination.
- Best cross-validation R² score.

## Conclusion
This project demonstrates how GridSearchCV can automate hyperparameter tuning and how a reusable function can simplify the process across different Scikit-learn models and datasets.

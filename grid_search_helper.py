from sklearn.model_selection import GridSearchCV
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split


def run_grid_search(model, param_grid, X, y, cv=5, scoring="r2"):
    """
    Perform hyperparameter tuning using GridSearchCV.

    Parameters:
        model: A Scikit-learn estimator.
        param_grid: Dictionary of parameters to test.
        X: Feature dataset.
        y: Target values.
        cv: Number of cross-validation folds.
        scoring: Evaluation metric.

    Returns:
        best_params: Best parameter combination.
        best_score: Best cross-validation score.
    """

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    grid_search.fit(X, y)

    return grid_search.best_params_, grid_search.best_score_


# Example usage
if __name__ == "__main__":

    # Load a regression dataset
    dataset = load_diabetes()
    X = dataset.data
    y = dataset.target

    # Create a model
    model = RandomForestRegressor(random_state=42)

    # Define parameter grid
    param_grid = {
        "n_estimators": [50, 100],
        "max_depth": [None, 5, 10],
        "min_samples_split": [2, 5]
    }

    # Run GridSearchCV
    best_params, best_score = run_grid_search(
        model,
        param_grid,
        X,
        y,
        cv=5,
        scoring="r2"
    )

    # Display results
    print("Best Parameters:", best_params)
    print("Best Cross-Validation R2 Score:", round(best_score, 4))

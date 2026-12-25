"""Train and test the house price model: python model.py"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, ShuffleSplit, train_test_split, validation_curve
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parent
FEATURES = {
    "RM": "Average rooms per home",
    "LSTAT": "Neighbourhood poverty level (%)",
    "PTRATIO": "Students per teacher",
}
DEPTHS = np.arange(1, 11)
FOLDS = ShuffleSplit(n_splits=10, test_size=0.2, random_state=0)


def load_homes():
    homes = pd.read_csv(ROOT / "data" / "housing.csv")
    return homes[list(FEATURES)], homes["MEDV"]


def split(features, prices, seed=1):
    return train_test_split(features, prices, test_size=0.2, random_state=seed)


def fit_best_tree(features, prices):
    """Choose the tree depth by cross-validation."""
    search = GridSearchCV(DecisionTreeRegressor(random_state=0), {"max_depth": DEPTHS}, cv=FOLDS, scoring="r2")
    return search.fit(features, prices).best_estimator_


def complexity_curve(features, prices):
    """R² on the training and validation folds for each tree depth."""
    train, validation = validation_curve(
        DecisionTreeRegressor(random_state=0), features, prices,
        param_name="max_depth", param_range=DEPTHS, cv=FOLDS, scoring="r2",
    )
    return pd.DataFrame({"depth": DEPTHS, "Training": train.mean(axis=1), "Validation": validation.mean(axis=1)})


def repeated_predictions(features, prices, home, depth, trials=10):
    """Predict the same home with models trained on different random splits."""
    predictions = []
    for seed in range(trials):
        X_train, _, y_train, _ = split(features, prices, seed)
        tree = DecisionTreeRegressor(max_depth=depth, random_state=0).fit(X_train, y_train)
        predictions.append(float(tree.predict(home)[0]))
    return predictions


def evaluate(features, prices):
    """Score a tree on homes it has not seen, next to always guessing the average price."""
    X_train, X_test, y_train, y_test = split(features, prices)
    tree = fit_best_tree(X_train, y_train)
    predicted = tree.predict(X_test)
    return {
        "depth": int(tree.get_params()["max_depth"]),
        "r2": r2_score(y_test, predicted),
        "mean_error": mean_absolute_error(y_test, predicted),
        "baseline_error": mean_absolute_error(y_test, np.full(len(y_test), y_train.mean())),
    }


if __name__ == "__main__":
    X, y = load_homes()
    result = evaluate(X, y)
    print(f"Homes: {len(X)}, median price ${y.median():,.0f}")
    print(f"Best depth: {result['depth']}")
    print(f"R² on the test set: {result['r2']:.3f}")
    print(f"Average error: ${result['mean_error']:,.0f} (always guessing the average: ${result['baseline_error']:,.0f})")
    print(complexity_curve(X, y).round(3).to_string(index=False))

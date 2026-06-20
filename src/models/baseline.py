from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def build_logistic_regression(class_weight: str = "balanced"):
    return LogisticRegression(
        max_iter=1000,
        class_weight=class_weight,
        n_jobs=None,
    )


def build_random_forest(random_state: int = 42, class_weight: str = "balanced"):
    return RandomForestClassifier(
        n_estimators=200,
        random_state=random_state,
        class_weight=class_weight,
        n_jobs=-1,
    )

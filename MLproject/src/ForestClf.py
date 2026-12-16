
import numpy as np
import pandas as pd

class RandomForestClf:

    def __init__(self, n_estimators=10, max_depth=3, max_features="sqrt", random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.random_state = random_state
        self.trees = []

    def entropy(self, labels):
        score = 0
        for p in labels.value_counts(normalize=True):
            score += p * -np.log2(p)
        return score

    def information_gain(self, labels, question):
        left = labels[question]
        right = labels[~question]

        fl = len(left) / len(labels)
        fr = len(right) / len(labels)

        return self.entropy(labels) - (
            fl * self.entropy(left) + fr * self.entropy(right)
        )

    def best_split(self, X, labels):
        best_gain = -1
        best_feature = None
        best_threshold = None

        if self.max_features == "sqrt":
            n_features = max(1, int(np.sqrt(X.shape[1])))
        elif self.max_features == "log2":
            n_features = max(1, int(np.log2(X.shape[1])))
        elif self.max_features is None:
            n_features = X.shape[1]
        else:
            n_features = min(self.max_features, X.shape[1])

        features = self.rng.choice(
            X.columns.to_numpy(),
            size=n_features,
            replace=False
        )

        for feature in features:
            values = sorted(X[feature].unique())

            for low, high in zip(values[:-1], values[1:]):
                threshold = (low + high) / 2
                question = X[feature] <= threshold
                gain = self.information_gain(labels, question)

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold

    def fit(self, X, y):
        self.rng = np.random.default_rng(self.random_state)
        self.trees = []

        X = X.reset_index(drop=True)
        y = y.reset_index(drop=True)

        n_samples = len(X)

        for _ in range(self.n_estimators):
            indices = self.rng.choice(
                n_samples,
                size=n_samples,
                replace=True
            )

            X_sample = X.iloc[indices].reset_index(drop=True)
            y_sample = y.iloc[indices].reset_index(drop=True)

            tree = self._grow(X_sample, y_sample, depth=0)
            self.trees.append(tree)

        return self

    def _grow(self, X, y, depth):
        leaf = {"prediction": y.mode().iloc[0]}

        if self.entropy(y) == 0 or depth >= self.max_depth:
            return leaf

        feature, threshold = self.best_split(X, y)

        if feature is None:
            return leaf 
    
        question = X[feature] <= threshold

        node = {
            "feature": feature,
            "threshold": threshold,
            "left": self._grow(X[question], y[question], depth + 1),
            "right": self._grow(X[~question], y[~question], depth + 1),
        }

        return node

    def _predict_one(self, x, tree):
        node = tree

        while "prediction" not in node:
            feature = node["feature"]

            if x[feature] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]

        return node["prediction"]

    def predict(self, X):
        predictions = []

        for _, x in X.iterrows():
            tree_predictions = [
                self._predict_one(x, tree)
                for tree in self.trees
            ]

            predictions.append(
                pd.Series(tree_predictions).mode().iloc[0]
            )

        return pd.Series(predictions, index=X.index)

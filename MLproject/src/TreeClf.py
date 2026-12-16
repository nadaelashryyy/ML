import numpy as np
import pandas as pd

class DecisionTreeClf:

    def __init__(self, max_depth=3):
        self.max_depth = max_depth
        self.tree = None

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

        for feature in X.columns:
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
        self.tree = self._grow(X, y, depth=0)
        return self

    def _grow(self, X, y, depth):
        leaf = {"prediction": y.mode().iloc[0]}

        if (
            self.entropy(y) == 0
            or depth == self.max_depth
        ):
            return leaf

        feature , threshold = self.best_split(X, y)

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

    def _predict_one(self, x):
        node = self.tree

        while "prediction" not in node:
            feature = node["feature"] 

            if x[feature] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return node["prediction"]

    def predict(self, X):
        return pd.Series([self._predict_one(x) for _, x in X.iterrows()])
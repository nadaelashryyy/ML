import numpy as np
import pandas as pd


class XGBoostClf:

  def __init__(
      self, n_estimators=20, learning_rate=0.1, max_depth=3, reg_lambda=1.0
  ):
    self.n_estimators = n_estimators
    self.learning_rate = learning_rate
    self.max_depth = max_depth
    self.reg_lambda = reg_lambda
    self.trees = []
    self.base_score = 0.0

  def _sigmoid(self, x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -250, 250)))

  def _leaf_weight(self, g, h):
    return -np.sum(g) / (np.sum(h) + self.reg_lambda)

  def _gain(self, g_left, h_left, g_right, h_right):
    g_l, h_l = np.sum(g_left), np.sum(h_left)
    g_r, h_r = np.sum(g_right), np.sum(h_right)
    g_tot, h_tot = g_l + g_r, h_l + h_r

    left_score = (g_l**2) / (h_l + self.reg_lambda)
    right_score = (g_r**2) / (h_r + self.reg_lambda)
    total_score = (g_tot**2) / (h_tot + self.reg_lambda)

    return 0.5 * (left_score + right_score - total_score)

  def _best_split(self, X, g, h):
    best_gain = -float("inf")
    best_feature = None
    best_threshold = None

    for feature in X.columns:
      values = sorted(X[feature].unique())

      for low, high in zip(values[:-1], values[1:]):
        threshold = (low + high) / 2
        question = X[feature] <= threshold

        if question.sum() == 0 or (~question).sum() == 0:
          continue

        gain = self._gain(
            g[question], h[question], g[~question], h[~question]
        )

        if gain > best_gain:
          best_gain = gain
          best_feature = feature
          best_threshold = threshold

    return best_feature, best_threshold

  def _grow(self, X, g, h, depth):
    leaf = {"prediction": self._leaf_weight(g, h)}

    if depth >= self.max_depth or len(g) <= 1:
      return leaf

    feature, threshold = self._best_split(X, g, h)

    if feature is None:
      return leaf

    question = X[feature] <= threshold

    node = {
        "feature": feature,
        "threshold": threshold,
        "left": self._grow(
            X[question].reset_index(drop=True),
            g[question].reset_index(drop=True),
            h[question].reset_index(drop=True),
            depth + 1,
        ),
        "right": self._grow(
            X[~question].reset_index(drop=True),
            g[~question].reset_index(drop=True),
            h[~question].reset_index(drop=True),
            depth + 1,
        ),
    }

    return node

  def _predict_one_tree(self, x, tree):
    node = tree

    while "prediction" not in node:
      feature = node["feature"]

      if x[feature] <= node["threshold"]:
        node = node["left"]
      else:
        node = node["right"]

    return node["prediction"]

  def fit(self, X, y):
    self.trees = []

    X = X.reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True)

    raw_preds = pd.Series(
        np.full(len(X), self.base_score, dtype=float), index=X.index
    )

    for _ in range(self.n_estimators):
      probs = pd.Series(self._sigmoid(raw_preds.to_numpy()), index=X.index)

      g = probs - y
      h = probs * (1.0 - probs)

      tree = self._grow(X, g, h, depth=0)
      self.trees.append(tree)

      tree_preds = pd.Series(
          [self._predict_one_tree(x, tree) for _, x in X.iterrows()],
          index=X.index,
      )
      raw_preds = raw_preds + self.learning_rate * tree_preds

    return self

  def predict_proba(self, X):
    X_reset = X.reset_index(drop=True)
    raw_preds = np.full(len(X_reset), self.base_score, dtype=float)

    for tree in self.trees:
      tree_preds = np.array([self._predict_one_tree(x, tree) for _, x in X_reset.iterrows()])
      raw_preds = raw_preds + self.learning_rate * tree_preds

    return pd.Series(self._sigmoid(raw_preds), index=X.index)

  def predict(self, X, threshold=0.5):
    probs = self.predict_proba(X)
    return (probs >= threshold).astype(int)
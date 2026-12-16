
import numpy as np


class SVM:
    def __init__(self, learning_rate=0.01, epochs=5000, C=1.0, epsilon=0.1):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.C = C
        self.epsilon = epsilon
        self.w = None
        self.b = 0.0
        self.y_mean = 0.0
        self.y_std = 1.0

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        self.y_mean = np.mean(y)
        self.y_std = np.std(y)

        if self.y_std == 0:
            self.y_std = 1.0

        y = (y - self.y_mean) / self.y_std

        n_samples, n_features = X.shape

        self.w = np.zeros(n_features)
        self.b = 0.0

        for _ in range(self.epochs):
            predictions = np.dot(X, self.w) + self.b
            errors = predictions - y

            outside_epsilon = np.abs(errors) > self.epsilon

            signs = np.sign(errors) * outside_epsilon

            dw = self.w + self.C * np.dot(X.T, signs) / n_samples
            db = self.C * np.sum(signs) / n_samples

            self.w -= self.learning_rate * dw
            self.b -= self.learning_rate * db

    def predict(self, X):
        X = np.asarray(X, dtype=float)

        predictions = np.dot(X, self.w) + self.b

        return predictions * self.y_std + self.y_mean


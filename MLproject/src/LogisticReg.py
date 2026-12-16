import numpy as np


class LogisticReg:

    def __init__(self, batch_size=16, learning_rate=0.03, epochs=100, seed=123, w=0.1, b=0.1):
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.seed = seed
        self.w = w
        self.b = b
        self.history = None

    def logloss(self, p, y):
        return -y * np.log(p) - (1 - y) * np.log(1 - p)

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def predict(self, X, threshold=0.5):
        p = self.pass_probability(X, self.w, self.b)
        return (p >= threshold).astype(int)

    def pass_probability(self, x, w, b):
        z = np.dot(x, w) + b
        return self.sigmoid(z)

    def gradients(self, X, y, w, b):
        p = self.pass_probability(X, w, b)
        error = p - y

        dw = np.dot(X.T, error) / len(y)
        db = np.mean(error)

        return dw, db

    def average_loss(self, X, y, w, b):
        p = self.pass_probability(X, w, b)
        p = np.clip(p, 1e-15, 1 - 1e-15)
        return np.mean(self.logloss(p, y))

    def fit(self, X, y, batch_size=None, learning_rate=None, epochs=None, seed=None, w=None, b=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        batch_size = self.batch_size if batch_size is None else batch_size
        learning_rate = self.learning_rate if learning_rate is None else learning_rate
        epochs = self.epochs if epochs is None else epochs
        seed = self.seed if seed is None else seed
        w = np.zeros(X.shape[1]) if w is None else np.array(w, dtype=float)
        b = self.b if b is None else b

        rng = np.random.default_rng(seed)

        loss_history = [self.average_loss(X, y, w, b)]
        parameter_history = [(w.copy(), b)]
        update_count = 0

        for _ in range(epochs):
            indices = rng.permutation(X.shape[0])

            for start in range(0, X.shape[0], batch_size):
                batch_ids = indices[start:start + batch_size]

                dw, db = self.gradients(
                    X[batch_ids],
                    y[batch_ids],
                    w, b
                )

                w -= learning_rate * dw
                b -= learning_rate * db
                update_count += 1

                loss_history.append(self.average_loss(X, y, w, b))
                parameter_history.append((w.copy(), b))

        self.w = w
        self.b = b
        self.history = {
            "w": w,
            "b": b,
            "loss_history": np.array(loss_history),
            "parameter_history": parameter_history,
            "updates": update_count,
        }
        return self.history


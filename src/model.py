import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    clipped = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def softmax(z: np.ndarray) -> np.ndarray:
    shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(np.clip(shifted, -500.0, 500.0))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def balanced_sample_weights(y: np.ndarray) -> np.ndarray:
    n_samples = len(y)
    n_pos = float(np.sum(y == 1))
    n_neg = float(n_samples - n_pos)
    w_pos = n_samples / (2.0 * max(n_pos, 1.0))
    w_neg = n_samples / (2.0 * max(n_neg, 1.0))
    return np.where(y == 1, w_pos, w_neg)


def weighted_log_loss(
    y_true: np.ndarray,
    probs: np.ndarray,
    sample_weights: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    l2: float,
) -> float:
    safe_p = np.clip(probs, 1e-12, 1.0 - 1e-12)
    bce = -(y_true * np.log(safe_p) + (1.0 - y_true) * np.log(1.0 - safe_p))
    penalty = 0.5 * l2 * (float(np.sum(w1 * w1)) + float(np.sum(w2 * w2)))
    return float(np.mean(bce * sample_weights) + penalty)


class AdaGradMLP:
    def __init__(
        self,
        hidden: int = 32,
        lr: float = 0.05,
        l2: float = 1e-4,
        epochs: int = 20,
        batch_size: int = 4096,
        eps: float = 1e-8,
        random_state: int = 42,
    ) -> None:
        self.hidden = hidden
        self.lr = lr
        self.l2 = l2
        self.epochs = epochs
        self.batch_size = batch_size
        self.eps = eps
        self.random_state = random_state
        self.W1: np.ndarray | None = None
        self.b1: np.ndarray | None = None
        self.W2: np.ndarray | None = None
        self.b2: float = 0.0
        self.loss_history: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray, verbose: bool = False) -> "AdaGradMLP":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        sample_w = balanced_sample_weights(y_arr)
        n_samples, n_features = X_arr.shape
        rng = np.random.default_rng(self.random_state)

        W1 = rng.normal(0.0, np.sqrt(2.0 / n_features), size=(n_features, self.hidden))
        b1 = np.zeros(self.hidden, dtype=np.float64)
        W2 = rng.normal(0.0, np.sqrt(1.0 / self.hidden), size=(self.hidden,))
        b2 = 0.0

        gW1 = np.zeros_like(W1)
        gb1 = np.zeros_like(b1)
        gW2 = np.zeros_like(W2)
        gb2 = 0.0
        history: list[float] = []

        for epoch in range(self.epochs):
            order = rng.permutation(n_samples)
            for start in range(0, n_samples, self.batch_size):
                idx = order[start : start + self.batch_size]
                xb, yb, sw = X_arr[idx], y_arr[idx], sample_w[idx]

                z1 = xb @ W1 + b1
                h = np.maximum(0.0, z1)
                preds = sigmoid(h @ W2 + b2)

                dz2 = (preds - yb) * sw / len(idx)
                dW2 = h.T @ dz2 + self.l2 * W2
                db2 = float(np.sum(dz2))
                dz1 = np.outer(dz2, W2) * (z1 > 0.0)
                dW1 = xb.T @ dz1 + self.l2 * W1
                db1 = np.sum(dz1, axis=0)

                gW1 += dW1 * dW1
                gb1 += db1 * db1
                gW2 += dW2 * dW2
                gb2 += db2 * db2

                W1 -= (self.lr / (np.sqrt(gW1) + self.eps)) * dW1
                b1 -= (self.lr / (np.sqrt(gb1) + self.eps)) * db1
                W2 -= (self.lr / (np.sqrt(gW2) + self.eps)) * dW2
                b2 -= (self.lr / (np.sqrt(gb2) + self.eps)) * db2

            full_h = np.maximum(0.0, X_arr @ W1 + b1)
            full_probs = sigmoid(full_h @ W2 + b2)
            loss = weighted_log_loss(y_arr, full_probs, sample_w, W1, W2, self.l2)
            history.append(loss)
            if verbose and (epoch == 0 or (epoch + 1) % 5 == 0 or epoch == self.epochs - 1):
                print(f"Epoch {epoch + 1:>2}/{self.epochs} | weighted log-loss: {loss:.5f}")

        self.W1 = W1
        self.b1 = b1
        self.W2 = W2
        self.b2 = b2
        self.loss_history = history
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.W1 is None or self.b1 is None or self.W2 is None:
            raise ValueError("Model must be fitted before calling predict_proba.")
        X_arr = np.asarray(X, dtype=np.float64)
        h = np.maximum(0.0, X_arr @ self.W1 + self.b1)
        pos = sigmoid(h @ self.W2 + self.b2)
        return np.column_stack([1.0 - pos, pos])

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    def explain_row(
        self,
        x_row: np.ndarray,
        feature_names: list[str],
        top_k: int = 3,
        raw_input: np.ndarray | None = None,
        projection: np.ndarray | None = None,
    ) -> list[dict]:
        if self.W1 is None or self.b1 is None or self.W2 is None:
            raise ValueError("Model must be fitted before calling explain_row.")
        values = np.asarray(x_row, dtype=np.float64).reshape(-1)
        z1 = values @ self.W1 + self.b1
        grad_x = ((z1 > 0.0) * self.W2) @ self.W1.T
        if raw_input is not None and projection is not None:
            raw_vals = np.asarray(raw_input, dtype=np.float64).reshape(-1)
            contributions = raw_vals * (grad_x @ projection)
        else:
            contributions = values * grad_x
        top_idx = np.argsort(np.abs(contributions))[::-1][:top_k]
        return [
            {
                "feature": feature_names[idx].replace("num__", "").replace("cat__", ""),
                "contribution": round(float(contributions[idx]), 4),
            }
            for idx in top_idx
        ]


class AdaGradSoftmax:
    def __init__(
        self,
        lr: float = 0.15,
        l2: float = 1e-4,
        epochs: int = 20,
        batch_size: int = 512,
        eps: float = 1e-8,
        random_state: int = 42,
    ) -> None:
        self.lr = lr
        self.l2 = l2
        self.epochs = epochs
        self.batch_size = batch_size
        self.eps = eps
        self.random_state = random_state
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None
        self.n_classes: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "AdaGradSoftmax":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=int)
        n_samples, n_features = X_arr.shape
        n_classes = int(np.max(y_arr)) + 1
        counts = np.bincount(y_arr, minlength=n_classes).astype(np.float64)
        class_w = n_samples / (n_classes * np.maximum(counts, 1.0))
        sample_w = class_w[y_arr]
        one_hot = np.eye(n_classes, dtype=np.float64)[y_arr]
        rng = np.random.default_rng(self.random_state)

        W = np.zeros((n_features, n_classes), dtype=np.float64)
        b = np.zeros(n_classes, dtype=np.float64)
        gW = np.zeros_like(W)
        gb = np.zeros_like(b)

        for _ in range(self.epochs):
            order = rng.permutation(n_samples)
            for start in range(0, n_samples, self.batch_size):
                idx = order[start : start + self.batch_size]
                xb = X_arr[idx]
                yb = one_hot[idx]
                sw = sample_w[idx][:, None]
                probs = softmax(xb @ W + b)
                diff = (probs - yb) * sw / len(idx)
                dW = xb.T @ diff + self.l2 * W
                db = np.sum(diff, axis=0)
                gW += dW * dW
                gb += db * db
                W -= (self.lr / (np.sqrt(gW) + self.eps)) * dW
                b -= (self.lr / (np.sqrt(gb) + self.eps)) * db

        self.W = W
        self.b = b
        self.n_classes = n_classes
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.W is None or self.b is None:
            raise ValueError("Model must be fitted before calling predict_proba.")
        X_arr = np.asarray(X, dtype=np.float64)
        return softmax(X_arr @ self.W + self.b)

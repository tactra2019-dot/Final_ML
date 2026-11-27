import numpy as np

from common.io import write_json


def step(method, parameter, gradient, rate, state=None, momentum=0.9, rho=0.9,
         beta1=0.9, beta2=0.999, epsilon=1e-8):
    """Apply one update. Full, single-sample and mini-batch GD differ in gradient scope."""
    state = {} if state is None else state
    if method in {"batch_gd", "sgd", "mini_batch_sgd"}:
        return parameter - rate * gradient, {}
    if method == "momentum":
        velocity = momentum * state.get("velocity", 0) - rate * gradient
        return parameter + velocity, {"velocity": velocity}
    if method == "rmsprop":
        mean_square = rho * state.get("mean_square", 0) + (1 - rho) * gradient ** 2
        return parameter - rate * gradient / np.sqrt(mean_square + epsilon), {"mean_square": mean_square}
    if method == "adam":
        t = state.get("t", 0) + 1
        mean = beta1 * state.get("mean", 0) + (1 - beta1) * gradient
        square = beta2 * state.get("square", 0) + (1 - beta2) * gradient ** 2
        corrected_mean = mean / (1 - beta1 ** t)
        corrected_square = square / (1 - beta2 ** t)
        updated = parameter - rate * corrected_mean / (np.sqrt(corrected_square) + epsilon)
        return updated, {"t": t, "mean": mean, "square": square,
                         "corrected_mean": corrected_mean, "corrected_square": corrected_square}
    raise ValueError(f"Unknown update rule {method}")


def demonstrate(out):
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([2.0, 3.0, 5.0, 7.0])
    batches = {"batch_gd": [[0, 1, 2, 3]] * 2, "sgd": [[0], [1]],
               **{method: [[0, 1], [2, 3]] for method in ("mini_batch_sgd", "momentum", "rmsprop", "adam")}}
    updates = {}
    for method, groups in batches.items():
        weight, state = 0.5, None
        updates[method] = []
        for indices in groups:
            features, labels = x[indices], y[indices]
            gradient = float(np.mean((weight * features - labels) * features))
            updated, state = step(method, weight, gradient, 0.05, state)
            updates[method].append({"indices": indices, "previous_weight": weight,
                                    "gradient": gradient, "updated_weight": updated, "state": state})
            weight = updated
    write_json(out / "optimizer_update_examples.json", {
        "loss": "mean of 0.5 * (weight * x - y)^2", "x": x.tolist(), "y": y.tolist(),
        "learning_rate": 0.05, "momentum": 0.9, "rho": 0.9, "beta1": 0.9,
        "beta2": 0.999, "epsilon": 1e-8, "updates": updates,
    })

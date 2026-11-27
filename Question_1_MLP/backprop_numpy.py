import numpy as np
import pandas as pd

from common.io import write_csv, write_json


def initialize(n_inputs, n_hidden, n_outputs, seed):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0, 1 / np.sqrt(n_inputs), (n_inputs, n_hidden)),
        "b1": np.zeros(n_hidden),
        "W2": rng.normal(0, 1 / np.sqrt(n_hidden), (n_hidden, n_outputs)),
        "b2": np.zeros(n_outputs),
    }


def forward(x, p):
    z1 = x @ p["W1"] + p["b1"]
    a1 = np.tanh(z1)
    logits = a1 @ p["W2"] + p["b2"]
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_prob = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return {"z1": z1, "a1": a1, "logits": logits, "log_prob": log_prob,
            "probabilities": np.exp(log_prob)}


def cross_entropy(cache, labels):
    return float(-cache["log_prob"][np.arange(len(labels)), labels].mean())


def backward(x, labels, p, cache):
    # For softmax plus cross-entropy, the logit derivative is (p - one_hot) / n.
    dz2 = cache["probabilities"].copy()
    dz2[np.arange(len(labels)), labels] -= 1
    dz2 /= len(labels)
    da1 = dz2 @ p["W2"].T
    dz1 = da1 * (1 - cache["a1"] ** 2)
    return {"W1": x.T @ dz1, "b1": dz1.sum(axis=0),
            "W2": cache["a1"].T @ dz2, "b2": dz2.sum(axis=0)}


def gradient_check(x, labels, p, delta=1e-5, tolerance=1e-7):
    analytical = backward(x, labels, p, forward(x, p))
    results = {}
    for key, values in p.items():
        numerical = np.zeros_like(values)
        for index in np.ndindex(values.shape):
            original = values[index]
            try:
                values[index] = original + delta
                plus = cross_entropy(forward(x, p), labels)
                values[index] = original - delta
                minus = cross_entropy(forward(x, p), labels)
                numerical[index] = (plus - minus) / (2 * delta)
            finally:
                values[index] = original
        difference = numerical - analytical[key]
        relative = np.linalg.norm(difference) / max(
            1e-12, np.linalg.norm(numerical) + np.linalg.norm(analytical[key]))
        results[key] = {"relative_l2_error": float(relative),
                        "max_absolute_error": float(np.max(np.abs(difference))),
                        "analytical": analytical[key].tolist(), "numerical": numerical.tolist(),
                        "passed": bool(np.allclose(numerical, analytical[key], atol=tolerance, rtol=tolerance))}
    return {"passed": all(row["passed"] for row in results.values()),
            "delta": delta, "tolerance": tolerance, "parameters": results}


def update(p, gradients, rate):
    return {key: value - rate * gradients[key] for key, value in p.items()}


def lists(values):
    return {key: value.tolist() for key, value in values.items()}


def demonstrate(out):
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype="float64")
    labels = np.array([0, 1, 1, 0])
    seed, rate, steps = 17, 0.5, 600
    p = initialize(2, 4, 2, seed)
    cache = forward(x, p)
    gradients = backward(x, labels, p, cache)
    updated = update(p, gradients, rate)
    check = gradient_check(x, labels, p)
    write_json(out / "gradient_check_results.json", check)
    if not check["passed"]:
        raise RuntimeError("Numerical and analytical backpropagation gradients disagree")
    first_loss = cross_entropy(cache, labels)
    history = [{"step": 0, "loss": first_loss}]
    trained = p
    for step in range(1, steps + 1):
        trained = update(trained, backward(x, labels, trained, forward(x, trained)), rate)
        history.append({"step": step, "loss": cross_entropy(forward(x, trained), labels)})
    if history[-1]["loss"] >= first_loss:
        raise RuntimeError("Backpropagation demo did not decrease loss")
    write_csv(out / "backpropagation_training.csv", pd.DataFrame(history))
    write_json(out / "backpropagation_example.json", {
        "dataset": "XOR truth table used for the educational numerical example",
        "seed": seed, "learning_rate": rate, "x": x.tolist(), "labels": labels.tolist(),
        "initial_parameters": lists(p), "forward": lists(cache), "loss": first_loss,
        "gradients": lists(gradients), "updated_parameters": lists(updated),
        "loss_after_one_update": history[1]["loss"], "steps": steps, "final_loss": history[-1]["loss"],
        "final_predictions": forward(x, trained)["probabilities"].argmax(axis=1).tolist(),
    })

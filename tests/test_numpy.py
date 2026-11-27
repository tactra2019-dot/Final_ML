import numpy as np
import pytest

from common.io import load_json
from Question_1_MLP import backprop_numpy, optimizer_math


def test_all_gradients_and_xor_loss(tmp_path):
    backprop_numpy.demonstrate(tmp_path)
    check = load_json(tmp_path / "gradient_check_results.json")
    demo = load_json(tmp_path / "backpropagation_example.json")
    assert check["passed"]
    assert set(check["parameters"]) == {"W1", "b1", "W2", "b2"}
    assert max(row["max_absolute_error"] for row in check["parameters"].values()) < 1e-7
    assert demo["final_loss"] < demo["loss"]
    assert demo["final_predictions"] == demo["labels"]


def test_large_logits_cross_entropy_is_finite():
    p = backprop_numpy.initialize(2, 4, 2, 17)
    p["b2"][:] = [1e4, -1e4]
    cache = backprop_numpy.forward(np.ones((2, 2)), p)
    np.testing.assert_allclose(cache["probabilities"].sum(axis=1), 1.0)
    assert np.isfinite(backprop_numpy.cross_entropy(cache, np.array([0, 1])))


@pytest.mark.parametrize("method", ["batch_gd", "sgd", "mini_batch_sgd"])
def test_gradient_descent_update(method):
    result, state = optimizer_math.step(method, 3.0, 2.0, 0.1)
    assert result == pytest.approx(2.8)
    assert state == {}


def test_momentum_two_steps():
    first, state = optimizer_math.step("momentum", 3.0, 2.0, 0.1)
    second, state = optimizer_math.step("momentum", first, -1.0, 0.1, state)
    assert first == pytest.approx(2.8)
    assert state["velocity"] == pytest.approx(-0.08)
    assert second == pytest.approx(2.72)


def test_rmsprop_two_steps():
    first, state = optimizer_math.step("rmsprop", 2.0, 3.0, 0.1, rho=0.8)
    assert state["mean_square"] == pytest.approx(1.8)
    second, state = optimizer_math.step("rmsprop", first, 0.5, 0.1, state, rho=0.8)
    assert state["mean_square"] == pytest.approx(1.49)
    assert second == pytest.approx(first - 0.05 / np.sqrt(1.49 + 1e-8))


def test_adam_bias_correction_two_steps():
    first, state = optimizer_math.step("adam", 2.0, 3.0, 0.1)
    assert state["corrected_mean"] == pytest.approx(3)
    assert state["corrected_square"] == pytest.approx(9)
    assert first == pytest.approx(1.9)
    second, state = optimizer_math.step("adam", first, -2.0, 0.1, state)
    mean = (0.9 * 0.3 - 0.2) / (1 - 0.9 ** 2)
    square = (0.999 * 0.009 + 0.004) / (1 - 0.999 ** 2)
    assert state["t"] == 2
    assert state["corrected_mean"] == pytest.approx(mean)
    assert state["corrected_square"] == pytest.approx(square)
    assert second == pytest.approx(first - 0.1 * mean / (np.sqrt(square) + 1e-8))


@pytest.mark.parametrize("method", ["adam", "rmsprop"])
def test_adaptive_updates_at_zero_and_tiny_gradient(method):
    parameter = np.array([2.0, 2.0])
    result, _ = optimizer_math.step(method, parameter, np.array([0.0, 1e-100]), 0.1)
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(parameter, result)

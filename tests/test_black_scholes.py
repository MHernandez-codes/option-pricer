import numpy as np
import pytest
from pricer.black_scholes import bs_price


def test_known_values():
    # Textbook example (Hull, Options, Futures, and Other Derivatives):
    # S=42, K=40, T=0.5, r=10%, sigma=20% -> call ≈ 4.76, put ≈ 0.81
    assert bs_price(42, 40, 0.5, 0.10, 0.20, "call") == pytest.approx(4.76, abs=0.01)
    assert bs_price(42, 40, 0.5, 0.10, 0.20, "put") == pytest.approx(0.81, abs=0.01)


def test_put_call_parity():
    # C - P = S - K * e^(-rT) must always hold
    S, K, T, r, sigma = 100, 105, 1.0, 0.05, 0.25
    call = bs_price(S, K, T, r, sigma, "call")
    put = bs_price(S, K, T, r, sigma, "put")
    assert call - put == pytest.approx(S - K * np.exp(-r * T))


def test_invalid_option_type():
    with pytest.raises(ValueError):
        bs_price(100, 100, 1.0, 0.05, 0.2, "banana")

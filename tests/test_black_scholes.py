import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from optionlab.black_scholes import (
    get_bs_info,
    get_d1,
    get_d2,
    get_delta,
    get_gamma,
    get_implied_vol,
    get_itm_probability,
    get_probability_of_touch,
    get_rho,
    get_theta,
    get_vega,
)

S0 = 100.0
RATE = 0.05
VOL = 0.3
YEARS = 60 / 365


def test_put_delta_retains_the_normal_tail():
    strikes = np.array([80.0, 85.0])
    d1 = get_d1(100.0, strikes, 0.03, 0.02, 1.0, 0.01)
    expected = -np.exp(-0.01) * ndtr(-d1)
    np.testing.assert_allclose(
        get_delta("put", d1, 1.0, 0.01), expected, rtol=1e-12, atol=0
    )
    info = get_bs_info(100.0, strikes, 0.03, 0.02, 1.0, 0.01)
    np.testing.assert_allclose(info.put_delta, expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("y", [0.0, 0.03])
@pytest.mark.parametrize("strike", [80.0, 100.0, 120.0])
def test_put_call_parity(strike, y):
    bs = get_bs_info(S0, strike, RATE, VOL, YEARS, y)

    parity = S0 * np.exp(-y * YEARS) - strike * np.exp(-RATE * YEARS)

    assert bs.call_price - bs.put_price == pytest.approx(parity)


@pytest.mark.parametrize("vol", [VOL, 0.0])
def test_itm_probabilities_sum_to_one_with_dividend_yield(vol):
    bs = get_bs_info(S0, 100.0, RATE, vol, YEARS, 0.03)

    assert bs.call_itm_prob + bs.put_itm_prob == pytest.approx(1.0)


def test_itm_probability_is_undiscounted_risk_neutral_probability():
    y = 0.20
    d2 = get_d2(S0, 100.0, RATE, VOL, 1.0, y)

    assert get_itm_probability("call", d2, 1.0, y) == pytest.approx(ndtr(d2))
    assert get_itm_probability("put", d2, 1.0, y) == pytest.approx(ndtr(-d2))


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_implied_vol_round_trip(option_type):
    bs = get_bs_info(S0, 105.0, RATE, VOL, YEARS)
    price = bs.call_price if option_type == "call" else bs.put_price

    implied_vol = get_implied_vol(option_type, float(price), S0, 105.0, RATE, YEARS)

    assert implied_vol == pytest.approx(VOL, abs=1e-4)


def test_implied_vol_clamps_at_upper_bound():
    # Quote far above any Black-Scholes price for vol <= 1.0
    assert get_implied_vol("call", 50.0, S0, 100.0, RATE, 30 / 365) == 1.0


def test_implied_vol_clamps_at_lower_bound():
    # Deep ITM call quoted below its minimum theoretical value
    assert get_implied_vol("call", 51.0, S0, 50.0, RATE, 0.5) == 0.001


def test_standalone_getters_match_get_bs_info():
    x = 105.0
    y = 0.02
    bs = get_bs_info(S0, x, RATE, VOL, YEARS, y)
    d1 = get_d1(S0, x, RATE, VOL, YEARS, y)
    d2 = get_d2(S0, x, RATE, VOL, YEARS, y)

    assert get_delta("call", d1, YEARS, y) == pytest.approx(bs.call_delta)
    assert get_delta("put", d1, YEARS, y) == pytest.approx(bs.put_delta)
    assert get_gamma(S0, VOL, YEARS, d1, y) == pytest.approx(bs.gamma)
    assert get_vega(S0, YEARS, d1, y) == pytest.approx(bs.vega)
    assert get_theta("call", S0, x, RATE, VOL, YEARS, d1, d2, y) == pytest.approx(
        bs.call_theta
    )
    assert get_theta("put", S0, x, RATE, VOL, YEARS, d1, d2, y) == pytest.approx(
        bs.put_theta
    )
    assert get_rho("call", x, RATE, YEARS, d2) == pytest.approx(bs.call_rho)
    assert get_rho("put", x, RATE, YEARS, d2) == pytest.approx(bs.put_rho)
    assert get_itm_probability("call", d2, YEARS, y) == pytest.approx(bs.call_itm_prob)
    assert get_itm_probability("put", d2, YEARS, y) == pytest.approx(bs.put_itm_prob)


def test_probability_of_touch_itm_is_certain():
    assert get_probability_of_touch("call", S0, 90.0, RATE, VOL, YEARS) == 1.0
    assert get_probability_of_touch("put", S0, 110.0, RATE, VOL, YEARS) == 1.0


def test_probability_of_touch_otm_in_unit_interval():
    call_touch = get_probability_of_touch("call", S0, 110.0, RATE, VOL, YEARS)
    put_touch = get_probability_of_touch("put", S0, 90.0, RATE, VOL, YEARS)

    assert 0.0 < call_touch < 1.0
    assert 0.0 < put_touch < 1.0


@pytest.mark.parametrize(
    "option_type, strikes, rate, dividend_yield",
    [
        ("call", [104.5, 105.0, 105.5], 0.05, 0.0),
        ("put", [94.5, 95.0, 95.5], 0.0, 0.05),
    ],
)
def test_probability_of_touch_at_low_volatility(
    option_type, strikes, rate, dividend_yield
):
    """The two terms of the closed form overflow and underflow separately."""
    vol = 0.0025
    drift = rate - dividend_yield - vol**2 / 2

    def first_passage(strike):
        # Integrate the first-passage density of the log-price over one year.
        b = np.log(strike / S0)
        mean, width = b / drift, vol / abs(drift)
        return quad(
            lambda t: abs(b)
            / (vol * np.sqrt(2 * np.pi * t**3))
            * np.exp(-((b - drift * t) ** 2) / (2 * vol**2 * t)),
            max(mean - 12 * width, 1e-9),
            1.0,
            epsabs=1e-13,
            limit=200,
        )[0]

    expected = [first_passage(strike) for strike in strikes]
    args = (rate, vol, 1.0, dividend_yield)
    field = f"{option_type}_prob_of_touch"

    np.testing.assert_allclose(
        get_probability_of_touch(option_type, S0, np.array(strikes), *args),
        expected,
        rtol=1e-8,
    )
    np.testing.assert_allclose(
        getattr(get_bs_info(S0, np.array(strikes), *args), field), expected, rtol=1e-8
    )
    for strike, value in zip(strikes, expected):
        assert get_probability_of_touch(
            option_type, S0, strike, *args
        ) == pytest.approx(value, rel=1e-8)
        assert getattr(get_bs_info(S0, strike, *args), field) == pytest.approx(
            value, rel=1e-8
        )


@pytest.mark.parametrize("rate", [0.05, 0.0])
def test_probability_of_touch_put_with_zero_strike(rate):
    args = (rate, VOL, YEARS, 0.0)

    assert get_probability_of_touch("put", S0, 0.0, *args) == 0.0
    np.testing.assert_array_equal(
        get_probability_of_touch("put", S0, np.array([0.0, S0]), *args), [0.0, 1.0]
    )


def test_probability_of_touch_matches_get_bs_info():
    bs = get_bs_info(S0, 110.0, RATE, VOL, YEARS)

    assert get_probability_of_touch("call", S0, 110.0, RATE, VOL, YEARS) == (
        pytest.approx(bs.call_prob_of_touch)
    )


@pytest.mark.parametrize("y", [0.0, 0.03])
def test_probability_of_touch_accepts_array_of_strikes(y):
    # Strikes on both sides of spot, plus one exactly at spot.
    strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    bs = get_bs_info(S0, strikes, RATE, VOL, YEARS, y)

    call_touch = get_probability_of_touch("call", S0, strikes, RATE, VOL, YEARS, y)
    put_touch = get_probability_of_touch("put", S0, strikes, RATE, VOL, YEARS, y)

    assert call_touch.shape == strikes.shape
    assert put_touch.shape == strikes.shape
    assert call_touch == pytest.approx(bs.call_prob_of_touch)
    assert put_touch == pytest.approx(bs.put_prob_of_touch)
    # ITM strikes are certain, OTM strikes are strictly between 0 and 1.
    assert list(call_touch[:3]) == [1.0, 1.0, 1.0]
    assert list(put_touch[2:]) == [1.0, 1.0, 1.0]
    assert np.all((call_touch[3:] > 0.0) & (call_touch[3:] < 1.0))
    assert np.all((put_touch[:2] > 0.0) & (put_touch[:2] < 1.0))


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_probability_of_touch_array_matches_scalar_calls(option_type):
    strikes = np.array([85.0, 100.0, 115.0])

    expected = [
        get_probability_of_touch(option_type, S0, float(k), RATE, VOL, YEARS)
        for k in strikes
    ]

    actual = get_probability_of_touch(option_type, S0, strikes, RATE, VOL, YEARS)

    assert actual == pytest.approx(expected)


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_probability_of_touch_scalar_input_returns_float(option_type):
    for strike in (90.0, 100.0, 110.0):
        result = get_probability_of_touch(option_type, S0, strike, RATE, VOL, YEARS)

        assert isinstance(result, float)


def test_probability_of_touch_skips_formula_for_reached_strikes():
    # Low volatility makes the formula overflow for strikes that are already
    # touched; those must come back as 1.0 without evaluating it.
    with np.errstate(all="raise"):
        result = get_probability_of_touch(
            "put", 100.0, np.array([100.0, 200.0]), 0.05, 0.001, 0.5
        )

    np.testing.assert_array_equal(result, [1.0, 1.0])


@pytest.mark.parametrize(
    "option_type, rate, yield_, expected",
    [
        ("call", 0.1, 0, [1, 1, 1, 0]),
        ("put", 0, 0.1, [0, 1, 1, 1]),
    ],
)
def test_probability_of_touch_at_zero_volatility(option_type, rate, yield_, expected):
    strikes = np.array([85.0, 95.0, 105.0, 115.0])
    np.testing.assert_array_equal(
        get_probability_of_touch(option_type, 100, strikes, rate, 0, 1, yield_),
        expected,
    )
    for strike, probability in zip(strikes, expected):
        assert (
            get_probability_of_touch(
                option_type, 100, float(strike), rate, 0, 1, yield_
            )
            == probability
        )


def test_probability_of_touch_at_expiry():
    strikes = np.array([95.0, 100.0, 105.0])
    with np.errstate(divide="raise", invalid="raise"):
        call = get_probability_of_touch("call", 100, strikes, 0.03, 0.2, 0)
        put = get_probability_of_touch("put", 100, strikes, 0.03, 0.2, 0)
    np.testing.assert_array_equal(call, [1, 1, 0])
    np.testing.assert_array_equal(put, [0, 1, 1])


def test_probability_of_touch_invalid_option_type_raises():
    with pytest.raises(ValueError):
        get_probability_of_touch("straddle", S0, 100.0, RATE, VOL, YEARS)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        get_probability_of_touch(
            "straddle", S0, np.array([90.0, 110.0]), RATE, VOL, YEARS  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(("option_type", "strike"), [("call", 120.0), ("put", 80.0)])
def test_probability_of_touch_matches_first_passage_distribution(option_type, strike):
    # Independent reflection-principle form for log(S_t / S_0), which follows
    # Brownian motion with drift r - y - vol**2 / 2 under the risk-neutral measure.
    years = 1.0
    rate = 0.15
    y = 0.03
    vol = 0.20
    drift = rate - y - 0.5 * vol * vol
    barrier = abs(np.log(strike / S0))
    sigma_time = vol * np.sqrt(years)

    if option_type == "call":
        expected = ndtr((drift * years - barrier) / sigma_time) + np.exp(
            2.0 * drift * barrier / (vol * vol)
        ) * ndtr((-drift * years - barrier) / sigma_time)
    else:
        expected = ndtr((-drift * years - barrier) / sigma_time) + np.exp(
            -2.0 * drift * barrier / (vol * vol)
        ) * ndtr((drift * years - barrier) / sigma_time)

    actual = get_probability_of_touch(option_type, S0, strike, rate, vol, years, y)

    assert actual == pytest.approx(expected)


def test_invalid_option_type_raises():
    d1 = get_d1(S0, 105.0, RATE, VOL, YEARS)
    d2 = get_d2(S0, 105.0, RATE, VOL, YEARS)

    with pytest.raises(ValueError):
        get_delta("stock", d1, YEARS)

    with pytest.raises(ValueError):
        get_theta("stock", S0, 105.0, RATE, VOL, YEARS, d1, d2)

    with pytest.raises(ValueError):
        get_rho("stock", 105.0, RATE, YEARS, d2)

    with pytest.raises(ValueError):
        get_itm_probability("stock", d2, YEARS)

    with pytest.raises(ValueError):
        get_probability_of_touch("stock", S0, 105.0, RATE, VOL, YEARS)


def test_get_bs_info_vectorized_strikes():
    strikes = np.array([90.0, 100.0, 110.0])

    bs_vec = get_bs_info(S0, strikes, RATE, VOL, YEARS)

    for i, strike in enumerate(strikes):
        bs_scalar = get_bs_info(S0, float(strike), RATE, VOL, YEARS)

        assert bs_vec.call_price[i] == pytest.approx(bs_scalar.call_price)
        assert bs_vec.put_price[i] == pytest.approx(bs_scalar.put_price)
        assert bs_vec.call_delta[i] == pytest.approx(bs_scalar.call_delta)
        assert bs_vec.gamma[i] == pytest.approx(bs_scalar.gamma)
        assert bs_vec.call_prob_of_touch[i] == pytest.approx(
            bs_scalar.call_prob_of_touch
        )
        assert bs_vec.put_prob_of_touch[i] == pytest.approx(bs_scalar.put_prob_of_touch)


@pytest.mark.parametrize(
    ("s", "strike", "vol"),
    [
        (-37.63, 10.0, 40.0),
        (0.0, 10.0, 40.0),
        (18.27, 0.0, 0.25),
        (18.27, -20.0, 0.25),
        (18.27, 20.0, float("nan")),
        (18.27, 20.0, float("inf")),
        (18.27, 20.0, -0.25),
    ],
)
def test_get_bs_info_rejects_values_outside_model_domain(s, strike, vol):
    with pytest.raises(ValueError):
        get_bs_info(s, strike, RATE, vol, YEARS)

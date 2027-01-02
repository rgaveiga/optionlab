"""
This module defines functions that calculate quantities, such as option prices
and the Greeks, related to the Black-Scholes model.
"""

from __future__ import division

from math import erf, exp as scalar_exp, log as scalar_log, sqrt as scalar_sqrt
from typing import cast

from scipy import optimize
from scipy.special import log_ndtr, ndtr
from numpy import (
    asarray,
    exp,
    inf,
    isfinite,
    isscalar,
    maximum,
    minimum,
    ndim,
    ones_like,
    pi,
    where,
    zeros_like,
)
from numpy.lib.scimath import log, sqrt

from optionlab.models import BlackScholesInfo, OptionType, FloatOrNdarray


def _exp_ndtr(a: FloatOrNdarray, b: FloatOrNdarray) -> FloatOrNdarray:
    """
    Return exp(a) * N(b), a term of the probability of touch, without overflow.

    At low volatility exp(a) can overflow while N(b) underflows, although their
    product is a probability. The cap at 1 only affects strikes already reached,
    whose values are discarded.
    """
    # N(-inf) is zero whatever exp(a) is, as for a strike of zero.
    exponent = where(b == -inf, -inf, a + log_ndtr(b))
    return exp(minimum(exponent, 0.0))


def get_bs_info(
    s: float,
    x: FloatOrNdarray,
    r: float,
    vol: float,
    years_to_maturity: float,
    y: float = 0.0,
) -> BlackScholesInfo:
    """
    Provides information about call and put options calculated using the Black-Scholes
    formula.

    The ITM and touch fields are risk-neutral probabilities. In particular,
    `call_itm_prob` and `put_itm_prob` are `N(d2)` and `N(-d2)`, respectively.
    The touch fields are continuously monitored first-passage probabilities, not
    discounted barrier-option values or probabilities of profit.

    ### Parameters

    `s`: stock price.

    `x`: strike price(s).

    `r`: annualized risk-free interest rate.

    `vol`: annualized volatility.

    `years_to_maturity`: time remaining to maturity, in years.

    `y`: annualized dividend yield.

    ### Returns

    Information calculated using the Black-Scholes formula.
    """

    strike = asarray(x)
    if not isfinite(s) or s <= 0 or not isfinite(strike).all() or (strike <= 0).any():
        raise ValueError("Stock and strike prices must be finite and greater than zero")
    if not isfinite(vol) or vol < 0:
        raise ValueError("Volatility must be finite and non-negative")

    if vol == 0 or years_to_maturity == 0:
        # At the deterministic kink Greeks do not exist. Report that limitation
        # explicitly instead of returning NaNs or inventing finite derivatives.
        dy, dr = exp(-y * years_to_maturity), exp(-r * years_to_maturity)
        difference = s * dy - strike * dr
        if (difference == 0).any():
            raise ValueError(
                "Greeks are undefined at a deterministic option payoff kink; disable greeks"
            )
        itm = (difference > 0).astype(float)
        zero = zeros_like(difference)
        terminal = s * exp((r - y) * years_to_maturity)
        return BlackScholesInfo(
            call_price=maximum(difference, 0.0),
            put_price=maximum(-difference, 0.0),
            call_delta=dy * itm,
            put_delta=dy * (itm - 1),
            gamma=zero,
            vega=zero,
            call_theta=(y * s * dy - r * strike * dr) * itm,
            put_theta=(r * strike * dr - y * s * dy) * (1 - itm),
            call_rho=strike * years_to_maturity * dr * itm / 100,
            put_rho=-strike * years_to_maturity * dr * (1 - itm) / 100,
            call_itm_prob=itm,
            put_itm_prob=1 - itm,
            call_prob_of_touch=(maximum(s, terminal) >= strike).astype(float),
            put_prob_of_touch=(-maximum(-s, -terminal) <= strike).astype(float),
        )

    sqrt_time = sqrt(years_to_maturity)
    discount_y = exp(-y * years_to_maturity)
    discount_r = exp(-r * years_to_maturity)
    dividend_adjusted_spot = s * discount_y

    mu = (r - y - 0.5 * vol * vol) / (vol * vol)
    # A pure first-passage probability has no payoff discount rate. Setting the
    # Laplace-transform parameter to zero reduces lambda to abs(mu); r remains
    # present in the risk-neutral drift above.
    lam = abs(mu)
    sigma = vol * sqrt_time
    log_moneyness = log(x / s)
    z = log_moneyness / sigma + lam * sigma
    touch_high = (mu + lam) * log_moneyness
    touch_low = (mu - lam) * log_moneyness

    call_prob_of_touch_value = _exp_ndtr(touch_high, -z) + _exp_ndtr(
        touch_low, 2.0 * lam * sigma - z
    )
    put_prob_of_touch_value = _exp_ndtr(touch_high, z) + _exp_ndtr(
        touch_low, z - 2.0 * lam * sigma
    )

    if isscalar(x):
        scalar_x = cast(float, x)
        call_prob_of_touch = 1.0 if s >= scalar_x else call_prob_of_touch_value
        put_prob_of_touch = 1.0 if s <= scalar_x else put_prob_of_touch_value
    else:
        call_prob_of_touch = where(s >= x, 1.0, call_prob_of_touch_value)
        put_prob_of_touch = where(s <= x, 1.0, put_prob_of_touch_value)
    del log_moneyness, z, touch_high, touch_low
    del call_prob_of_touch_value, put_prob_of_touch_value

    d1 = (log(s / x) + (r - y + vol * vol / 2.0) * years_to_maturity) / sigma
    d2 = d1 - sigma

    pdf_d1 = exp(-0.5 * d1 * d1) / sqrt(2.0 * pi)
    gamma = discount_y * pdf_d1 / (s * sigma)
    vega = dividend_adjusted_spot * pdf_d1 * sqrt_time / 100
    theta_decay = dividend_adjusted_spot * vol * pdf_d1 / (2.0 * sqrt_time)
    del pdf_d1

    cdf_d1, cdf_minus_d1 = ndtr(d1), ndtr(-d1)
    call_itm_prob, put_itm_prob = ndtr(d2), ndtr(-d2)
    del d1, d2

    discounted_strike = x * discount_r
    put_theta = -(
        theta_decay
        - r * discounted_strike * put_itm_prob
        + y * dividend_adjusted_spot * cdf_minus_d1
    )
    call_theta = -(
        theta_decay
        + r * discounted_strike * call_itm_prob
        - y * dividend_adjusted_spot * cdf_d1
    )
    del theta_decay
    call_price = dividend_adjusted_spot * cdf_d1 - discounted_strike * call_itm_prob
    put_price = discounted_strike * put_itm_prob - dividend_adjusted_spot * cdf_minus_d1
    del discounted_strike
    call_delta = discount_y * cdf_d1
    put_delta = -discount_y * cdf_minus_d1
    del cdf_d1, cdf_minus_d1
    call_rho = x * years_to_maturity * discount_r / 100 * call_itm_prob
    put_rho = -x * years_to_maturity * discount_r / 100 * put_itm_prob

    return BlackScholesInfo(
        call_price=call_price,
        put_price=put_price,
        call_delta=call_delta,
        put_delta=put_delta,
        call_theta=call_theta,
        put_theta=put_theta,
        gamma=gamma,
        vega=vega,
        call_rho=call_rho,
        put_rho=put_rho,
        call_itm_prob=call_itm_prob,
        put_itm_prob=put_itm_prob,
        call_prob_of_touch=call_prob_of_touch,
        put_prob_of_touch=put_prob_of_touch,
    )


def get_option_price(
    option_type: OptionType,
    s0: FloatOrNdarray,
    x: FloatOrNdarray,
    r: float,
    years_to_maturity: float,
    d1: FloatOrNdarray,
    d2: FloatOrNdarray,
    y: float = 0.0,
) -> FloatOrNdarray:
    """
    Returns the price of an option.

    ### Parameters

    `option_type`: either *'call'* or *'put'*.

    `s0`: spot price(s) of the underlying asset.

    `x`: strike price(s).

    `r`: annualize risk-free interest rate.

    `years_to_maturity`: time remaining to maturity, in years.

    `d1`: `d1` in Black-Scholes formula.

    `d2`: `d2` in Black-Scholes formula.

    `y`: annualized dividend yield.

    ### Returns

    Option price(s).
    """

    s = s0 * exp(-y * years_to_maturity)

    if option_type == "call":
        return s * ndtr(d1) - x * exp(-r * years_to_maturity) * ndtr(d2)
    elif option_type == "put":
        return x * exp(-r * years_to_maturity) * ndtr(-d2) - s * ndtr(-d1)
    else:
        raise ValueError("Option type must be either 'call' or 'put'!")


def get_delta(
    option_type: OptionType,
    d1: FloatOrNdarray,
    years_to_maturity: float,
    y: float = 0.0,
) -> FloatOrNdarray:
    """
    Returns the option's Greek Delta.

    ### Parameters

    `option_type`: either *'call'* or *'put'*.

    `d1`: `d1` in Black-Scholes formula.

    `years_to_maturity`: time remaining to maturity, in years.

    `y`: annualized dividend yield.

    ### Returns

    Option's Greek Delta.
    """

    yfac = exp(-y * years_to_maturity)

    if option_type == "call":
        return yfac * ndtr(d1)
    elif option_type == "put":
        return -yfac * ndtr(-d1)
    else:
        raise ValueError("Option must be either 'call' or 'put'!")


def get_gamma(
    s0: float,
    vol: float,
    years_to_maturity: float,
    d1: FloatOrNdarray,
    y: float = 0.0,
) -> FloatOrNdarray:
    """
    Returns the option's Greek Gamma.

    ### Parameters

    `s0`: spot price of the underlying asset.

    `vol`: annualized volatitily.

    `years_to_maturity`: time remaining to maturity, in years.

    `d1`: `d1` in Black-Scholes formula.

    `y`: annualized divident yield.

    ### Returns

    Option's Greek Gamma.
    """

    yfac = exp(-y * years_to_maturity)

    cdf_d1_prime = exp(-0.5 * d1 * d1) / sqrt(2.0 * pi)

    return yfac * cdf_d1_prime / (s0 * vol * sqrt(years_to_maturity))


def get_theta(
    option_type: OptionType,
    s0: float,
    x: FloatOrNdarray,
    r: float,
    vol: float,
    years_to_maturity: float,
    d1: FloatOrNdarray,
    d2: FloatOrNdarray,
    y: float = 0.0,
) -> FloatOrNdarray:
    """
    Returns the option's Greek Theta.

    ### Parameters

    `option_type`: either *'call'* or *'put'*.

    `s0`: spot price of the underlying asset.

    `x`: strike price(s).

    `r`: annualized risk-free interest rate.

    `vol`: annualized volatility.

    `years_to_maturity`: time remaining to maturity, in years.

    `d1`: `d1` in Black-Scholes formula.

    `d2`: `d2` in Black-Scholes formula.

    `y`: annualized dividend yield.

    ### Returns

    Option's Greek Theta.
    """

    s = s0 * exp(-y * years_to_maturity)

    cdf_d1_prime = exp(-0.5 * d1 * d1) / sqrt(2.0 * pi)

    if option_type == "call":
        return -(
            s * vol * cdf_d1_prime / (2.0 * sqrt(years_to_maturity))
            + r * x * exp(-r * years_to_maturity) * ndtr(d2)
            - y * s * ndtr(d1)
        )
    elif option_type == "put":
        return -(
            s * vol * cdf_d1_prime / (2.0 * sqrt(years_to_maturity))
            - r * x * exp(-r * years_to_maturity) * ndtr(-d2)
            + y * s * ndtr(-d1)
        )
    else:
        raise ValueError("Option type must be either 'call' or 'put'!")


def get_vega(
    s0: float,
    years_to_maturity: float,
    d1: FloatOrNdarray,
    y: float = 0.0,
) -> FloatOrNdarray:
    """
    Returns the option's Greek Vega.

    ### Parameters

    `s0`: spot price of the underlying asset.

    `years_to_maturity`: time remaining to maturity, in years.

    `d1`: `d1` in Black-Scholes formula.

    `y`: annualized dividend yield.

    ### Returns

    Option's Greek Vega.
    """

    s = s0 * exp(-y * years_to_maturity)

    cdf_d1_prime = exp(-0.5 * d1 * d1) / sqrt(2.0 * pi)

    return s * cdf_d1_prime * sqrt(years_to_maturity) / 100


def get_rho(
    option_type: OptionType,
    x: FloatOrNdarray,
    r: float,
    years_to_maturity: float,
    d2: FloatOrNdarray,
) -> FloatOrNdarray:
    """
    Returns the option's Greek Rho.

    ### Parameters

    `option_type`: either *'call'* or *'put'*.

    `x`: strike price(s).

    `r`: annualized risk-free interest rate.

    `years_to_maturity`: time remaining to maturity, in years.

    `d2`: `d2` in Black-Scholes formula.

    ### Returns

    Option's Greek Rho.
    """

    if option_type == "call":
        return x * years_to_maturity * exp(-r * years_to_maturity) * ndtr(d2) / 100
    elif option_type == "put":
        return -x * years_to_maturity * exp(-r * years_to_maturity) * ndtr(-d2) / 100
    else:
        raise ValueError("Option must be either 'call' or 'put'!")


def get_d1(
    s0: FloatOrNdarray,
    x: FloatOrNdarray,
    r: float,
    vol: FloatOrNdarray,
    years_to_maturity: float,
    y: float = 0.0,
) -> FloatOrNdarray:
    """
    Returns `d1` used in Black-Scholes formula.

    ### Parameters

    `s0`: spot price(s) of the underlying asset.

    `x`: strike price(s).

    `r`: annualized risk-free interest rate.

    `vol`: annualized volatility(ies).

    `years_to_maturity`: time remaining to maturity, in years.

    `y`: annualized divident yield.

    ### Returns

    `d1` in Black-Scholes formula.
    """

    return (log(s0 / x) + (r - y + vol * vol / 2.0) * years_to_maturity) / (
        vol * sqrt(years_to_maturity)
    )


def get_d2(
    s0: FloatOrNdarray,
    x: FloatOrNdarray,
    r: float,
    vol: FloatOrNdarray,
    years_to_maturity: float,
    y: float = 0.0,
) -> FloatOrNdarray:
    """
    Returns `d2` used in Black-Scholes formula.

    ### Parameters

    `s0`: spot price(s) of the underlying asset.

    `x`: strike price(s).

    `r`: annualized risk-free interest rate.

    `vol`: annualized volatility(ies).

    `years_to_maturity`: time remaining to maturity, in years.

    `y`: annualized divident yield.

    ### Returns

    `d2` in Black-Scholes formula.
    """

    return (log(s0 / x) + (r - y - vol * vol / 2.0) * years_to_maturity) / (
        vol * sqrt(years_to_maturity)
    )


def get_implied_vol(
    option_type: OptionType,
    oprice: float,
    s0: float,
    x: float,
    r: float,
    years_to_maturity: float,
    y: float = 0.0,
) -> float:
    """
    Returns the implied volatility of an option.

    ### Parameters

    `option_type`: either *'call'* or *'put'*.

    `oprice`: market price of an option.

    `s0`: spot price of the underlying asset.

    `x`: strike price.

    `r`: annualized risk-free interest rate.

    `years_to_maturity`: time remaining to maturity, in years.

    `y`: annualized dividend yield.

    ### Returns

    Option's implied volatility.
    """

    min_vol = 0.001
    max_vol = 1.0

    def price_diff(vol: float) -> float:
        return (
            _get_option_price_scalar(option_type, s0, x, r, vol, years_to_maturity, y)
            - oprice
        )

    min_diff = price_diff(min_vol)
    max_diff = price_diff(max_vol)

    if min_diff >= 0.0:
        return min_vol
    if max_diff <= 0.0:
        return max_vol

    return float(optimize.brentq(price_diff, min_vol, max_vol, xtol=5e-7, maxiter=50))


def _get_option_price_scalar(
    option_type: OptionType,
    s0: float,
    x: float,
    r: float,
    vol: float,
    years_to_maturity: float,
    y: float = 0.0,
) -> float:
    """Fast scalar Black-Scholes price used by iterative solvers."""

    sqrt_time = scalar_sqrt(years_to_maturity)
    sigma_sqrt_time = vol * sqrt_time
    d1 = (
        scalar_log(s0 / x) + (r - y + 0.5 * vol * vol) * years_to_maturity
    ) / sigma_sqrt_time
    d2 = d1 - sigma_sqrt_time
    discounted_spot = s0 * scalar_exp(-y * years_to_maturity)
    discounted_strike = x * scalar_exp(-r * years_to_maturity)

    def normal_cdf(value: float) -> float:
        return 0.5 * (1.0 + erf(value / scalar_sqrt(2.0)))

    if option_type == "call":
        return discounted_spot * normal_cdf(d1) - discounted_strike * normal_cdf(d2)
    elif option_type == "put":
        return discounted_strike * normal_cdf(-d2) - discounted_spot * normal_cdf(-d1)
    else:
        raise ValueError("Option type must be either 'call' or 'put'!")


def get_itm_probability(
    option_type: OptionType,
    d2: FloatOrNdarray,
    years_to_maturity: float,
    y: float = 0.0,
) -> FloatOrNdarray:
    """
    Returns the risk-neutral probability(ies) that the option(s) will expire
    in-the-money (ITM).

    The result is `N(d2)` for a call and `N(-d2)` for a put. It is a probability,
    so it is not multiplied by a dividend discount factor. Dividend yield still
    affects the result through the supplied `d2` value.

    ### Parameters

    `option_type`: either *'call'* or *'put'*.

    `d2`: `d2` in Black-Scholes formula.

    `years_to_maturity`: time remaining to maturity, in years. Retained for backward
    compatibility; the value is already represented in `d2`.

    `y`: annualized dividend yield. Retained for backward compatibility; the value
    must be included when calculating `d2`.

    ### Returns

    Probability(ies) that the option(s) will expire in-the-money (ITM).
    """

    if option_type == "call":
        return ndtr(d2)
    elif option_type == "put":
        return ndtr(-d2)
    else:
        raise ValueError("Option type must be either 'call' or 'put'!")


def get_probability_of_touch(
    option_type: OptionType,
    s: float,
    x: FloatOrNdarray,
    r: float,
    vol: float,
    years_to_maturity: float,
    y: float = 0.0,
) -> FloatOrNdarray:
    """
    Returns the risk-neutral probability(ies) that the option(s) will ever get
    in-the-money (ITM) before expiration.

    This is the continuously monitored first-passage probability for a geometric
    Brownian motion with risk-neutral drift `r - y`. It is not a discounted
    barrier-option value and it is not the probability of profit of a strategy.

    > [!NOTE]
    > The calculation uses the finite-horizon first-passage distribution of a
    > Brownian motion with drift, applied to the logarithm of the stock price.

    ### Parameters

    `option_type`: either *'call'* or *'put'*.

    `s`: stock price.

    `x`: strike price(s).

    `r`: annualized risk-free interest rate.

    `vol`: annualized volatility.

    `years_to_maturity`: time remaining to maturity, in years.

    `y`: annualized dividend yield.

    ### Returns

    Probability(ies) that the option(s) will ever get in-the-money (ITM) before
    expiration.
    """

    if option_type not in ("call", "put"):
        raise ValueError("Option type must be either 'call' or 'put'!")

    if vol == 0 or years_to_maturity == 0:
        terminal = s * exp((r - y) * years_to_maturity)
        if option_type == "call":
            return (maximum(s, terminal) >= x).astype(float)
        return (-maximum(-s, -terminal) <= x).astype(float)

    mu = (r - y - 0.5 * vol * vol) / (vol * vol)
    lam = abs(mu)
    sigma = vol * sqrt(years_to_maturity)
    exp1 = mu + lam
    exp2 = mu - lam

    def unreached(strike):
        log_moneyness = log(strike / s)
        z = log_moneyness / sigma + lam * sigma
        high, low = exp1 * log_moneyness, exp2 * log_moneyness

        if option_type == "call":
            return _exp_ndtr(high, -z) + _exp_ndtr(low, 2.0 * lam * sigma - z)

        return _exp_ndtr(high, z) + _exp_ndtr(low, z - 2.0 * lam * sigma)

    if ndim(x) == 0:
        reached = s >= x if option_type == "call" else s <= x
        return 1.0 if reached else unreached(x)

    strikes = asarray(x, dtype=float)
    reached = s >= strikes if option_type == "call" else s <= strikes
    prob = ones_like(strikes)
    prob[~reached] = unreached(strikes[~reached])

    return prob

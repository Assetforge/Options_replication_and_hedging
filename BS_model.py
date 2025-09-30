import numpy as np
from scipy.stats import norm

def bs_call(stock_price, strike, volatility, time_to_maturity, risk_free_rate):
    stock_price = np.array(stock_price, dtype=float)
    time_to_maturity = np.array(time_to_maturity, dtype=float)

    # Initialize call price array
    call_price = np.zeros_like(stock_price)

    # Handle Expired options if any
    expired = time_to_maturity == 0
    call_price[expired] = np.maximum(0, stock_price[expired] - strike)

    # Non-expired options
    not_expired = ~expired
    if np.any(not_expired):
        S = stock_price[not_expired]
        K = strike
        sigma = volatility
        T = time_to_maturity[not_expired]
        r = risk_free_rate

        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        call_price[not_expired] = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

    return call_price


def bs_delta(stock_price, strike, volatility, time_to_maturity, risk_free_rate):
    stock_price = np.array(stock_price, dtype=float)
    time_to_maturity = np.array(time_to_maturity, dtype=float)

    # Initialize delta array
    delta = np.zeros_like(stock_price)

    # Expired options
    expired = time_to_maturity == 0
    delta[expired] = np.where(stock_price[expired] > strike, 1.0, 0.0)

    # Non-expired options
    not_expired = ~expired
    if np.any(not_expired):
        S = stock_price[not_expired]
        K = strike
        sigma = volatility
        T = time_to_maturity[not_expired]
        r = risk_free_rate

        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        delta[not_expired] = norm.cdf(d1)

    return delta


def vega(stock_price, strike, volatility, time_to_maturity, risk_free_rate):
    stock_price = np.array(stock_price, dtype=float)
    time_to_maturity = np.array(time_to_maturity, dtype=float)

    d1 = (np.log(stock_price / strike) + (risk_free_rate + 0.5 * volatility**2) * time_to_maturity) / (volatility * np.sqrt(time_to_maturity))
    vega = stock_price * norm.pdf(d1) * np.sqrt(time_to_maturity)
    return vega

# Using classical Newton-Raphson Method with 50 iterations, in practice 5 is enough
def implied_volatility(option_price, stock_price, strike, time_to_maturity, risk_free_rate):
    sigma = 0.2

    for i in range(50):
        C_bs = bs_call(stock_price, strike, sigma, time_to_maturity, risk_free_rate)
        v = vega(stock_price, strike, sigma, time_to_maturity, risk_free_rate)

        if v < 1e-8 or abs(option_price-C_bs) < 1e-8:
            break  # avoid division by zero, or over computing
        sigma += (option_price-C_bs)/v

    return sigma
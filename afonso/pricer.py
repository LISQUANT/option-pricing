import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt

# ASSUMPTIONS

t = 1.0        # Total time horizon (years)
s0 = 100       # Initial stock price
k = 105        # Strike price
r = 0.04       # Risk free rate
sigma = 0.20   # Average volatility

M = 10000      # Monte Carlo repetitions
N = 1000       # Binomial steps

np.random.seed(42)  # Fix seed so we can get the same results every time


# 1. MONTE CARLO - EUROPEAN CALL (GBM)


z = np.random.standard_normal(M)   # random numbers from normal distribution
st = s0 * np.exp((r - 0.5 * (sigma**2)) * t + sigma * np.sqrt(t) * z)

payoffs = np.maximum(st - k, 0)    # payoff for each simulated price
expected_payoff = np.mean(payoffs)
v0 = np.exp(-r * t) * expected_payoff

print(f"Monte Carlo Call Option Value: {v0:.4f}")


# 2. BLACK-SCHOLES - EUROPEAN CALL


def black_scholes(s0, k, sigma, t, r):
    d1 = (np.log(s0 / k) + (r + 0.5 * (sigma**2)) * t) / (sigma * np.sqrt(t))
    d2 = d1 - (sigma * np.sqrt(t))
    v02 = s0 * norm.cdf(d1) - k * np.exp(-r * t) * norm.cdf(d2)
    return v02

v0_bs = black_scholes(s0, k, sigma, t, r)
print(f"Black Scholes Call Option Value: {v0_bs:.4f}")


# 3. GRAPH SIMULATION (GBM PATHS)


M_plot = 50    # fewer paths so the graph is easy to read
days = 252
dt = t / days
z_paths = np.random.standard_normal((days, M_plot))

daily_return = (r - 0.5 * (sigma**2)) * dt + sigma * np.sqrt(dt) * z_paths
factors = np.exp(daily_return)

paths = np.zeros((days + 1, M_plot))  # empty matrix (253 days x 50 paths)
paths[0] = s0                         # all paths start at s0 on day 0
paths[1:] = s0 * np.cumprod(factors, axis=0)

plt.figure(figsize=(10, 6))
plt.plot(paths, linewidth=0.8, alpha=0.6)
plt.axhline(s0, color="black", linestyle=":", linewidth=1.2, label=f"Initial Price S0 ({s0})")
plt.axhline(k, color="red", linestyle="--", linewidth=1.5, label=f"Strike K ({k})")
plt.title("Monte Carlo Simulation Graph", fontsize=12)
plt.xlabel("Trading Days", fontsize=10)
plt.ylabel("Stock Price", fontsize=10)
plt.legend()
plt.show()

# 4. BINOMIAL TREE (CRR) - EUROPEAN CALL

def binomial_call(s0, k, r, sigma, t, N):
    dt = t / N                              # time step (all the same length)
    u = np.exp(sigma * np.sqrt(dt))         # up factor
    d = 1 / u                               # down factor (keeps the tree recombining)
    p = (np.exp(r * dt) - d) / (u - d)      # risk-neutral probability

    j = np.arange(0, N + 1)                 # number of up moves (0 to N)
    st = s0 * (u**j) * (d**(N - j))         # final stock prices at maturity

    V = np.maximum(st - k, 0)               # option values at maturity

    # Go backwards step by step until day 0
    for i in range(N):
        V = np.exp(-r * dt) * (p * V[1:] + (1 - p) * V[:-1])

    return V[0]

print(f"Binomial Call (N=100): {binomial_call(s0, k, r, sigma, t, 100):.4f}")
print(f"Binomial Call (N={N}): {binomial_call(s0, k, r, sigma, t, N):.4f}")


# 5. CONVERGENCE PLOTS (TREE & MC -> BLACK-SCHOLES)

# Binomial Tree convergence
N_list = [10, 20, 40, 80, 150, 300, 500, 1000]
tree_prices = [binomial_call(s0, k, r, sigma, t, n) for n in N_list]

plt.figure(figsize=(10, 5))
plt.plot(N_list, tree_prices, marker="o", label="Binomial Tree (CRR)")
plt.axhline(v0_bs, color="red", linestyle="--", label=f"Black-Scholes ({v0_bs:.4f})")
plt.title("Binomial Tree Convergence to Black-Scholes", fontsize=12)
plt.xlabel("Number of Steps (N)", fontsize=10)
plt.ylabel("Call Option Price", fontsize=10)
plt.grid(True, linestyle="--", alpha=0.4)
plt.legend()
plt.show()

# Monte Carlo convergence
def monte_carlo_call(s0, k, r, sigma, t, M, z=None):
    if z is None:
        z = np.random.standard_normal(M)
    st = s0 * np.exp((r - 0.5 * (sigma**2)) * t + sigma * np.sqrt(t) * z)
    payoffs = np.maximum(st - k, 0)
    return np.exp(-r * t) * np.mean(payoffs)

M_list = [100, 500, 1000, 5000, 10000, 50000, 100000]
mc_prices = [monte_carlo_call(s0, k, r, sigma, t, m) for m in M_list]
mc_errors = [abs(price - v0_bs) for price in mc_prices]

plt.figure(figsize=(10, 5))
plt.plot(M_list, mc_prices, marker="o", label="Monte Carlo")
plt.axhline(v0_bs, color="red", linestyle="--", label=f"Black-Scholes ({v0_bs:.4f})")
plt.xscale("log")
plt.title("Monte Carlo Convergence to Black-Scholes", fontsize=12)
plt.xlabel("Number of Paths (M, log scale)", fontsize=10)
plt.ylabel("Call Option Price", fontsize=10)
plt.grid(True, linestyle="--", alpha=0.4)
plt.legend()
plt.show()

plt.figure(figsize=(10, 5))
plt.loglog(M_list, mc_errors, marker="o", label="|MC - BS|")
plt.title("Monte Carlo Error vs Number of Paths", fontsize=12)
plt.xlabel("Number of Paths (M)", fontsize=10)
plt.ylabel("Absolute Error", fontsize=10)
plt.grid(True, linestyle="--", alpha=0.4)
plt.legend()
plt.show()


# 6. GREEKS BY FINITE DIFFERENCES-

# Central difference formula: (f(x+h) - f(x-h)) / (2*h)
def greeks_finite_diff(price_fn, s0, k, r, sigma, t):
    ds = 0.01 * s0       # 1% bump in stock price
    dsigma = 0.01        # 1% bump in volatility
    dt_bump = 1 / 365    # 1 day bump in time
    dr = 0.0001          # 1 bp bump in interest rate

    p_mid = price_fn(s0, k, r, sigma, t)

    delta = (price_fn(s0 + ds, k, r, sigma, t) - price_fn(s0 - ds, k, r, sigma, t)) / (2 * ds)
    gamma = (price_fn(s0 + ds, k, r, sigma, t) - 2 * p_mid + price_fn(s0 - ds, k, r, sigma, t)) / (ds**2)
    vega = (price_fn(s0, k, r, sigma + dsigma, t) - price_fn(s0, k, r, sigma - dsigma, t)) / (2 * dsigma)
    # Theta is the change when 1 day passes (t - dt_bump)
    theta = (price_fn(s0, k, r, sigma, t - dt_bump) - p_mid) / dt_bump
    rho = (price_fn(s0, k, r + dr, sigma, t) - price_fn(s0, k, r - dr, sigma, t)) / (2 * dr)

    return {"Delta": delta, "Gamma": gamma, "Vega": vega, "Theta": theta, "Rho": rho}

# Helper functions so all models use the same inputs (s0, k, r, sigma, t)
bs_fn = lambda s, kk, rr, sig, tt: black_scholes(s, kk, sig, tt, rr)
bin_fn = lambda s, kk, rr, sig, tt: binomial_call(s, kk, rr, sig, tt, 200)

# Use the same random numbers (z_crn) for both bumped prices in Monte Carlo
z_crn = np.random.standard_normal(50000)
mc_fn = lambda s, kk, rr, sig, tt: monte_carlo_call(s, kk, rr, sig, tt, len(z_crn), z=z_crn)

greeks_bs = greeks_finite_diff(bs_fn, s0, k, r, sigma, t)
greeks_bin = greeks_finite_diff(bin_fn, s0, k, r, sigma,t)
greeks_mc = greeks_finite_diff(mc_fn, s0, k, r, sigma, t)

print("\nGREEKS (Finite Differences)")
print(f"{'Greek':<8} {'BS':>10} {'Binomial':>10} {'MC (CRN)':>10}")
for g in greeks_bs:
    print(f"{g:<8} {greeks_bs[g]:>10.4f} {greeks_bin[g]:>10.4f} {greeks_mc[g]:>10.4f}")

# ------------------------------------
# 7. AMERICAN PUT (BINOMIAL TREE)
# ------------------------------------

def binomial_put(s0, k, r, sigma, t, N, american=True):
    dt = t / N
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    p = (np.exp(r * dt) - d) / (u - d)

    j = np.arange(0, N + 1)
    st = s0 * (u**j) * (d**(N - j))

    # Put payoff at maturity: max(K - S, 0)
    V = np.maximum(k - st, 0)

    for i in range(N - 1, -1, -1):
        # Value if we wait until the next step
        continuation = np.exp(-r * dt) * (p * V[1:] + (1 - p) * V[:-1])

        if american:
            # Check if exercising right now gives more money
            j_step = np.arange(0, i + 1)
            s_step = s0 * (u**j_step) * (d**(i - j_step))
            exercise = np.maximum(k - s_step, 0)
            V = np.maximum(continuation, exercise)
        else:
            V = continuation

    return V[0]

eur_put = binomial_put(s0, k, r, sigma, t, N=500, american=False)
am_put = binomial_put(s0, k, r, sigma, t, N=500, american=True)

print(f"\nEuropean Put (Binomial N=500): {eur_put:.4f}")
print(f"American Put (Binomial N=500): {am_put:.4f}")
print(f"Early Exercise Premium:        {am_put - eur_put:.4f}")

# ------------------------------------
# 8. ASIAN CALL (MONTE CARLO)
# ------------------------------------

def monte_carlo_asian_call(s0, k, r, sigma, t, M=10000, days=252):
    dt = t / days
    z_asian = np.random.standard_normal((days, M))
    daily_ret = (r - 0.5 * (sigma**2)) * dt + sigma * np.sqrt(dt) * z_asian
    factors = np.exp(daily_ret)

    # Stock prices for each day from day 1 to day 252
    paths_asian = s0 * np.cumprod(factors, axis=0)

    # Average price of each path over the year
    s_avg = np.mean(paths_asian, axis=0)

    payoffs = np.maximum(s_avg - k, 0)
    return np.exp(-r * t) * np.mean(payoffs)

asian_call = monte_carlo_asian_call(s0, k, r, sigma, t, M=10000, days=252)
print(f"\nAsian Call (MC M=10000, 252 days): {asian_call:.4f}")














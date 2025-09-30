import pandas as pd
from BS_model import *
import matplotlib.pyplot as plt

# -----------------------------
# Parameters
# -----------------------------
Strike = 100
r = 0.05
initial_opt_price = 13
initial_maturity = 1
initial_stock_price = 100
trading_cost_per_share = 0 # or 0

# -----------------------------
# Load data
# -----------------------------
data = pd.read_csv("/Users/matheolentz/Desktop/data.csv")
print(data.head())

# -----------------------------
# Compute Estimate of IV
# -----------------------------
vol_estimate = implied_volatility(initial_opt_price, initial_stock_price, Strike, initial_maturity, r)
print(f"Implied Volatility: {vol_estimate:.4f}")

# -----------------------------
# Theoretical Option Price & Delta
# -----------------------------
data['theoretical_option_price'] = bs_call(data['stock_price'], Strike, vol_estimate, data['time_to_maturity'], r)
data['option_delta'] = bs_delta(data['stock_price'], Strike, vol_estimate, data['time_to_maturity'], r)
data['delta_change'] = data['option_delta'].diff().fillna(0)

# -----------------------------
# Option MtM and PnL
# -----------------------------
data['option_mtm'] = -data['theoretical_option_price'].diff().fillna(0)
data['option_pnl'] = initial_opt_price-data['theoretical_option_price'] #short option PnL

# ---------------------------------
# Replication with cash account logic
# --------------------------------
n = len(data)
cash_account = np.zeros(n)
replication_pf = np.zeros(n)

# Initial hedge
cash_account[0] = initial_opt_price - data.loc[0, 'option_delta'] * data.loc[0, 'stock_price']  # start with premium minus cost of initial delta hedge
replication_pf[0] = cash_account[0] + data.loc[0, 'option_delta'] * data.loc[0, 'stock_price']

# Iterate over time steps
for i in range(1, n):
    dt = 1/252

    # Delta rebalancing
    d_delta = data.loc[i, 'option_delta'] - data.loc[i - 1, 'option_delta']
    trade_cost = trading_cost_per_share * abs(d_delta)

    # Update cash for rebalancing and subtract trading costs
    cash_account[i] = cash_account[i - 1] - d_delta * data.loc[i, 'stock_price'] - trade_cost

    # Accrue financing interest
    cash_account[i] *= (1 + r * dt)

    # Total replication value = cash + current hedge
    replication_pf[i] = cash_account[i] + data.loc[i, 'option_delta'] * data.loc[i, 'stock_price']

# Save results in DataFrame
data['cash_account'] = cash_account
data['replication_pnl'] = replication_pf - replication_pf[0]
data['replication_mtm'] = data['replication_pnl']

# -----------------------------
# Portfolio PnL (short option, long replication)
# -----------------------------
data['portfolio_mtm'] = data['option_mtm'] + data['replication_mtm'].diff().fillna(0)
data['portfolio_pnl'] = data['option_pnl'] + data['replication_pnl']
print(data['portfolio_pnl'].iloc[-1])
# -----------------------------
# Total traded volume and costs
# -----------------------------
total_cost = trading_cost_per_share * data['delta_change'].abs().sum() + trading_cost_per_share * abs(
    data['option_delta'].iloc[0])
total_share_volume = data['delta_change'].abs().sum() + abs(data['option_delta'].iloc[0])
total_dollar_volume = (data['delta_change'].abs() * data['stock_price']).sum() + abs(data['option_delta'].iloc[0]) * \
                      data['stock_price'].iloc[0]

break_even_price = initial_opt_price + total_cost  # approximate break-even without considering tc financing

print(f"Total trading cost: {total_cost:.2f} USD")
print(f"Total share volume traded: {total_share_volume:.2f} shares")
print(f"Total dollar volume traded: {total_dollar_volume:.2f} USD")
print(f"Break-even option price with trading costs: {break_even_price:.2f} USD")

# -----------------------------
# Compute Realized Volatility to compare with IV estimate
# -----------------------------
# Compute log returns
data['log_return'] = np.log(data['stock_price'] / data['stock_price'].shift(1))
log_returns = data['log_return'].dropna()
realized_vol = log_returns.std() * np.sqrt(252)

print(f"Realized volatility over the whole period: {realized_vol:.2%}")

# -----------------------------
# Compute worst stock drawdowns
# -----------------------------

worst_returns = log_returns.nsmallest(2)

print("Two worst stock returns:")
for date, ret in worst_returns.items():
    print(f"Date: {data.loc[date, 'date'] if 'date' in data.columns else date}, Return: {ret:.2%}")


#data.to_csv("/Users/matheolentz/Desktop/output.csv", index=False)

# -----------------------------
# Plot the results
# -----------------------------

fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

# --- Stock Price ---
axes[0].plot(data.index, data['stock_price'], color='blue')
axes[0].set_ylabel('Stock Price')
axes[0].set_title('Stock Price over time')
axes[0].grid(True)

# --- Option vs Replication PnL ---
axes[1].plot(data.index, data['option_pnl'], label='Short Option PnL')
axes[1].plot(data.index, data['replication_pnl'], label='Replication PnL')
axes[1].set_ylabel('PnL')
axes[1].set_title('Comparison: Option PnL vs Replication PnL (USD)')
axes[1].legend()
axes[1].grid(True)

# --- PnL Difference ---
axes[2].plot(data.index, data['portfolio_pnl'], color='orange')
axes[2].set_xlabel('Time Step')
axes[2].set_ylabel('PnL Difference')
axes[2].set_title('PnL Difference: Replication PnL - Option PnL (USD)')
axes[2].grid(True)

plt.tight_layout()
plt.show()

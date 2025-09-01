import yfinance as yf #imports the yahoo finance for downloading the financial market data which also includes option chains
import numpy as np # provides numerical toold such as arrays and mathematical fucntions
import pandas as pd # used for data manipulation with tabular data like data frames
from scipy.stats import norm # imports the normal distribution which is needed for the black scholes model
from scipy.optimize import brentq #imports the root finding algo that is used to solve for implied volatility
import plotly.graph_objects as go # 3d plotting with plotly
import matplotlib.pyplot as plt # 2d ploting which is used optimally for the volatility smile
import plotly.io as pio # controls how plotly figures are rendered in the browser

# Set Plotly to open in browser 
pio.renderers.default = "browser"

# 1. Get data 
'''creates a ticker for the SPY 
gets the most recent closing/stock price of the SPY 
sets a constant risk-free interest rate of 1% used in the Black Scholes Model'''
ticker = yf.Ticker("SPY") # depending on what other changes i make this can become based on user input
spot_price = ticker.history(period="1d")['Close'].iloc[-1]
risk_free_rate = 0.01 # could make this user input based

# 2. Get option data 
'''reterives the first 15 option expiration dates for the SPY 
prepares a list to hold the option data that is relevant
loops trough each expiration date
gets the full option's call/puts, also known as a chain, for the current expiration date
keeps only the call options
converts the expiration date into the time to maturity in years
loops through each call option for that expiration date
filters options by excluding the low prices call or those with naturities longer than a year
saves each selected options relevant data
cnverts the list a data fram and removes any rows with missing values'''
expirations = ticker.options[:15]
options_data = []
for exp in expirations:
    opt_chain = ticker.option_chain(exp)
    calls = opt_chain.calls
    maturity = (pd.to_datetime(exp) - pd.Timestamp.today()).days / 365.0
    for _, row in calls.iterrows():
        if row["lastPrice"] > 0.5 and 0 < maturity < 1.0:
            options_data.append({
                "Strike": row["strike"],
                "Maturity": maturity,
                "LastPrice": row["lastPrice"],
                "Underlying": spot_price
            })
df = pd.DataFrame(options_data).dropna()

# 3. Black-Scholes and IV calculation
'''defines the black scholes formula for the pricing call option to make it into a fucntion
if the option is expired, then its value is the intrinsic value, or in other words the calculated true worth
uses the standard black scholes formula unsing input parameters
defines a fucntion to compute the implied volatility
uses the brent method to find teh volatility (sigma) that makes the black scholes price match the market price
returns NaN if a solution does not exsist when the root finding algo is run
applies the implied vvolatility call function to every row in the data frame to cmput teh implied volatility for each call option
drops rows where implied volatility could not be calculated'''
def bs_call_price(S, K, T, r, sigma):
    if T <= 0:
        return max(S - K, 0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

def implied_volatility_call(S, K, T, r, market_price):
    try:
        return brentq(lambda sigma: bs_call_price(S, K, T, r, sigma) - market_price, 1e-6, 3)
    except:
        return np.nan

df["ImpliedVol"] = df.apply(lambda row: implied_volatility_call(
    row["Underlying"], row["Strike"], row["Maturity"], risk_free_rate, row["LastPrice"]
), axis=1)

df = df.dropna()

# Round maturity for better grouping in the pivot table
df["Maturity"] = df["Maturity"].round(4)

# 4. Pivot and interpolate
'''converts the data into a 2d grid (strike prices vs maturities) with implies volatilites as values
prints debugging into; the side of the grid and how many missing values (unfound roots) are in it
fills in missing values by linear interpolation (method by which unknown values between two known data point are estimated by assuming a linear relationship) first across the strikes and then across the maturities
ensures that both axes are numerically sorted for plotting'''
pivot = df.pivot_table(index="Strike", columns="Maturity", values="ImpliedVol")
print("Pivot shape:", pivot.shape)
print("NaNs before filling:", pivot.isna().sum().sum())
pivot_filled = pivot.interpolate(method='linear', axis=0).interpolate(method='linear', axis=1)
pivot_filled = pivot_filled.sort_index().sort_index(axis=1)

# 5. 3D Plot
'''created a 3d surface using plotly (x-strike prices, y-maturities, z-implies volatilities)
adds labels and a title toteh 3d plot
displays the interactive 3D surface plot in your web browser'''
fig = go.Figure(data=[go.Surface(
    z=pivot_filled.values,
    x=pivot_filled.index,
    y=pivot_filled.columns,
    colorscale=[[0.0, "rgb(165,0,38)"],[0.1111, "rgb(215,48,39)"],[0.2222, "rgb(244,109,67)"],
                [0.3333, "rgb(253,174,97)"],[0.4444, "rgb(254,224,144)"],[0.5555, "rgb(224,243,248)"],
                [0.6666, "rgb(171,217,233)"],[0.7777, "rgb(116,173,209)"],[0.8888, "rgb(69,117,180)"],
                [1.0, "rgb(49,54,149)"]]
)])

fig.update_layout(
    title="Implied Volatility Surface Map (data imported from Yahoo Finance)",
    scene=dict(
        xaxis_title='Strike Price',
        yaxis_title='Maturity (Years)',
        zaxis_title='Implied Volatility'
    ))

fig.show()

# 6. Debug output
print("Unique strikes:", df["Strike"].nunique())
print("Unique maturities:", df["Maturity"].nunique())
print("IV min/max:", df["ImpliedVol"].min(), df["ImpliedVol"].max())


# Bonus: Add sliders to explore different strikes, maturities
'''
for maturity in df["Maturity"].unique():
    subset = df[df["Maturity"] == maturity]
    plt.plot(subset["Strike"], subset["ImpliedVol"], label=f"T={round(maturity*365)}d")

plt.xlabel("Strike Price")
plt.ylabel("Implied Volatility")
plt.title("Volatility Smile")
plt.legend()
plt.grid(True)
plt.show()
'''
# BONUS: Add sliders to explore different strikes and maturities
import plotly.express as px

# Create a list of 2D volatility smiles (IV vs Strike) at fixed maturities
slices = []
for maturity in pivot_filled.columns:
    slices.append(go.Scatter(
        x=pivot_filled.index,
        y=pivot_filled[maturity],
        mode='lines+markers',
        name=f"{maturity:.2f} yr"
    ))

# Create a slider for maturities
steps = []
for i, maturity in enumerate(pivot_filled.columns):
    step = dict(
        method="update",
        args=[{"visible": [j == i for j in range(len(pivot_filled.columns))]},
              {"title": f"Volatility Smile at Maturity = {maturity:.2f} yrs"}],
        label=f"{maturity:.2f}"
    )
    steps.append(step)

# Create layout with slider
smile_fig = go.Figure(data=slices)
for i in range(len(slices)):
    smile_fig.data[i].visible = (i == 0)  # Only show first smile by default

smile_fig.update_layout(
    sliders=[{
        "active": 0,
        "pad": {"t": 50},
        "steps": steps,
        "currentvalue": {"prefix": "Maturity: "}
    }],
    title="Volatility Smile (Implied Volatility vs Strike Price)",
    xaxis_title="Strike Price",
    yaxis_title="Implied Volatility",
    height=600
)

smile_fig.show()
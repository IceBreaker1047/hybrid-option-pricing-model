import yfinance as yf 
import pandas as pd 
from datetime import datetime
import numpy as np 
import os
from maths import black_schoales_premium

TICKER_SYMBOL = "SPY"
MIN_MONEYNESS = 0.7
MAX_MONEYNESS = 1.5

print(f"Fetching data for {TICKER_SYMBOL}")
ticker = yf.Ticker(TICKER_SYMBOL)
stock_price = ticker.history(period="1d")['Close'].iloc[-1]

expirations = ticker.options
print(f"Found {len(expirations)} expirations dates")
all_options = []

for date in expirations:
    try:
        opt = ticker.option_chain(date)
        calls = opt.calls

        expiry_date = datetime.strptime(date, "%Y-%m-%d")
        today = datetime.now()
        days_to_expiry = (expiry_date - today).days

        if days_to_expiry <= 0:
            continue

        T = days_to_expiry/365

        calls['T'] = T
        calls['S'] = stock_price
        calls['Expiration'] = date

        all_options.append(calls)
        print(f"Fetched {date}: {len(calls)} calls")

    except Exception as e:
        print(f"Skipping {date}: {e}")
        continue

    df = pd.concat(all_options, ignore_index=True)

#Filter the data 
df["Moneyness"] = df['S']/df['strike']
df = df[(df["Moneyness"]>=MIN_MONEYNESS) & (df["Moneyness"]<=MAX_MONEYNESS)] #To focus only on the volatile smile area

def get_market_price(row):
    mid_price = (row['bid']+row['ask'])/2
    if mid_price>0:
        return mid_price
    else:
        return row['lastPrice']
    
df['MarketPrice'] = df.apply(get_market_price, axis=1)
df = df[df['MarketPrice']>0]

df['lastTradeDate'] = pd.to_datetime(df['lastTradeDate']).dt.tz_convert(None)
today = datetime.now()
df['daysSinceTrade'] = (today-df['lastTradeDate']).dt.days
df = df[df['daysSinceTrade']<=4]

if 'impliedVolatility' in df.columns:
    df = df[df['impliedVolatility']>0.01]
    print(f"Rows after filtering according to implied volatility is {len(df)}")

print("="*100)
print(df.head())
print("="*100)
print(f"The shape of the dataset is {df.shape}")

folder_name = "data"
output_filename = "spy_options.csv"

full_path = os.path.join(folder_name,output_filename)
df.to_csv(full_path, index = False)

print(f"Data of length {len(df)} successfully saved at {full_path}")

output_filename_2 = "spy_options_final.csv"
full_path_2 = os.path.join(folder_name, output_filename_2)

df['bsPremium'] = df.apply(lambda row: black_schoales_premium(row['S'],row['strike'],0.045,row['T'],0.15), axis=1)
print(df.head())
print(f"The shape of the dateset after black schoales premium is {df.shape}")

df.to_csv(full_path_2, index=False)
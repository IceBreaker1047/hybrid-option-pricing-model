import numpy as np
import tensorflow as tf 
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import os 


def train_model():
    folder_name = "data"
    file_name = "spy_options_final.csv"

    file_path = os.path.join(folder_name,file_name)
    if os.path.exists(file_path):
        print(f"Found the data file as {file_path}")

        df=pd.read_csv(file_path)
        print(f"Loaded {len(df)} rows")

    #Defining the features of the model to train on     
    features = ['S', 'strike' , 'Moneyness', 'T',  'MarketPrice', 'impliedVolatility']
    df['targetError'] = df['lastPrice'] - df['bsPremium']

    X = df[features]
    y = df['targetError']

    #Splitting the dataset into test train split (80%train, 20%test)
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

    model = xgb.XGBRegressor(
        objective='reg:squarederror',
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        random_state=42
    )

    print("Training the XG Boost model...")
    model.fit(X_train,y_train)
    print("The model training is completed")

    market_price_train = df.loc[X_train.index, 'lastPrice']
    bs_premium_train = df.loc[X_train.index, 'bsPremium']

    predicted_error_train = model.predict(X_train)
    final_predicted_price_train = bs_premium_train + predicted_error_train

    hybrid_rmse = np.sqrt(mean_squared_error(market_price_train,final_predicted_price_train))
    bs_rmse = np.sqrt(mean_squared_error(market_price_train,bs_premium_train))

    market_price_test = df.loc[X_test.index, 'lastPrice']
    bs_premium_test = df.loc[X_test.index, 'bsPremium']

    predicted_error_test = model.predict(X_test)
    final_predicted_price_test = bs_premium_test + predicted_error_test

    bs_rmse_test = np.sqrt(mean_squared_error(market_price_test,bs_premium_test))
    hybrid_rmse_test = np.sqrt(mean_squared_error(final_predicted_price_test,market_price_test))

    print("\n----MODEL RESULTS----\n")
    print(f"Black Schoales baseline RMSE for training set: {bs_rmse:.4f}")
    print(f"Black Schoales baseline RMSE for test test: {bs_rmse_test:.4f}")
    print(f"Hybrid model RMSE on training dataset: {hybrid_rmse:.4f}")
    print(f"Hybrid model RMSE on test dataset: {hybrid_rmse_test:.4f}")

    if hybrid_rmse < bs_rmse:
        print("\n Success! The model successfully increased the accuracy on training set")
        print(f"Improvement by {(bs_rmse-hybrid_rmse)*100/bs_rmse:.2f}% on training set")
    else:
        print("\n The model has failed")

    if hybrid_rmse_test < bs_rmse_test:
        print("\n Success! The model successfully increased the accuracy on test set")
        print(f"Improvement by {(bs_rmse_test-hybrid_rmse_test)*100/bs_rmse_test:.2f}% on test set")
    else:
        print("\n The model has failed")

    return model, X_test, y_test, df

if __name__ == "__main__":
    train_model()
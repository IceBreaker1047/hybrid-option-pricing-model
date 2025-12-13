# HYBRID OPTION PRICING ENGINE (BLACK-SCHOLES + XG BOOST)

![Python](https://img.shields.io/badge/Python-3.10-blue)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange)
![Status](https://img.shields.io/badge/Status-Research_Prototype-green)

The **Hybrid Option Pricing Engine** addresses the systemic limitations of the classic Black-Scholes-Merton model, specifically its inability to account for 'Volatility Smile' and variable market conditions

By implementing a residual learning framework, this project uses a parametric baseline (Black-Scholes) to capture the fundamental value of options, and a non parametric Machine Learning ensemble (XGBoost) to predict and correct the pricing error

## 🚀 Key Results
The hybrid model successfully captured non-linear market behaviors that the standard formula missed.

| Model | RMSE (Test Set) | Performance |
| :--- | :--- | :--- |
| **Baseline (Black-Scholes)** | **$3.30** | High Error (Fixed Volatility Bias) |
| **Hybrid (BS + AI)** | **$0.32** | **~90% Error Reduction** |

## 📂 Project Structure
```text
/Hybrid-Option-Pricing
│
├── main.py                 # Entry point (Run this to train model)
├── README.md               # Project Documentation
│
├── /data                   # Market Data (SPY Options)
│   └── spy_options_final.csv
|   ├── spy_options.csv
│
├── /src                    # Source Code
│   ├── __init__.py
│   ├── data_loader.py      # Data ingestion & cleaning
│   ├── maths.py            # Black-Scholes formulas
│   └── model.py            # XGBoost training pipeline
│
└── analysis.ipynb            # Research & Visualization
```

The project has demo data of stock 'SPY500' run on 12 December 2025

##Installation and Usage 

1. Clone the repository 
```bash
git clone [https://github.com/IceBreaker1047/hybrid-option-pricing-model]
cd hybrid-option-pricing
```

2. Install the dependecies
```bash
pip install pandas numpy xgboost scikit-learn matplotlib seaborn
```

3. Run the engine
```bash
python main.py
```

MethodologyData Engineering: Calculated Greeks and Moneyness ($S/K$) from raw option chains.
Baseline Model: Implemented Black-Scholes with fixed volatility (15%) to generate a theoretical "base price.
"Error Target: Defined target variable $Y = Price_{Market} - Price_{BS}$.ML 
Training: Trained an XGBoost Regressor to predict $Y$ using features: Moneyness, Time, Risk-Free Rate.
Inference: Final Price = $Price_{BS} + \hat{Y}_{XGBoost}$.

Limitations
Single-Day Bias: The current dataset relies on a snapshot of market data. Future iterations will include time-series data to capture changing VIX regimes.

Arbitrage Constraints: The model does not currently enforce monotonicity constraints, theoretically allowing for minor arbitrage opportunities in deep OTM regions.

Author: Ansh Rajpal
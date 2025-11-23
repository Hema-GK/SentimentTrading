import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- 1. Data Aggregation and Preparation ---

def aggregate_data(fear_greed_file, historical_file):
    fng_df = pd.read_csv(fear_greed_file)
    fng_df['Date'] = pd.to_datetime(fng_df['date']).dt.normalize()
    fng_df = fng_df[['Date', 'value']] 
    fng_df.rename(columns={'value': 'FNG_Index_Value'}, inplace=True)

    hist_df = pd.read_csv(historical_file)
    hist_df['Date'] = pd.to_datetime(hist_df['Timestamp IST'], dayfirst=True, errors='coerce').dt.normalize()
    hist_df['Closed PnL'] = pd.to_numeric(hist_df['Closed PnL'], errors='coerce')
    hist_df['Execution Price'] = pd.to_numeric(hist_df['Execution Price'], errors='coerce')

    daily_metrics = hist_df.groupby('Date').agg(
        Daily_Net_PnL=('Closed PnL', 'sum'),
        Daily_Volatility=('Execution Price', 'std'), # Daily volatility metric
        Daily_Trade_Count=('Closed PnL', 'count')
    ).reset_index()
    daily_metrics.dropna(subset=['Daily_Volatility'], inplace=True) # Drop days without sufficient trade data for std dev

    merged_ts = pd.merge(fng_df, daily_metrics, on='Date', how='inner')
    merged_ts.set_index('Date', inplace=True)
    
    merged_ts['Trader_Sentiment_Proxy'] = merged_ts['Daily_Net_PnL'].rolling(window=7, min_periods=1).sum()
    
    merged_ts['Lag_1_PnL'] = merged_ts['Daily_Net_PnL'].shift(-1)
    merged_ts['Lag_3_PnL'] = merged_ts['Daily_Net_PnL'].shift(-3)
    merged_ts['Lag_7_PnL'] = merged_ts['Daily_Net_PnL'].shift(-7)

    return merged_ts

# --- 2. Predictive Lagged Correlation (Core Analysis) ---

def perform_lag_analysis(df_ts):
    correlations = {}
    lags = [1, 3, 7]
    for lag in lags:
        col_name = f'Lag_{lag}_PnL'
        corr = df_ts['FNG_Index_Value'].corr(df_ts[col_name])
        correlations[f'FNG vs PnL +{lag} Days'] = corr

    print("\n--- Predictive Lagged Correlation Analysis ---", flush=True)
    for k, v in correlations.items():
        print(f"Correlation ({k}): {v:.4f}", flush=True)
    
    print("\nInsight: A positive correlation here suggests current euphoria/greed leads to better trader performance N days later.", flush=True)

# --- 3. Divergence Quantifier Strategy (New Feature) ---

def backtest_divergence_strategy(df_ts):
    df_strat = df_ts.copy()

    for col in ['FNG_Index_Value', 'Trader_Sentiment_Proxy', 'Daily_Volatility']:
        min_val = df_strat[col].min()
        max_val = df_strat[col].max()
        if (max_val - min_val) != 0:
            df_strat[f'{col}_Normalized'] = (df_strat[col] - min_val) / (max_val - min_val)
        else:
             df_strat[f'{col}_Normalized'] = 0.0

    df_strat['Divergence_Score'] = df_strat['FNG_Index_Value_Normalized'] - df_strat['Trader_Sentiment_Proxy_Normalized']
    
    std_dev = df_strat['Divergence_Score'].std()
    
    df_strat['Buy_Signal'] = (df_strat['Divergence_Score'] < -std_dev) # Extreme negative divergence (Fear, but traders are winning)
    df_strat['Sell_Signal'] = (df_strat['Divergence_Score'] > std_dev) # Extreme positive divergence (Greed, but traders are losing)

    df_strat['Signal_PnL'] = 0.0 
    
    df_strat.loc[df_strat['Buy_Signal'].shift(1).fillna(False), 'Signal_PnL'] = df_strat['Daily_Net_PnL']
    df_strat.loc[df_strat['Sell_Signal'].shift(1).fillna(False), 'Signal_PnL'] = df_strat['Daily_Net_PnL'] * -1 

    total_strategy_pnl = df_strat['Signal_PnL'].sum()
    trade_days = df_strat['Buy_Signal'].sum() + df_strat['Sell_Signal'].sum()

    print("\n--- Divergence Quantifier Strategy Backtest (1 Std Dev) ---", flush=True)
    print(f"Total Signal Days: {trade_days}", flush=True)
    print(f"Total Strategy PnL: ${total_strategy_pnl:,.2f}", flush=True)
    
    # Visualization of normalized time series
    plt.figure(figsize=(12, 6))
    df_strat[['FNG_Index_Value_Normalized', 'Trader_Sentiment_Proxy_Normalized', 'Daily_Volatility_Normalized']].plot(
        ax=plt.gca(),
        label=['F&G Index (Normalized)', '7-Day Net PnL (Normalized)', 'Daily Volatility (Normalized)']
    )
    plt.title('Normalized Market Sentiment, Trader PnL, and Volatility')
    plt.xlabel('Date')
    plt.ylabel('Normalized Value (0 to 1)')
    plt.legend()
    plt.grid(True)
    plt.savefig('enhanced_divergence_analysis.png')
    plt.close()
    print("Generated plot: enhanced_divergence_analysis.png", flush=True)


# --- 4. Main Execution ---

if __name__ == "__main__":
    df_ts = aggregate_data('fear_greed_index.csv', 'historical_data.csv')
    
    perform_lag_analysis(df_ts)
    backtest_divergence_strategy(df_ts)
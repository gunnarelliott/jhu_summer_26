from pathlib import Path

import helper_functions as hf
import numpy as np
import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).resolve().parent / "data"

# Define Inputs

tickers = ["MSFT", "NVDA", "AAPL", "AMZN", "GOOG"]  # Stocks we picked
mrktTicker = ["^GSPC"]  # Benchmark (SP500 Index)
historyDuration = "10y"  # Use 5 years of history for information
riskFreeRate = 0.04  # For Markowitz Mean Variance Portfolio Optimization

# First, get all the return series
marketData = hf.return_market_data(
    tickers, historyDuration, loadLocalFilename=DATA_DIR / "stock_data_5y.pkl"
)

# Calculate parameters used in the optimization
(frontierData, optimalPortfolio, expectedReturns, covarianceMatrix) = (
    hf.calculate_efficient_frontier(
        returnData=marketData,
        riskFreeRate=riskFreeRate,
        numPortfolios=500,
        periodsPerYear=252,
    )
)

print("\nAnnualized expected returns:")
print(expectedReturns)

print("\nAnnualized covariance matrix:")
print(covarianceMatrix)

print("\nMaximum-Sharpe portfolio:")
print(optimalPortfolio[["Return", "Volatility", "SharpeRatio"]])

print("\nOptimal weights:")
print(optimalPortfolio[tickers])

# Now, create a Markowitz Mean - Variance optimization portfolio
hf.plot_efficient_frontier(
    frontierData=frontierData,
    optimalPortfolio=optimalPortfolio,
    riskFreeRate=riskFreeRate,
)

# Calculate the weekly rate of return and standard deviation of returns for the optimized portfolio
portfolioWeights = optimalPortfolio[tickers]
hf.plot_weekly_return_cdfs(
    marketData=marketData, portfolioWeights=portfolioWeights, grayAmount=0.55
)

# Now plot portfolio returns
growthData = hf.plot_portfolio_growth(
    marketData=marketData, portfolioWeights=portfolioWeights, initialInvestment=1000000.0
)

# Calculate Betas
benchmarkReturns = hf.return_market_data(
    mrktTicker, historyDuration, loadLocalFilename=DATA_DIR / "market_data_5y.pkl"
)
betas = hf.calculate_betas(
    marketData=marketData,
    benchmarkReturns=benchmarkReturns,
    portfolioWeights=portfolioWeights,
)

print("\nStock and portfolio betas:")
print(betas)

# Calculate Jensen Index
jensenIndices = hf.calculate_jensen_indices(
    marketData=marketData,
    benchmarkReturns=benchmarkReturns,
    portfolioWeights=portfolioWeights,
    riskFreeRate=riskFreeRate,
    periodsPerYear=252,
)

print("\nAnnualized Jensen indices:")
print(jensenIndices)

# Calculate Sharpe Ratio
sharpeRatios = hf.calculate_sharpe_ratios(
    marketData=marketData,
    portfolioWeights=portfolioWeights,
    riskFreeRate=riskFreeRate,
    periodsPerYear=252,
)

print("\nAnnualized Sharpe ratios:")
print(sharpeRatios)

# Calculate VaR throughout July
rollingVaR = hf.plot_rolling_monthly_var(
    marketData=marketData,
    portfolioWeights=portfolioWeights,
    confidenceLevel=0.95,
    estimationWindowDays=252,
    horizonDays=21,
    grayAmount=0.55,
)

import pandas as pd
import numpy as np
import yfinance as yf

from scipy.optimize import minimize
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

def mute_color(color, amount):
    """
    Blend a color toward its grayscale equivalent.
    """

    rgbColor = np.array(
        mcolors.to_rgb(color)
    )

    grayValue = np.dot(
        rgbColor,
        np.array([0.299, 0.587, 0.114])
    )

    grayColor = np.array(
        [grayValue, grayValue, grayValue]
    )

    mutedColor = (
        (1.0 - amount) * rgbColor
        + amount * grayColor
    )

    return tuple(mutedColor)

def return_market_data(tickerSymbols, timeDuration):
    """
    Get Ticker Returns
    """
    # Get Ticker Data
    mData = yf.download(tickerSymbols, period=timeDuration)

    # Calculate return series
    dates = mData.index
    marketData = pd.DataFrame(index=dates)
    for ticker in tickerSymbols:
        closePrices = mData[("Close", ticker)]
        thisReturn = closePrices.pct_change()

        marketData[ticker] = thisReturn
    marketData = marketData.dropna()

    return marketData

def portfolio_variance(weights,covarianceMatrix):
    """
    Calculate portfolio variance
    """
    return weights.T @ covarianceMatrix @ weights

def optimize_target_return(expectedReturns, covarianceMatrix, targetReturn):
    """
    Find the mean-variance portfolio
    """
    numAssets = len(expectedReturns)

    initialWeights = np.ones(numAssets) / numAssets

    constraints = [
        {
            "type": "eq",
            "fun": lambda weights: np.sum(weights) - 1.0
        },
        {
            "type": "eq",
            "fun": lambda weights: (
                weights @ expectedReturns - targetReturn
            )
        }
    ]

    bounds = [(0.0, 1.0) for _ in range(numAssets)]

    result = minimize(
        fun=portfolio_variance,
        x0=initialWeights,
        args=(covarianceMatrix,),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={
            "disp": False,
            "maxiter": 1000,
            "ftol": 1e-12
        }
    )

    return result

def calculate_efficient_frontier(returnData, riskFreeRate = 0.0, numPortfolios = 250, periodsPerYear = 252):
    """
    Calculate the long-only mean-variance frontier.

    Parameters
    ----------
    returnData:
        DataFrame of periodic asset returns. Rows are dates and
        columns are ticker symbols.

    riskFreeRate:
        Annualized risk-free rate expressed as a decimal.

    numPortfolios:
        Number of target-return portfolios evaluated.

    periodsPerYear:
        Number of return periods per year. Use 252 for daily
        trading data.

    Returns
    -------
    frontierData:
        DataFrame containing return, volatility, Sharpe ratio,
        and portfolio weights for each successful optimization.

    optimalPortfolio:
        Series containing the maximum-Sharpe portfolio information.

    expectedReturns:
        Annualized expected-return Series.

    covarianceMatrix:
        Annualized covariance DataFrame.
    """
    returnData = returnData.dropna()

    if returnData.empty:
        raise ValueError("The return DataFrame contains no valid observations.")

    if returnData.shape[1] < 2:
        raise ValueError("At least two ticker columns are required.")

    # Annualized arithmetic expected returns
    expectedReturns = returnData.mean() * periodsPerYear

    # Annualized covariance matrix
    covarianceMatrix = returnData.cov() * periodsPerYear

    returnVector = expectedReturns.to_numpy()
    covarianceArray = covarianceMatrix.to_numpy()

    targetReturns = np.linspace(
        returnVector.min(),
        returnVector.max(),
        numPortfolios
    )

    frontierRows = []

    for targetReturn in targetReturns:
        result = optimize_target_return(
            expectedReturns=returnVector,
            covarianceMatrix=covarianceArray,
            targetReturn=targetReturn
        )

        if not result.success:
            continue

        weights = result.x

        portfolioReturn = float(weights @ returnVector)
        portfolioVariance = portfolio_variance(
            weights,
            covarianceArray
        )
        portfolioVolatility = np.sqrt(portfolioVariance)

        if portfolioVolatility > 0:
            sharpeRatio = (
                portfolioReturn - riskFreeRate
            ) / portfolioVolatility
        else:
            sharpeRatio = np.nan

        row = {
            "Return": portfolioReturn,
            "Volatility": portfolioVolatility,
            "SharpeRatio": sharpeRatio
        }

        for ticker, weight in zip(returnData.columns, weights):
            row[ticker] = weight

        frontierRows.append(row)

    frontierData = pd.DataFrame(frontierRows)

    if frontierData.empty:
        raise RuntimeError(
            "No feasible portfolios were found by the optimizer."
        )

    bestIndex = frontierData["SharpeRatio"].idxmax()
    optimalPortfolio = frontierData.loc[bestIndex].copy()

    return (
        frontierData,
        optimalPortfolio,
        expectedReturns,
        covarianceMatrix
    )

def plot_efficient_frontier(frontierData,optimalPortfolio, riskFreeRate = 0.0):
    """
    Plot the mean-variance frontier, maximum-Sharpe portfolio, and capital market line.
    """
    minimumVarianceIndex = frontierData["Volatility"].idxmin()

    # The efficient part begins at the global minimum-variance portfolio.
    efficientFrontier = frontierData.loc[
        minimumVarianceIndex:
    ].copy()

    efficientFrontier = efficientFrontier.sort_values("Volatility")

    optimalVolatility = optimalPortfolio["Volatility"]
    optimalReturn = optimalPortfolio["Return"]
    optimalSharpe = optimalPortfolio["SharpeRatio"]

    maximumVolatility = frontierData["Volatility"].max()

    cmlVolatilities = np.linspace(
        0.0,
        maximumVolatility,
        100
    )

    cmlReturns = (
        riskFreeRate
        + optimalSharpe * cmlVolatilities
    )

    plt.figure(figsize=(10, 7))

    # All constrained minimum-variance portfolios
    plt.scatter(
        frontierData["Volatility"],
        frontierData["Return"],
        s=15,
        label="Minimum-variance boundary"
    )

    # Efficient portion of the boundary
    plt.plot(
        efficientFrontier["Volatility"],
        efficientFrontier["Return"],
        linewidth=2,
        label="Efficient frontier"
    )

    # Maximum-Sharpe portfolio
    plt.scatter(
        optimalVolatility,
        optimalReturn,
        s=120,
        marker="*",
        label="Maximum-Sharpe portfolio",
        zorder=5
    )

    # Capital market line
    plt.plot(
        cmlVolatilities,
        cmlReturns,
        linewidth=2,
        label="Capital market line"
    )

    # Risk-free asset
    plt.scatter(
        0.0,
        riskFreeRate,
        s=80,
        label="Risk-free asset",
        zorder=5
    )

    plt.xlabel("Annualized Standard Deviation")
    plt.ylabel("Annualized Expected Return")
    plt.title("Mean-Variance Efficient Frontier")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show(block = True)

def plot_weekly_return_cdfs(marketData, portfolioWeights, grayAmount = 0.55):
    """
    Plot empirical CDFs of weekly asset and portfolio returns.
    """

    returnData = marketData.copy().dropna()

    # Compound daily returns into weekly returns
    weeklyReturns = (
        (1.0 + returnData)
        .resample("W-FRI")
        .prod()
        - 1.0
    ).dropna()

    # Match portfolio weights with ticker ordering
    portfolioWeights = portfolioWeights.reindex(
        weeklyReturns.columns
    )

    # Constant-weight weekly portfolio returns
    weeklyPortfolioReturns = (
        weeklyReturns @ portfolioWeights
    )

    plt.figure(figsize=(11, 7))

    baseColors = plt.cm.tab10.colors

    # Plot individual asset CDFs
    for index, ticker in enumerate(
        weeklyReturns.columns
    ):
        sortedReturns = np.sort(
            weeklyReturns[ticker].to_numpy()
        )

        cumulativeProbabilities = (
            np.arange(
                1,
                len(sortedReturns) + 1
            )
            / len(sortedReturns)
        )

        baseColor = baseColors[
            index % len(baseColors)
        ]

        mutedColor = mute_color(
            baseColor,
            grayAmount
        )

        plt.step(
            sortedReturns,
            cumulativeProbabilities,
            where="post",
            color=mutedColor,
            linewidth=1.4,
            alpha=0.80,
            label=ticker,
            zorder=2
        )

    # Calculate optimized portfolio empirical CDF
    sortedPortfolioReturns = np.sort(
        weeklyPortfolioReturns.to_numpy()
    )

    portfolioCumulativeProbabilities = (
        np.arange(
            1,
            len(sortedPortfolioReturns) + 1
        )
        / len(sortedPortfolioReturns)
    )

    # Emphasize the optimized portfolio
    plt.step(
        sortedPortfolioReturns,
        portfolioCumulativeProbabilities,
        where="post",
        color="tab:blue",
        linewidth=3.2,
        alpha=1.0,
        label="Optimized Portfolio",
        zorder=10
    )

    plt.axvline(
        x=0.0,
        color="black",
        linestyle="--",
        linewidth=0.9,
        alpha=0.45
    )

    plt.xlabel("Weekly Return")
    plt.ylabel("Cumulative Probability")
    plt.title(
        "Empirical CDF of Weekly Returns"
    )

    plt.grid(
        True,
        alpha=0.25
    )

    plt.legend()
    plt.tight_layout()
    plt.show()

def calculate_betas(marketData, benchmarkReturns, portfolioWeights):
    """
    Calculate the beta of each stock and the portfolio.
    """

    # Align benchmark returns with the stock return dates
    combinedReturns = marketData.copy()
    combinedReturns["Benchmark"] = benchmarkReturns
    combinedReturns = combinedReturns.dropna()
    benchmarkVariance = combinedReturns["Benchmark"].var()

    betas = pd.Series(
        index=marketData.columns,
        dtype=float
    )

    # Calculate the beta of each individual stock
    for ticker in marketData.columns:
        covariance = combinedReturns[
            [ticker, "Benchmark"]
        ].cov().loc[ticker, "Benchmark"]

        betas[ticker] = covariance / benchmarkVariance

    # Match the weights to the ticker ordering
    portfolioWeights = portfolioWeights.reindex(
        marketData.columns
    )

    # Portfolio beta is the weighted average of asset betas
    portfolioBeta = portfolioWeights @ betas

    betas["Portfolio"] = portfolioBeta

    return betas

def calculate_jensen_indices(marketData, benchmarkReturns, portfolioWeights, riskFreeRate = 0.0, periodsPerYear = 252):
    """
    Calculate the annualized Jensen index of each stock and the portfolio.
    """

    # Align stock and benchmark returns by date
    combinedReturns = marketData.copy()
    combinedReturns["Benchmark"] = benchmarkReturns
    combinedReturns = combinedReturns.dropna()

    # Convert the annual risk-free rate to a periodic rate
    periodicRiskFreeRate = (
        (1.0 + riskFreeRate) ** (1.0 / periodsPerYear)
        - 1.0
    )

    benchmarkExcessReturns = (
        combinedReturns["Benchmark"]
        - periodicRiskFreeRate
    )

    benchmarkVariance = benchmarkExcessReturns.var()

    jensenIndices = pd.Series(
        index=marketData.columns,
        dtype=float
    )

    # Calculate Jensen index for each stock
    for ticker in marketData.columns:
        stockExcessReturns = (
            combinedReturns[ticker]
            - periodicRiskFreeRate
        )

        beta = (
            stockExcessReturns.cov(benchmarkExcessReturns)
            / benchmarkVariance
        )

        periodicJensenIndex = (
            stockExcessReturns.mean()
            - beta * benchmarkExcessReturns.mean()
        )

        jensenIndices[ticker] = (
            periodicJensenIndex * periodsPerYear
        )

    # Match portfolio weights to the ticker order
    portfolioWeights = portfolioWeights.reindex(
        marketData.columns
    )

    # Calculate the portfolio return series
    portfolioReturns = (
        combinedReturns[marketData.columns]
        @ portfolioWeights
    )

    portfolioExcessReturns = (
        portfolioReturns
        - periodicRiskFreeRate
    )

    portfolioBeta = (
        portfolioExcessReturns.cov(benchmarkExcessReturns)
        / benchmarkVariance
    )

    periodicPortfolioJensenIndex = (
        portfolioExcessReturns.mean()
        - portfolioBeta * benchmarkExcessReturns.mean()
    )

    jensenIndices["Portfolio"] = (
        periodicPortfolioJensenIndex
        * periodsPerYear
    )

    return jensenIndices

def calculate_sharpe_ratios(marketData, portfolioWeights, riskFreeRate = 0.0, periodsPerYear = 252):
    """
    Calculate annualized Sharpe ratios for each stock and the portfolio.
    """

    returnData = marketData.dropna()

    # Convert annual risk-free rate to a periodic rate
    periodicRiskFreeRate = (
        (1.0 + riskFreeRate) ** (1.0 / periodsPerYear)
        - 1.0
    )

    sharpeRatios = pd.Series(
        index=returnData.columns,
        dtype=float
    )

    # Calculate the Sharpe ratio for each stock
    for ticker in returnData.columns:
        excessReturns = (
            returnData[ticker]
            - periodicRiskFreeRate
        )

        if excessReturns.std() == 0:
            raise ValueError(
                f"{ticker} has zero return volatility."
            )

        sharpeRatios[ticker] = (
            excessReturns.mean()
            / excessReturns.std()
            * np.sqrt(periodsPerYear)
        )

    # Align portfolio weights with the return columns
    portfolioWeights = portfolioWeights.reindex(
        returnData.columns
    )

    if portfolioWeights.isna().any():
        raise ValueError(
            "Portfolio weights are missing for one or more tickers."
        )

    # Calculate the portfolio return series
    portfolioReturns = (
        returnData @ portfolioWeights
    )

    portfolioExcessReturns = (
        portfolioReturns
        - periodicRiskFreeRate
    )

    if portfolioExcessReturns.std() == 0:
        raise ValueError(
            "The portfolio has zero return volatility."
        )

    sharpeRatios["Portfolio"] = (
        portfolioExcessReturns.mean()
        / portfolioExcessReturns.std()
        * np.sqrt(periodsPerYear)
    )

    return sharpeRatios

def plot_portfolio_growth(marketData, portfolioWeights ,initialInvestment = 100.0,grayAmount = 0.55):
    """
    Plot normalized growth of each stock and the optimized portfolio.
    """

    returnData = marketData.copy().dropna()

    # Align portfolio weights with the marketData columns
    portfolioWeights = portfolioWeights.reindex(
        returnData.columns
    )

    # Calculate growth of a 100% investment in each stock
    assetGrowth = (
        (1.0 + returnData).cumprod()
        * initialInvestment
    )

    # Normalize each asset to begin at the initial investment
    assetGrowth = (
        assetGrowth
        / assetGrowth.iloc[0]
        * initialInvestment
    )

    # Calculate constant-weight optimized portfolio returns
    portfolioReturns = (
        returnData @ portfolioWeights
    )

    optimizedGrowth = (
        (1.0 + portfolioReturns).cumprod()
        * initialInvestment
    )

    optimizedGrowth = (
        optimizedGrowth
        / optimizedGrowth.iloc[0]
        * initialInvestment
    )

    growthData = assetGrowth.copy()
    growthData["Optimized Portfolio"] = optimizedGrowth

    plt.figure(figsize=(13, 7))
    baseColors = plt.cm.tab10.colors

    for index, ticker in enumerate(returnData.columns):
        baseColor = baseColors[
            index % len(baseColors)
        ]

        mutedColor = mute_color(
            baseColor,
            grayAmount
        )

        plt.plot(
            assetGrowth.index,
            assetGrowth[ticker],
            color=mutedColor,
            linewidth=1.4,
            alpha=0.80,
            label=f"{ticker} (100%)",
            zorder=2
        )

    # Emphasize the optimized portfolio
    plt.plot(
        optimizedGrowth.index,
        optimizedGrowth,
        color="tab:blue",
        linewidth=3.2,
        alpha=1.0,
        label="Optimized Portfolio",
        zorder=10
    )

    plt.axhline(
        y=initialInvestment,
        color="black",
        linestyle="--",
        linewidth=0.8,
        alpha=0.4
    )

    plt.xlabel("Date")
    plt.ylabel("Portfolio Value")
    plt.title(
        "Portfolio Growth Over Time "
        f"(Initial Investment = {initialInvestment:,.0f})"
    )

    plt.grid(
        True,
        alpha=0.25
    )

    plt.legend()
    plt.tight_layout()
    plt.show()

    return growthData

def plot_rolling_monthly_var(marketData,portfolioWeights,confidenceLevel = 0.95,estimationWindowDays = 252,horizonDays = 21,grayAmount = 0.55):
    """
    Plot rolling historical monthly VaR for each stock and the portfolio.
    """

    returnData = marketData.copy().dropna()

    # Align weights with the ticker ordering
    portfolioWeights = portfolioWeights.reindex(
        returnData.columns
    )

    if portfolioWeights.isna().any():
        missingTickers = portfolioWeights[
            portfolioWeights.isna()
        ].index.tolist()

        raise ValueError(
            f"Portfolio weights are missing for: {missingTickers}"
        )

    if not np.isclose(
        portfolioWeights.sum(),
        1.0
    ):
        raise ValueError(
            "Portfolio weights must sum to 1.0."
        )

    # Daily returns of the constant-weight optimized portfolio
    portfolioReturns = (
        returnData @ portfolioWeights
    )

    # Combine individual stock and portfolio returns
    combinedReturns = returnData.copy()
    combinedReturns["Optimized Portfolio"] = (
        portfolioReturns
    )

    # Calculate overlapping monthly returns
    monthlyReturns = (
        (1.0 + combinedReturns)
        .rolling(
            window=horizonDays,
            min_periods=horizonDays
        )
        .apply(
            np.prod,
            raw=True
        )
        - 1.0
    )

    # Historical VaR is the negative lower-tail return quantile
    rollingVaR = (
        -monthlyReturns
        .rolling(
            window=estimationWindowDays,
            min_periods=estimationWindowDays
        )
        .quantile(
            1.0 - confidenceLevel
        )
    )

    rollingVaR = rollingVaR.dropna(
        how="all"
    )

    if rollingVaR.empty:
        requiredObservations = (
            horizonDays
            + estimationWindowDays
            - 1
        )

        raise ValueError(
            "Not enough return observations to calculate rolling VaR. "
            f"Approximately {requiredObservations} observations are required."
        )

    plt.figure(figsize=(13, 7))

    baseColors = plt.cm.tab10.colors

    # Plot individual stock VaRs using muted colors
    for index, ticker in enumerate(
        returnData.columns
    ):
        baseColor = baseColors[
            index % len(baseColors)
        ]

        mutedColor = mute_color(
            baseColor,
            grayAmount
        )

        plt.plot(
            rollingVaR.index,
            rollingVaR[ticker] * 100.0,
            color=mutedColor,
            linewidth=1.4,
            alpha=0.80,
            label=ticker,
            zorder=2
        )

    # Plot optimized portfolio VaR prominently
    plt.plot(
        rollingVaR.index,
        rollingVaR["Optimized Portfolio"] * 100.0,
        color="tab:blue",
        linewidth=3.2,
        alpha=1.0,
        label="Optimized Portfolio",
        zorder=10
    )

    plt.axhline(
        y=0.0,
        color="black",
        linestyle="--",
        linewidth=0.8,
        alpha=0.40
    )

    plt.xlabel("Date")
    plt.ylabel("Monthly VaR (%)")

    plt.title(
        f"Rolling {confidenceLevel:.0%} "
        f"One-Month Historical VaR"
    )

    plt.grid(
        True,
        alpha=0.25
    )

    plt.legend()
    plt.tight_layout()
    plt.show()

    return rollingVaR
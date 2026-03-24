"""
Data Preparation for Markowitz Portfolio Optimization
======================================================
Loads mutual fund data and prepares matrices for portfolio optimization.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os

# Get the directory where this script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data")
FUND_UNIVERSE_PATH = os.path.join(BASE_DIR, "..", "DataCollection", "fund_universe.json")

# ============================================================
# LOAD DATA
# ============================================================

def load_fund_universe():
    """Load fund universe configuration."""
    with open(FUND_UNIVERSE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_returns_data():
    """Load the monthly returns matrix."""
    returns_path = os.path.join(DATA_DIR, "fund_returns.csv")
    df = pd.read_csv(returns_path, index_col=0, parse_dates=True)
    return df


def load_fund_metadata():
    """Load fund metadata."""
    metadata_path = os.path.join(DATA_DIR, "fund_metadata.csv")
    return pd.read_csv(metadata_path)


def load_correlation_matrix():
    """Load pre-computed correlation matrix."""
    corr_path = os.path.join(DATA_DIR, "correlation_matrix_full.csv")
    return pd.read_csv(corr_path, index_col=0)


def load_covariance_matrix():
    """Load pre-computed covariance matrix."""
    cov_path = os.path.join(DATA_DIR, "covariance_matrix_full.csv")
    return pd.read_csv(cov_path, index_col=0)


# ============================================================
# DATA ANALYSIS
# ============================================================

def calculate_statistics(returns_df: pd.DataFrame, metadata_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate comprehensive statistics for each fund.
    
    Returns DataFrame with annualized returns, volatility, Sharpe ratios, etc.
    """
    fund_universe = load_fund_universe()
    risk_free_rate = fund_universe.get('risk_free_rate', 0.065)
    
    stats = []
    for col in returns_df.columns:
        returns = returns_df[col].dropna()
        
        # Get metadata for this fund
        meta = metadata_df[metadata_df['scheme_code'] == int(col)].iloc[0] if len(metadata_df[metadata_df['scheme_code'] == int(col)]) > 0 else None
        
        # Calculate statistics
        mean_monthly = returns.mean()
        std_monthly = returns.std()
        
        # Annualize
        annualized_return = (1 + mean_monthly) ** 12 - 1
        annualized_vol = std_monthly * np.sqrt(12)
        
        # Sharpe ratio (annualized)
        sharpe_ratio = (annualized_return - risk_free_rate) / annualized_vol if annualized_vol > 0 else 0
        
        # Sortino ratio (using downside deviation)
        downside_returns = returns[returns < 0]
        downside_std = downside_returns.std() * np.sqrt(12) if len(downside_returns) > 0 else 0
        sortino_ratio = (annualized_return - risk_free_rate) / downside_std if downside_std > 0 else 0
        
        # Max drawdown
        cumulative = (1 + returns).cumprod()
        rolling_max = cumulative.cummax()
        drawdown = (cumulative - rolling_max) / rolling_max
        max_drawdown = drawdown.min()
        
        stats.append({
            'scheme_code': col,
            'name': meta['name'] if meta is not None else col,
            'category': meta['category'] if meta is not None else 'unknown',
            'sub_category': meta['sub_category'] if meta is not None else 'unknown',
            'mean_monthly_return': mean_monthly,
            'annualized_return': annualized_return,
            'monthly_volatility': std_monthly,
            'annualized_volatility': annualized_vol,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'max_drawdown': max_drawdown,
            'min_return': returns.min(),
            'max_return': returns.max(),
            'skewness': returns.skew(),
            'kurtosis': returns.kurtosis()
        })
    
    return pd.DataFrame(stats)


def get_expected_returns(returns_df: pd.DataFrame, method: str = 'historical') -> pd.Series:
    """
    Calculate expected returns for each fund.
    
    Args:
        returns_df: Monthly returns DataFrame
        method: 'historical' for mean historical returns, 
                'ewma' for exponentially weighted moving average
    
    Returns:
        Series of expected monthly returns for each fund
    """
    if method == 'historical':
        return returns_df.mean()
    elif method == 'ewma':
        # Give more weight to recent returns
        return returns_df.ewm(span=12).mean().iloc[-1]
    else:
        raise ValueError(f"Unknown method: {method}")


def get_risk_constraints(risk_bucket: str, fund_metadata: pd.DataFrame) -> dict:
    """
    Get allocation constraints based on risk bucket.
    
    Args:
        risk_bucket: 'Conservative', 'Moderate', or 'Aggressive'
        fund_metadata: DataFrame with fund metadata
    
    Returns:
        dict with 'min_weights' and 'max_weights' for each fund
    """
    # Define constraints by risk bucket
    constraints = {
        'Conservative': {
            'equity_max': 0.30,
            'debt_min': 0.50,
            'gold_max': 0.10,
            'international_max': 0.05
        },
        'Moderate': {
            'equity_max': 0.60,
            'debt_min': 0.25,
            'gold_max': 0.10,
            'international_max': 0.10
        },
        'Aggressive': {
            'equity_max': 0.85,
            'debt_min': 0.05,
            'gold_max': 0.10,
            'international_max': 0.15
        }
    }
    
    bucket_constraints = constraints.get(risk_bucket, constraints['Moderate'])
    
    # Build per-fund constraints
    min_weights = {}
    max_weights = {}
    
    for _, fund in fund_metadata.iterrows():
        scheme_code = str(fund['scheme_code'])
        category = fund['category']
        
        # Default bounds
        min_weights[scheme_code] = 0.0
        
        if category == 'equity':
            # Distribute equity max across equity funds
            num_equity = len(fund_metadata[fund_metadata['category'] == 'equity'])
            max_weights[scheme_code] = bucket_constraints['equity_max'] / num_equity * 2
        elif category == 'debt':
            # Debt funds can have higher allocation
            max_weights[scheme_code] = 0.40
        elif category == 'gold':
            max_weights[scheme_code] = bucket_constraints['gold_max']
        elif category == 'international':
            max_weights[scheme_code] = bucket_constraints['international_max']
        else:
            max_weights[scheme_code] = 0.20
        
        # Cap at 40% per fund to ensure diversification
        max_weights[scheme_code] = min(max_weights[scheme_code], 0.40)
    
    return {
        'min_weights': min_weights,
        'max_weights': max_weights,
        'category_constraints': bucket_constraints
    }


# ============================================================
# VISUALIZATION
# ============================================================

def plot_correlation_heatmap(correlation_matrix: pd.DataFrame, metadata_df: pd.DataFrame, save_path: str = None):
    """Plot correlation heatmap with fund names."""
    # Create name mapping
    name_map = dict(zip(metadata_df['scheme_code'].astype(str), 
                        metadata_df['name'].str[:20]))
    
    # Rename columns and index
    corr_named = correlation_matrix.rename(columns=name_map, index=name_map)
    
    plt.figure(figsize=(14, 12))
    sns.heatmap(corr_named, annot=True, cmap='RdYlGn', center=0,
                fmt='.2f', linewidths=0.5, 
                annot_kws={'size': 8},
                vmin=-1, vmax=1)
    plt.title('Fund Correlation Matrix', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    return plt.gcf()


def plot_risk_return(stats_df: pd.DataFrame, save_path: str = None):
    """Plot risk-return scatter plot."""
    plt.figure(figsize=(12, 8))
    
    # Color by category
    categories = stats_df['category'].unique()
    colors = plt.cm.Set2(np.linspace(0, 1, len(categories)))
    color_map = dict(zip(categories, colors))
    
    for _, row in stats_df.iterrows():
        color = color_map[row['category']]
        plt.scatter(row['annualized_volatility'] * 100, 
                   row['annualized_return'] * 100,
                   s=200, c=[color], edgecolors='black', linewidth=1,
                   label=row['category'] if row['category'] not in plt.gca().get_legend_handles_labels()[1] else '')
        
        # Add fund name label
        plt.annotate(row['name'][:15], 
                    (row['annualized_volatility'] * 100, row['annualized_return'] * 100),
                    textcoords="offset points", xytext=(5, 5), fontsize=8)
    
    plt.xlabel('Annualized Volatility (%)', fontsize=12)
    plt.ylabel('Annualized Return (%)', fontsize=12)
    plt.title('Risk-Return Profile of Mutual Funds', fontsize=14, fontweight='bold')
    plt.legend(title='Category', loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    return plt.gcf()


def plot_returns_distribution(returns_df: pd.DataFrame, metadata_df: pd.DataFrame, save_path: str = None):
    """Plot return distributions for all funds."""
    n_funds = len(returns_df.columns)
    n_cols = 3
    n_rows = (n_funds + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = axes.flatten()
    
    name_map = dict(zip(metadata_df['scheme_code'].astype(str), 
                        metadata_df['name'].str[:25]))
    
    for i, col in enumerate(returns_df.columns):
        ax = axes[i]
        returns = returns_df[col].dropna()
        
        ax.hist(returns, bins=20, alpha=0.7, edgecolor='black')
        ax.axvline(returns.mean(), color='red', linestyle='--', 
                   label=f'Mean: {returns.mean()*100:.2f}%')
        ax.set_title(name_map.get(col, col), fontsize=10)
        ax.set_xlabel('Monthly Return')
        ax.legend(fontsize=8)
    
    # Hide unused subplots
    for i in range(n_funds, len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle('Monthly Return Distributions', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    return fig


# ============================================================
# MAIN
# ============================================================

def main():
    """Main function to run data preparation and analysis."""
    print("\n" + "=" * 60)
    print("MARKOWITZ PORTFOLIO OPTIMIZATION - DATA PREPARATION")
    print("=" * 60)
    
    # Load data
    print("\n--- Loading Data ---")
    returns_df = load_returns_data()
    metadata_df = load_fund_metadata()
    correlation_matrix = load_correlation_matrix()
    covariance_matrix = load_covariance_matrix()
    fund_universe = load_fund_universe()
    
    print(f"Returns data shape: {returns_df.shape}")
    print(f"Number of funds: {len(metadata_df)}")
    print(f"Date range: {returns_df.index.min()} to {returns_df.index.max()}")
    
    # Calculate statistics
    print("\n--- Calculating Statistics ---")
    stats_df = calculate_statistics(returns_df, metadata_df)
    
    # Save statistics
    stats_path = os.path.join(DATA_DIR, "fund_statistics.csv")
    stats_df.to_csv(stats_path, index=False)
    print(f"Saved: {stats_path}")
    
    # Print summary
    print("\n" + "=" * 60)
    print("FUND STATISTICS SUMMARY")
    print("=" * 60)
    
    print(f"\nRisk-Free Rate: {fund_universe['risk_free_rate']*100:.1f}%")
    
    print("\n--- By Category ---")
    for category in stats_df['category'].unique():
        cat_funds = stats_df[stats_df['category'] == category]
        print(f"\n{category.upper()} ({len(cat_funds)} funds):")
        for _, row in cat_funds.iterrows():
            print(f"  {row['name'][:35]:35s} | Return: {row['annualized_return']*100:6.2f}% | Vol: {row['annualized_volatility']*100:6.2f}% | Sharpe: {row['sharpe_ratio']:5.2f}")
    
    # Print expected returns for optimizer
    print("\n" + "=" * 60)
    print("EXPECTED RETURNS (for Markowitz Optimizer)")
    print("=" * 60)
    
    expected_returns = get_expected_returns(returns_df, method='historical')
    print("\nMonthly Expected Returns:")
    for code, ret in expected_returns.items():
        name = metadata_df[metadata_df['scheme_code'] == int(code)]['name'].values[0][:30]
        print(f"  {code}: {ret*100:6.3f}% ({name})")
    
    print("\nAnnualized Expected Returns:")
    annualized = (1 + expected_returns) ** 12 - 1
    for code, ret in annualized.items():
        name = metadata_df[metadata_df['scheme_code'] == int(code)]['name'].values[0][:30]
        print(f"  {code}: {ret*100:6.2f}% ({name})")
    
    # Print correlation highlights
    print("\n" + "=" * 60)
    print("CORRELATION ANALYSIS")
    print("=" * 60)
    
    corr_values = correlation_matrix.values.copy()
    np.fill_diagonal(corr_values, np.nan)
    
    # Find funds with lowest correlation (best for diversification)
    min_idx = np.unravel_index(np.nanargmin(corr_values), corr_values.shape)
    max_idx = np.unravel_index(np.nanargmax(corr_values), corr_values.shape)
    
    funds_list = list(correlation_matrix.columns)
    print(f"\nLowest correlation: {corr_values[min_idx]:.4f}")
    print(f"  Between: {funds_list[min_idx[0]]} and {funds_list[min_idx[1]]}")
    print(f"\nHighest correlation: {corr_values[max_idx]:.4f}")
    print(f"  Between: {funds_list[max_idx[0]]} and {funds_list[max_idx[1]]}")
    
    # Average correlation
    avg_corr = np.nanmean(corr_values)
    print(f"\nAverage correlation: {avg_corr:.4f}")
    
    # Generate visualizations
    print("\n--- Generating Visualizations ---")
    
    plot_correlation_heatmap(correlation_matrix, metadata_df, 
                            os.path.join(DATA_DIR, "correlation_heatmap.png"))
    
    plot_risk_return(stats_df, 
                    os.path.join(DATA_DIR, "risk_return_scatter.png"))
    
    plot_returns_distribution(returns_df, metadata_df,
                             os.path.join(DATA_DIR, "returns_distributions.png"))
    
    print("\n" + "=" * 60)
    print("DATA PREPARATION COMPLETE!")
    print("=" * 60)
    print("\nReady for Markowitz optimization. Run optimizer.py next.")


if __name__ == "__main__":
    main()

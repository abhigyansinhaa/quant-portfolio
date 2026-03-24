"""
Mutual Fund NAV Data Scraper
============================
Fetches historical NAV data from MFAPI.in for selected mutual funds.
Converts to monthly returns and stores for portfolio optimization.
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import os
import time

# Get the directory where this script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data")
FUND_UNIVERSE_PATH = os.path.join(BASE_DIR, "fund_universe.json")


def load_fund_universe():
    """Load the fund universe configuration."""
    with open(FUND_UNIVERSE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def fetch_nav_data(scheme_code: int, retries: int = 3) -> dict:
    """
    Fetch NAV data for a given scheme code from MFAPI.in
    
    Args:
        scheme_code: AMFI scheme code for the mutual fund
        retries: Number of retry attempts for failed requests
    
    Returns:
        dict with 'meta' and 'data' keys containing fund info and NAV history
    """
    url = f"https://api.mfapi.in/mf/{scheme_code}"
    
    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            # Validate response structure
            if 'status' in data and data.get('status') == 'FAILED':
                print(f"  API returned FAILED status for scheme {scheme_code}")
                return None
            
            return data
        except requests.exceptions.RequestException as e:
            print(f"  Attempt {attempt + 1}/{retries} failed for scheme {scheme_code}: {e}")
            if attempt < retries - 1:
                time.sleep(2)  # Wait before retrying
        except json.JSONDecodeError as e:
            print(f"  JSON decode error for scheme {scheme_code}: {e}")
            if attempt < retries - 1:
                time.sleep(2)
    
    return None


def nav_to_dataframe(nav_data: dict) -> pd.DataFrame:
    """
    Convert NAV API response to a pandas DataFrame.
    
    Args:
        nav_data: API response with 'data' containing NAV history
    
    Returns:
        DataFrame with 'date' and 'nav' columns, sorted by date ascending
    """
    if not nav_data or 'data' not in nav_data:
        return pd.DataFrame()
    
    data = nav_data['data']
    
    # Handle empty data
    if not data or len(data) == 0:
        return pd.DataFrame()
    
    df = pd.DataFrame(data)
    
    # Check if required columns exist
    if 'date' not in df.columns or 'nav' not in df.columns:
        print(f"    Warning: Unexpected columns in response: {df.columns.tolist()}")
        return pd.DataFrame()
    
    # Try multiple date formats
    date_formats = ['%d-%m-%Y', '%Y-%m-%d', '%d/%m/%Y']
    for fmt in date_formats:
        try:
            df['date'] = pd.to_datetime(df['date'], format=fmt)
            break
        except (ValueError, TypeError):
            continue
    else:
        # If none of the formats work, try pandas auto-detection
        try:
            df['date'] = pd.to_datetime(df['date'], dayfirst=True)
        except Exception as e:
            print(f"    Warning: Could not parse dates: {e}")
            return pd.DataFrame()
    
    # Convert NAV to float
    df['nav'] = pd.to_numeric(df['nav'], errors='coerce')
    
    # Drop rows with NaN values
    df = df.dropna()
    
    # Sort by date ascending
    df = df.sort_values('date').reset_index(drop=True)
    
    return df


def calculate_monthly_returns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Resample daily NAV data to monthly and calculate returns.
    
    Args:
        df: DataFrame with 'date' and 'nav' columns
    
    Returns:
        DataFrame with monthly NAV and returns
    """
    if df.empty:
        return pd.DataFrame()
    
    # Set date as index
    df = df.set_index('date')
    
    # Resample to month-end, taking the last NAV of each month
    monthly = df['nav'].resample('ME').last().to_frame()
    
    # Calculate monthly returns
    monthly['return'] = monthly['nav'].pct_change()
    
    # Drop the first row (NaN return)
    monthly = monthly.dropna()
    
    # Reset index
    monthly = monthly.reset_index()
    monthly.columns = ['date', 'nav', 'return']
    
    return monthly


def fetch_all_funds(fund_universe: dict, years: int = 10) -> dict:
    """
    Fetch NAV data for all funds in the universe.
    
    Args:
        fund_universe: Fund configuration from fund_universe.json
        years: Number of years of historical data to fetch
    
    Returns:
        dict mapping scheme_code to DataFrame of monthly returns
    """
    funds_data = {}
    cutoff_date = datetime.now() - timedelta(days=years * 365)
    
    print(f"\n{'='*60}")
    print(f"Fetching NAV data for {len(fund_universe['funds'])} funds")
    print(f"Historical period: {years} years (from {cutoff_date.strftime('%Y-%m-%d')})")
    print(f"{'='*60}\n")
    
    for i, fund in enumerate(fund_universe['funds'], 1):
        scheme_code = fund['scheme_code']
        fund_name = fund['name']
        
        print(f"[{i}/{len(fund_universe['funds'])}] Fetching: {fund_name[:50]}...")
        
        # Fetch NAV data
        nav_data = fetch_nav_data(scheme_code)
        
        if nav_data is None:
            print(f"  ERROR: Failed to fetch data for {fund_name}")
            continue
        
        # Convert to DataFrame
        df = nav_to_dataframe(nav_data)
        
        if df.empty:
            print(f"  ERROR: No data available for {fund_name}")
            continue
        
        # Filter to last N years
        df = df[df['date'] >= cutoff_date]
        
        # Calculate monthly returns
        monthly_df = calculate_monthly_returns(df)
        
        if monthly_df.empty:
            print(f"  ERROR: Could not calculate returns for {fund_name}")
            continue
        
        funds_data[scheme_code] = {
            'meta': fund,
            'data': monthly_df
        }
        
        print(f"  SUCCESS: {len(monthly_df)} months of data (from {monthly_df['date'].min().strftime('%Y-%m')} to {monthly_df['date'].max().strftime('%Y-%m')})")
        
        # Small delay to avoid rate limiting
        time.sleep(0.5)
    
    return funds_data


def create_returns_matrix(funds_data: dict) -> pd.DataFrame:
    """
    Create a combined returns matrix with all funds as columns.
    
    Args:
        funds_data: dict from fetch_all_funds()
    
    Returns:
        DataFrame with date index and fund returns as columns
    """
    returns_list = []
    
    for scheme_code, fund_info in funds_data.items():
        df = fund_info['data'][['date', 'return']].copy()
        df = df.rename(columns={'return': str(scheme_code)})
        df = df.set_index('date')
        returns_list.append(df)
    
    if not returns_list:
        return pd.DataFrame()
    
    # Combine all returns into a single DataFrame
    combined = pd.concat(returns_list, axis=1)
    
    # Forward fill and then drop rows with any NaN
    # This ensures we have aligned data across all funds
    combined = combined.dropna()
    
    return combined


def create_fund_metadata(funds_data: dict) -> pd.DataFrame:
    """
    Create metadata DataFrame for all funds.
    
    Args:
        funds_data: dict from fetch_all_funds()
    
    Returns:
        DataFrame with fund metadata
    """
    metadata = []
    
    for scheme_code, fund_info in funds_data.items():
        meta = fund_info['meta']
        monthly_data = fund_info['data']
        
        # Calculate statistics
        returns = monthly_data['return'].values
        
        metadata.append({
            'scheme_code': scheme_code,
            'name': meta['name'],
            'category': meta['category'],
            'sub_category': meta['sub_category'],
            'risk_level': meta['risk_level'],
            'months_of_data': len(monthly_data),
            'start_date': monthly_data['date'].min().strftime('%Y-%m-%d'),
            'end_date': monthly_data['date'].max().strftime('%Y-%m-%d'),
            'mean_monthly_return': np.mean(returns),
            'annualized_return': (1 + np.mean(returns)) ** 12 - 1,
            'monthly_volatility': np.std(returns),
            'annualized_volatility': np.std(returns) * np.sqrt(12),
            'min_return': np.min(returns),
            'max_return': np.max(returns)
        })
    
    return pd.DataFrame(metadata)


def save_data(funds_data: dict, output_dir: str = None):
    """
    Save all processed data to CSV files.
    
    Args:
        funds_data: dict from fetch_all_funds()
        output_dir: Directory to save files (default: ML/data/)
    """
    if output_dir is None:
        output_dir = DATA_DIR
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"Saving data to: {output_dir}")
    print(f"{'='*60}\n")
    
    # 1. Save individual fund NAV data
    nav_dir = os.path.join(output_dir, "fund_nav")
    os.makedirs(nav_dir, exist_ok=True)
    
    for scheme_code, fund_info in funds_data.items():
        fund_name = fund_info['meta']['name'].replace(' ', '_').replace('-', '_')[:30]
        filename = f"{scheme_code}_{fund_name}.csv"
        fund_info['data'].to_csv(os.path.join(nav_dir, filename), index=False)
    
    print(f"  Saved {len(funds_data)} individual NAV files to {nav_dir}")
    
    # 2. Save combined returns matrix
    returns_matrix = create_returns_matrix(funds_data)
    returns_path = os.path.join(output_dir, "fund_returns.csv")
    returns_matrix.to_csv(returns_path)
    print(f"  Saved combined returns matrix: {returns_path}")
    print(f"    Shape: {returns_matrix.shape}")
    
    # 3. Save fund metadata
    metadata_df = create_fund_metadata(funds_data)
    metadata_path = os.path.join(output_dir, "fund_metadata.csv")
    metadata_df.to_csv(metadata_path, index=False)
    print(f"  Saved fund metadata: {metadata_path}")
    
    # 4. Calculate and save correlation matrix
    correlation_matrix = returns_matrix.corr()
    corr_path = os.path.join(output_dir, "correlation_matrix_full.csv")
    correlation_matrix.to_csv(corr_path)
    print(f"  Saved correlation matrix: {corr_path}")
    
    # 5. Calculate and save covariance matrix
    covariance_matrix = returns_matrix.cov()
    cov_path = os.path.join(output_dir, "covariance_matrix_full.csv")
    covariance_matrix.to_csv(cov_path)
    print(f"  Saved covariance matrix: {cov_path}")
    
    return {
        'returns_matrix': returns_matrix,
        'metadata': metadata_df,
        'correlation_matrix': correlation_matrix,
        'covariance_matrix': covariance_matrix
    }


def print_summary(saved_data: dict):
    """Print a summary of the collected data."""
    returns_matrix = saved_data['returns_matrix']
    metadata = saved_data['metadata']
    correlation_matrix = saved_data['correlation_matrix']
    
    print(f"\n{'='*60}")
    print("DATA COLLECTION SUMMARY")
    print(f"{'='*60}\n")
    
    print(f"Total Funds: {len(metadata)}")
    print(f"Date Range: {returns_matrix.index.min()} to {returns_matrix.index.max()}")
    print(f"Total Months: {len(returns_matrix)}")
    
    print(f"\n--- Funds by Category ---")
    category_counts = metadata.groupby('category').size()
    for cat, count in category_counts.items():
        print(f"  {cat}: {count}")
    
    print(f"\n--- Return Statistics (Annualized) ---")
    for _, row in metadata.iterrows():
        print(f"  {row['name'][:40]}: {row['annualized_return']*100:.2f}% return, {row['annualized_volatility']*100:.2f}% vol")
    
    print(f"\n--- Correlation Highlights ---")
    # Find min and max correlations (excluding diagonal)
    corr_values = correlation_matrix.values
    np.fill_diagonal(corr_values, np.nan)
    min_corr_idx = np.unravel_index(np.nanargmin(corr_values), corr_values.shape)
    max_corr_idx = np.unravel_index(np.nanargmax(corr_values), corr_values.shape)
    
    funds_list = list(correlation_matrix.columns)
    print(f"  Lowest correlation: {corr_values[min_corr_idx]:.4f} between {funds_list[min_corr_idx[0]]} and {funds_list[min_corr_idx[1]]}")
    print(f"  Highest correlation: {corr_values[max_corr_idx]:.4f} between {funds_list[max_corr_idx[0]]} and {funds_list[max_corr_idx[1]]}")


def main():
    """Main function to run the data collection pipeline."""
    print("\n" + "=" * 60)
    print("MUTUAL FUND NAV DATA SCRAPER")
    print("=" * 60)
    
    # Load fund universe
    fund_universe = load_fund_universe()
    print(f"\nLoaded {len(fund_universe['funds'])} funds from fund_universe.json")
    
    # Fetch all NAV data
    funds_data = fetch_all_funds(fund_universe, years=10)
    
    if not funds_data:
        print("\nERROR: No fund data was collected!")
        return
    
    # Save all data
    saved_data = save_data(funds_data)
    
    # Print summary
    print_summary(saved_data)
    
    print(f"\n{'='*60}")
    print("DATA COLLECTION COMPLETE!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()

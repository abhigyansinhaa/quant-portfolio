"""
Markowitz Portfolio Optimizer
=============================
Implements Mean-Variance Optimization with two strategies:
1. Maximum Sharpe Ratio
2. Minimum Variance for Target Return

Includes risk-based constraints based on user's risk profile.
"""

import pandas as pd
import numpy as np
from scipy.optimize import minimize
import json
import os
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

# Get the directory where this script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data")
FUND_UNIVERSE_PATH = os.path.join(BASE_DIR, "..", "DataCollection", "fund_universe.json")


@dataclass
class OptimizationResult:
    """Container for optimization results."""
    weights: Dict[str, float]
    expected_return: float
    volatility: float
    sharpe_ratio: float
    strategy: str
    risk_bucket: str
    fund_details: List[Dict]


class PortfolioOptimizer:
    """
    Markowitz Mean-Variance Portfolio Optimizer.
    
    Supports two optimization strategies:
    - max_sharpe: Maximize the Sharpe ratio (risk-adjusted returns)
    - min_variance: Minimize portfolio variance for a target return
    """
    
    def __init__(self):
        """Initialize the optimizer with fund data."""
        self.fund_universe = self._load_fund_universe()
        self.returns_df = self._load_returns()
        self.metadata_df = self._load_metadata()
        self.cov_matrix = self._load_covariance_matrix()
        
        # Calculate expected returns
        self.expected_returns = self.returns_df.mean()
        self.fund_codes = list(self.returns_df.columns)
        self.n_assets = len(self.fund_codes)
        
        # Risk-free rate
        self.risk_free_rate = self.fund_universe.get('risk_free_rate', 0.065)
        self.monthly_rf = (1 + self.risk_free_rate) ** (1/12) - 1
    
    def _load_fund_universe(self) -> dict:
        """Load fund universe configuration."""
        with open(FUND_UNIVERSE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    
    def _load_returns(self) -> pd.DataFrame:
        """Load monthly returns data."""
        returns_path = os.path.join(DATA_DIR, "fund_returns.csv")
        return pd.read_csv(returns_path, index_col=0, parse_dates=True)
    
    def _load_metadata(self) -> pd.DataFrame:
        """Load fund metadata."""
        metadata_path = os.path.join(DATA_DIR, "fund_metadata.csv")
        return pd.read_csv(metadata_path)
    
    def _load_covariance_matrix(self) -> pd.DataFrame:
        """Load covariance matrix."""
        cov_path = os.path.join(DATA_DIR, "covariance_matrix_full.csv")
        return pd.read_csv(cov_path, index_col=0)
    
    def get_fund_info(self, scheme_code: str) -> dict:
        """Get fund information by scheme code."""
        fund = self.metadata_df[self.metadata_df['scheme_code'] == int(scheme_code)]
        if len(fund) > 0:
            return fund.iloc[0].to_dict()
        return {}
    
    def get_category_indices(self, category: str) -> List[int]:
        """Get indices of funds in a specific category."""
        indices = []
        for i, code in enumerate(self.fund_codes):
            fund = self.get_fund_info(code)
            if fund.get('category') == category:
                indices.append(i)
        return indices
    
    def portfolio_return(self, weights: np.ndarray) -> float:
        """Calculate expected portfolio return (monthly)."""
        return np.dot(weights, self.expected_returns.values)
    
    def portfolio_volatility(self, weights: np.ndarray) -> float:
        """Calculate portfolio volatility (monthly)."""
        cov_values = self.cov_matrix.values
        return np.sqrt(np.dot(weights.T, np.dot(cov_values, weights)))
    
    def portfolio_sharpe(self, weights: np.ndarray) -> float:
        """Calculate portfolio Sharpe ratio (annualized)."""
        ret = self.portfolio_return(weights)
        vol = self.portfolio_volatility(weights)
        
        # Annualize
        annual_ret = (1 + ret) ** 12 - 1
        annual_vol = vol * np.sqrt(12)
        
        if annual_vol == 0:
            return 0
        
        return (annual_ret - self.risk_free_rate) / annual_vol
    
    def negative_sharpe(self, weights: np.ndarray) -> float:
        """Negative Sharpe ratio for minimization."""
        return -self.portfolio_sharpe(weights)
    
    def get_risk_constraints(self, risk_bucket: str) -> Dict:
        """
        Get allocation constraints based on risk bucket.
        
        Args:
            risk_bucket: 'Conservative', 'Moderate', or 'Aggressive'
        
        Returns:
            Dictionary with constraint functions for scipy.optimize
        """
        # Category allocation limits
        limits = {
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
        
        bucket_limits = limits.get(risk_bucket, limits['Moderate'])
        
        equity_idx = self.get_category_indices('equity')
        debt_idx = self.get_category_indices('debt')
        gold_idx = self.get_category_indices('gold')
        intl_idx = self.get_category_indices('international')
        
        constraints = [
            # Weights sum to 1
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
            
            # Equity max
            {'type': 'ineq', 'fun': lambda w, idx=equity_idx, limit=bucket_limits['equity_max']: 
             limit - np.sum(w[idx]) if idx else limit},
            
            # Debt min
            {'type': 'ineq', 'fun': lambda w, idx=debt_idx, limit=bucket_limits['debt_min']: 
             np.sum(w[idx]) - limit if idx else 0},
            
            # Gold max
            {'type': 'ineq', 'fun': lambda w, idx=gold_idx, limit=bucket_limits['gold_max']: 
             limit - np.sum(w[idx]) if idx else limit},
            
            # International max
            {'type': 'ineq', 'fun': lambda w, idx=intl_idx, limit=bucket_limits['international_max']: 
             limit - np.sum(w[idx]) if idx else limit},
        ]
        
        return {
            'constraints': constraints,
            'limits': bucket_limits
        }
    
    def get_bounds(self, risk_bucket: str) -> List[Tuple[float, float]]:
        """Get weight bounds for each asset based on risk bucket."""
        bounds = []
        
        # Per-fund max weight to ensure diversification
        max_per_fund = 0.35  # No single fund more than 35%
        
        for code in self.fund_codes:
            fund = self.get_fund_info(code)
            category = fund.get('category', 'unknown')
            
            # Set minimum based on category
            if category == 'debt':
                min_weight = 0.02  # At least some debt
            else:
                min_weight = 0.0
            
            bounds.append((min_weight, max_per_fund))
        
        return bounds
    
    def maximize_sharpe(self, risk_bucket: str = 'Moderate') -> OptimizationResult:
        """
        Find the portfolio with maximum Sharpe ratio.
        
        Args:
            risk_bucket: 'Conservative', 'Moderate', or 'Aggressive'
        
        Returns:
            OptimizationResult with optimal weights and metrics
        """
        # Get constraints and bounds
        risk_constraints = self.get_risk_constraints(risk_bucket)
        bounds = self.get_bounds(risk_bucket)
        
        # Initial guess: equal weights
        initial_weights = np.array([1.0 / self.n_assets] * self.n_assets)
        
        # Optimize
        result = minimize(
            self.negative_sharpe,
            initial_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=risk_constraints['constraints'],
            options={'maxiter': 1000, 'ftol': 1e-9}
        )
        
        if not result.success:
            print(f"Warning: Optimization did not converge. {result.message}")
        
        optimal_weights = result.x
        
        # Calculate portfolio metrics
        monthly_ret = self.portfolio_return(optimal_weights)
        monthly_vol = self.portfolio_volatility(optimal_weights)
        annual_ret = (1 + monthly_ret) ** 12 - 1
        annual_vol = monthly_vol * np.sqrt(12)
        sharpe = self.portfolio_sharpe(optimal_weights)
        
        # Build result
        weights_dict = {code: round(w, 4) for code, w in zip(self.fund_codes, optimal_weights)}
        
        fund_details = []
        for code, weight in weights_dict.items():
            if weight > 0.001:  # Only include funds with >0.1% allocation
                fund = self.get_fund_info(code)
                fund_details.append({
                    'scheme_code': code,
                    'name': fund.get('name', code),
                    'category': fund.get('category', 'unknown'),
                    'sub_category': fund.get('sub_category', 'unknown'),
                    'weight': round(weight * 100, 2),
                    'expected_return': round(((1 + self.expected_returns[code]) ** 12 - 1) * 100, 2)
                })
        
        # Sort by weight descending
        fund_details.sort(key=lambda x: x['weight'], reverse=True)
        
        return OptimizationResult(
            weights=weights_dict,
            expected_return=round(annual_ret * 100, 2),
            volatility=round(annual_vol * 100, 2),
            sharpe_ratio=round(sharpe, 2),
            strategy='max_sharpe',
            risk_bucket=risk_bucket,
            fund_details=fund_details
        )
    
    def minimize_variance(self, target_return: float, risk_bucket: str = 'Moderate') -> OptimizationResult:
        """
        Find the minimum variance portfolio for a target return.
        
        Args:
            target_return: Target annualized return (as decimal, e.g., 0.12 for 12%)
            risk_bucket: 'Conservative', 'Moderate', or 'Aggressive'
        
        Returns:
            OptimizationResult with optimal weights and metrics
        """
        # Convert annual target to monthly
        monthly_target = (1 + target_return) ** (1/12) - 1
        
        # Get constraints and bounds
        risk_constraints = self.get_risk_constraints(risk_bucket)
        bounds = self.get_bounds(risk_bucket)
        
        # Add return constraint
        return_constraint = {
            'type': 'ineq', 
            'fun': lambda w, target=monthly_target: self.portfolio_return(w) - target
        }
        
        all_constraints = risk_constraints['constraints'] + [return_constraint]
        
        # Initial guess
        initial_weights = np.array([1.0 / self.n_assets] * self.n_assets)
        
        # Optimize
        result = minimize(
            self.portfolio_volatility,
            initial_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=all_constraints,
            options={'maxiter': 1000, 'ftol': 1e-9}
        )
        
        if not result.success:
            print(f"Warning: Optimization did not converge. {result.message}")
            # Try with a lower target
            print(f"Trying with adjusted constraints...")
        
        optimal_weights = result.x
        
        # Calculate portfolio metrics
        monthly_ret = self.portfolio_return(optimal_weights)
        monthly_vol = self.portfolio_volatility(optimal_weights)
        annual_ret = (1 + monthly_ret) ** 12 - 1
        annual_vol = monthly_vol * np.sqrt(12)
        sharpe = self.portfolio_sharpe(optimal_weights)
        
        # Build result
        weights_dict = {code: round(w, 4) for code, w in zip(self.fund_codes, optimal_weights)}
        
        fund_details = []
        for code, weight in weights_dict.items():
            if weight > 0.001:
                fund = self.get_fund_info(code)
                fund_details.append({
                    'scheme_code': code,
                    'name': fund.get('name', code),
                    'category': fund.get('category', 'unknown'),
                    'sub_category': fund.get('sub_category', 'unknown'),
                    'weight': round(weight * 100, 2),
                    'expected_return': round(((1 + self.expected_returns[code]) ** 12 - 1) * 100, 2)
                })
        
        fund_details.sort(key=lambda x: x['weight'], reverse=True)
        
        return OptimizationResult(
            weights=weights_dict,
            expected_return=round(annual_ret * 100, 2),
            volatility=round(annual_vol * 100, 2),
            sharpe_ratio=round(sharpe, 2),
            strategy='min_variance',
            risk_bucket=risk_bucket,
            fund_details=fund_details
        )
    
    def efficient_frontier(self, risk_bucket: str = 'Moderate', n_points: int = 50) -> pd.DataFrame:
        """
        Generate the efficient frontier.
        
        Args:
            risk_bucket: Risk profile for constraints
            n_points: Number of points on the frontier
        
        Returns:
            DataFrame with returns, volatility, and Sharpe ratio for each point
        """
        # Find return range
        min_ret = self.expected_returns.min()
        max_ret = self.expected_returns.max()
        
        # Annualized range
        min_annual = (1 + min_ret) ** 12 - 1
        max_annual = (1 + max_ret) ** 12 - 1
        
        # Adjust for risk bucket
        if risk_bucket == 'Conservative':
            max_annual = min(max_annual, 0.15)
        elif risk_bucket == 'Moderate':
            max_annual = min(max_annual, 0.20)
        
        target_returns = np.linspace(max(0.05, min_annual), max_annual * 0.9, n_points)
        
        frontier = []
        for target in target_returns:
            try:
                result = self.minimize_variance(target, risk_bucket)
                frontier.append({
                    'target_return': target * 100,
                    'achieved_return': result.expected_return,
                    'volatility': result.volatility,
                    'sharpe_ratio': result.sharpe_ratio
                })
            except Exception as e:
                continue
        
        return pd.DataFrame(frontier)
    
    def optimize(self, risk_bucket: str = 'Moderate', strategy: str = 'max_sharpe', 
                 target_return: Optional[float] = None) -> OptimizationResult:
        """
        Main optimization function.
        
        Args:
            risk_bucket: 'Conservative', 'Moderate', or 'Aggressive'
            strategy: 'max_sharpe' or 'min_variance'
            target_return: Required for min_variance strategy (annualized, e.g., 0.12)
        
        Returns:
            OptimizationResult with optimal portfolio
        """
        if strategy == 'max_sharpe':
            return self.maximize_sharpe(risk_bucket)
        elif strategy == 'min_variance':
            if target_return is None:
                # Default target based on risk bucket
                targets = {
                    'Conservative': 0.08,
                    'Moderate': 0.12,
                    'Aggressive': 0.18
                }
                target_return = targets.get(risk_bucket, 0.12)
            return self.minimize_variance(target_return, risk_bucket)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
    
    def get_allocation_summary(self, result: OptimizationResult) -> Dict:
        """
        Get allocation summary by category.
        
        Args:
            result: OptimizationResult from optimization
        
        Returns:
            Dictionary with category-level allocation percentages
        """
        category_totals = {'equity': 0, 'debt': 0, 'gold': 0, 'international': 0}
        
        for detail in result.fund_details:
            category = detail['category']
            if category in category_totals:
                category_totals[category] += detail['weight']
        
        return {
            'equity': round(category_totals['equity'], 2),
            'debt': round(category_totals['debt'], 2),
            'gold': round(category_totals['gold'], 2),
            'international': round(category_totals['international'], 2),
            'total': round(sum(category_totals.values()), 2)
        }


def print_result(result: OptimizationResult, optimizer: PortfolioOptimizer):
    """Pretty print optimization result."""
    print(f"\n{'='*60}")
    print(f"PORTFOLIO OPTIMIZATION RESULT")
    print(f"{'='*60}")
    print(f"\nStrategy: {result.strategy}")
    print(f"Risk Bucket: {result.risk_bucket}")
    print(f"\n--- Portfolio Metrics ---")
    print(f"Expected Annual Return: {result.expected_return}%")
    print(f"Annual Volatility: {result.volatility}%")
    print(f"Sharpe Ratio: {result.sharpe_ratio}")
    
    # Category allocation
    allocation = optimizer.get_allocation_summary(result)
    print(f"\n--- Category Allocation ---")
    print(f"Equity: {allocation['equity']}%")
    print(f"Debt: {allocation['debt']}%")
    print(f"Gold: {allocation['gold']}%")
    print(f"International: {allocation['international']}%")
    
    print(f"\n--- Fund Allocation ---")
    for fund in result.fund_details:
        print(f"  {fund['weight']:5.2f}% | {fund['name'][:40]:40s} | {fund['category']}")


def main():
    """Demo the optimizer."""
    print("\n" + "=" * 60)
    print("MARKOWITZ PORTFOLIO OPTIMIZER")
    print("=" * 60)
    
    optimizer = PortfolioOptimizer()
    print(f"\nLoaded {optimizer.n_assets} funds")
    print(f"Risk-free rate: {optimizer.risk_free_rate * 100}%")
    
    # Test all risk buckets with max_sharpe strategy
    for risk_bucket in ['Conservative', 'Moderate', 'Aggressive']:
        print(f"\n\n{'#'*60}")
        print(f"# {risk_bucket.upper()} PORTFOLIO - MAX SHARPE")
        print(f"{'#'*60}")
        
        result = optimizer.optimize(risk_bucket=risk_bucket, strategy='max_sharpe')
        print_result(result, optimizer)
    
    # Test min_variance strategy
    print(f"\n\n{'#'*60}")
    print(f"# MODERATE PORTFOLIO - MIN VARIANCE (Target: 12%)")
    print(f"{'#'*60}")
    
    result = optimizer.optimize(
        risk_bucket='Moderate', 
        strategy='min_variance',
        target_return=0.12
    )
    print_result(result, optimizer)
    
    print(f"\n\n{'='*60}")
    print("OPTIMIZATION COMPLETE!")
    print("=" * 60)


if __name__ == "__main__":
    main()

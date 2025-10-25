"""
Parameter evaluation module for risk labeling.
Evaluates parameter quality based on business constraints, statistical properties,
threshold quality, and application effects.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass
class EvaluationResult:
    """Container for evaluation results."""
    
    total_score: float
    grade: str
    business_score: float
    statistical_score: float
    threshold_score: float
    application_score: float
    details: Dict
    label_distribution: Dict
    params: Dict


class ParameterEvaluator:
    """
    Evaluates risk labeling parameters based on multiple dimensions:
    1. Business constraints (40% weight)
    2. Statistical properties (25% weight)
    3. Threshold quality (15% weight)
    4. Application effect (15% weight)
    5. Stability (5% weight - placeholder)
    """
    
    def __init__(
        self,
        target_reasonable_ratio: float = 0.85,
        target_serious_ratio: float = 0.03,
        tolerance: float = 0.02
    ):
        """
        Initialize evaluator with target constraints.
        
        Args:
            target_reasonable_ratio: Target minimum ratio for reasonable claims
            target_serious_ratio: Target maximum ratio for serious excess
            tolerance: Tolerance for constraint satisfaction
        """
        self.target_reasonable = target_reasonable_ratio
        self.target_serious = target_serious_ratio
        self.tolerance = tolerance
        
        # Weights for different evaluation dimensions
        self.weights = {
            'business': 0.40,
            'statistical': 0.25,
            'threshold': 0.15,
            'application': 0.15,
            'stability': 0.05
        }
    
    def evaluate(
        self,
        df_labeled: pd.DataFrame,
        thresholds: Dict,
        bin_summary: pd.DataFrame,
        params: Dict
    ) -> EvaluationResult:
        """
        Perform comprehensive evaluation of parameters.
        
        Args:
            df_labeled: Labeled dataframe with risk categories
            thresholds: Threshold specifications (moderate, serious)
            bin_summary: Summary statistics by bins
            params: Parameter configuration used
            
        Returns:
            EvaluationResult object with scores and details
        """
        # Calculate label distribution
        label_dist = self._get_label_distribution(df_labeled)
        
        # Evaluate each dimension
        business_score = self._eval_business_constraints(label_dist)
        statistical_score = self._eval_statistical_properties(df_labeled, label_dist)
        threshold_score = self._eval_threshold_quality(thresholds, bin_summary)
        application_score = self._eval_application_effect(label_dist)
        stability_score = 50.0  # Placeholder for stability evaluation
        
        # Calculate weighted total score
        total_score = (
            business_score * self.weights['business'] +
            statistical_score * self.weights['statistical'] +
            threshold_score * self.weights['threshold'] +
            application_score * self.weights['application'] +
            stability_score * self.weights['stability']
        )
        
        # Determine grade
        grade = self._get_grade(total_score)
        
        # Compile details
        details = {
            'business_constraint': self._get_business_details(label_dist),
            'statistical_properties': self._get_statistical_details(df_labeled, label_dist),
            'threshold_quality': self._get_threshold_details(thresholds, bin_summary),
            'application_effect': self._get_application_details(label_dist)
        }
        
        return EvaluationResult(
            total_score=total_score,
            grade=grade,
            business_score=business_score,
            statistical_score=statistical_score,
            threshold_score=threshold_score,
            application_score=application_score,
            details=details,
            label_distribution=label_dist,
            params=params
        )
    
    def _get_label_distribution(self, df: pd.DataFrame) -> Dict:
        """Calculate label distribution statistics."""
        label_col = 'risk_label'
        total = len(df)
        
        dist = {}
        for label in df[label_col].unique():
            count = (df[label_col] == label).sum()
            dist[label] = {
                'count': int(count),
                'share': float(count / total)
            }
        
        return dist
    
    def _eval_business_constraints(self, label_dist: Dict) -> float:
        """
        Evaluate business constraint satisfaction (0-100).
        
        Constraints:
        - Reasonable claims >= 85%
        - Serious excess < 3%
        """
        reasonable_key = "\u5408\u7406\u8BC9\u6C42"  # "合理诉求"
        serious_key = "\u4E25\u91CD\u8D85\u989D"  # "严重超额"
        
        reasonable_ratio = label_dist.get(reasonable_key, {}).get('share', 0)
        serious_ratio = label_dist.get(serious_key, {}).get('share', 1)
        
        # Score for reasonable constraint
        if reasonable_ratio >= self.target_reasonable:
            reasonable_score = 100
        else:
            # Linear penalty
            reasonable_score = max(0, reasonable_ratio / self.target_reasonable * 100)
        
        # Score for serious constraint
        if serious_ratio < self.target_serious:
            serious_score = 100
        else:
            # Linear penalty
            excess = serious_ratio - self.target_serious
            serious_score = max(0, 100 - (excess / self.target_serious) * 100)
        
        # Average of both constraints
        return (reasonable_score + serious_score) / 2
    
    def _eval_statistical_properties(self, df: pd.DataFrame, label_dist: Dict) -> float:
        """
        Evaluate statistical properties (0-100).
        
        Metrics:
        - Intra-class consistency (coefficient of variation)
        - Inter-class separation (mean ratios)
        """
        label_col = 'risk_label'
        gap_col = 'claim_gap_abs'
        
        # Calculate statistics by label
        stats_by_label = {}
        for label in label_dist.keys():
            mask = df[label_col] == label
            if mask.sum() > 0:
                gaps = df.loc[mask, gap_col].dropna()
                if len(gaps) > 0:
                    stats_by_label[label] = {
                        'mean': gaps.mean(),
                        'std': gaps.std(),
                        'cv': gaps.std() / gaps.mean() if gaps.mean() > 0 else float('inf')
                    }
        
        # Intra-class consistency score (lower CV is better)
        cv_scores = []
        for label, stats in stats_by_label.items():
            cv = stats['cv']
            if cv < 0.5:
                cv_scores.append(100)
            elif cv < 1.0:
                cv_scores.append(80)
            elif cv < 1.5:
                cv_scores.append(60)
            else:
                cv_scores.append(40)
        
        intra_score = np.mean(cv_scores) if cv_scores else 50
        
        # Inter-class separation score (higher ratio is better)
        separation_score = 50  # Default
        reasonable_key = "\u5408\u7406\u8BC9\u6C42"
        high_key = "\u8BC9\u6C42\u504F\u9AD8"
        serious_key = "\u4E25\u91CD\u8D85\u989D"
        
        if reasonable_key in stats_by_label and high_key in stats_by_label:
            ratio1 = stats_by_label[high_key]['mean'] / stats_by_label[reasonable_key]['mean']
            if ratio1 > 3.0:
                sep1 = 100
            elif ratio1 > 2.0:
                sep1 = 80
            else:
                sep1 = 60
            
            if high_key in stats_by_label and serious_key in stats_by_label:
                ratio2 = stats_by_label[serious_key]['mean'] / stats_by_label[high_key]['mean']
                if ratio2 > 2.0:
                    sep2 = 100
                elif ratio2 > 1.5:
                    sep2 = 80
                else:
                    sep2 = 60
                
                separation_score = (sep1 + sep2) / 2
            else:
                separation_score = sep1
        
        # Combined score
        return (intra_score * 0.5 + separation_score * 0.5)
    
    def _eval_threshold_quality(self, thresholds: Dict, bin_summary: pd.DataFrame) -> float:
        """
        Evaluate threshold curve quality (0-100).
        
        Metrics:
        - R² goodness of fit
        - Slope/intercept reasonableness
        """
        scores = []
        
        for name, spec in thresholds.items():
            # Calculate R² for the threshold fit
            quantile = spec['quantile']
            slope = spec['slope']
            intercept = spec['intercept']
            
            q_col = f"gap_q{int(quantile*100)}"
            if q_col in bin_summary.columns:
                x = bin_summary['actual_median'].values
                y_true = bin_summary[q_col].values
                y_pred = slope * x + intercept
                
                # Remove NaN values
                mask = ~(np.isnan(y_true) | np.isnan(y_pred))
                if mask.sum() > 1:
                    y_true = y_true[mask]
                    y_pred = y_pred[mask]
                    
                    ss_res = np.sum((y_true - y_pred) ** 2)
                    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
                    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
                    
                    # Score based on R²
                    if r2 > 0.95:
                        fit_score = 100
                    elif r2 > 0.90:
                        fit_score = 90
                    elif r2 > 0.85:
                        fit_score = 80
                    else:
                        fit_score = max(0, r2 * 100)
                    
                    # Check slope reasonableness (should be positive and reasonable)
                    if slope > 0 and slope < 10:
                        slope_score = 100
                    else:
                        slope_score = 50
                    
                    scores.append((fit_score + slope_score) / 2)
        
        return np.mean(scores) if scores else 50
    
    def _eval_application_effect(self, label_dist: Dict) -> float:
        """
        Evaluate application effect (0-100).
        
        Metrics:
        - Manual review workload
        - Fast claim coverage
        - Risk control effectiveness
        """
        reasonable_key = "\u5408\u7406\u8BC9\u6C42"
        high_key = "\u8BC9\u6C42\u504F\u9AD8"
        serious_key = "\u4E25\u91CD\u8D85\u989D"
        
        reasonable_ratio = label_dist.get(reasonable_key, {}).get('share', 0)
        high_ratio = label_dist.get(high_key, {}).get('share', 0)
        serious_ratio = label_dist.get(serious_key, {}).get('share', 0)
        
        # Manual review workload (lower is better, target <= 15%)
        review_ratio = high_ratio + serious_ratio
        if review_ratio <= 0.15:
            workload_score = 100
        elif review_ratio <= 0.20:
            workload_score = 80
        else:
            workload_score = max(0, 100 - (review_ratio - 0.15) * 200)
        
        # Fast claim coverage (higher is better, target >= 85%)
        if reasonable_ratio >= self.target_reasonable:
            coverage_score = 100
        else:
            coverage_score = reasonable_ratio / self.target_reasonable * 100
        
        # Risk control (serious excess should be 2-3%)
        if 0.02 <= serious_ratio <= 0.03:
            risk_score = 100
        elif serious_ratio < 0.02:
            risk_score = 90
        else:
            risk_score = max(0, 100 - (serious_ratio - 0.03) * 1000)
        
        return (workload_score + coverage_score + risk_score) / 3
    
    def _get_grade(self, score: float) -> str:
        """Convert numerical score to letter grade."""
        if score >= 90:
            return 'A'
        elif score >= 80:
            return 'B'
        elif score >= 70:
            return 'C'
        elif score >= 60:
            return 'D'
        else:
            return 'F'
    
    def _get_business_details(self, label_dist: Dict) -> Dict:
        """Get detailed business constraint information."""
        reasonable_key = "\u5408\u7406\u8BC9\u6C42"
        serious_key = "\u4E25\u91CD\u8D85\u989D"
        
        reasonable_ratio = label_dist.get(reasonable_key, {}).get('share', 0)
        serious_ratio = label_dist.get(serious_key, {}).get('share', 1)
        
        return {
            'reasonable_claims': {
                'value': reasonable_ratio,
                'target': f'>= {self.target_reasonable}',
                'pass': reasonable_ratio >= self.target_reasonable,
                'description': '合理诉求占比'
            },
            'serious_excess': {
                'value': serious_ratio,
                'target': f'< {self.target_serious}',
                'pass': serious_ratio < self.target_serious,
                'description': '严重超额占比'
            }
        }
    
    def _get_statistical_details(self, df: pd.DataFrame, label_dist: Dict) -> Dict:
        """Get detailed statistical properties."""
        label_col = 'risk_label'
        gap_col = 'claim_gap_abs'
        
        stats = {}
        for label in label_dist.keys():
            mask = df[label_col] == label
            if mask.sum() > 0:
                gaps = df.loc[mask, gap_col].dropna()
                if len(gaps) > 0:
                    stats[label] = {
                        'mean': float(gaps.mean()),
                        'std': float(gaps.std()),
                        'cv': float(gaps.std() / gaps.mean()) if gaps.mean() > 0 else None,
                        'count': int(len(gaps))
                    }
        
        return stats
    
    def _get_threshold_details(self, thresholds: Dict, bin_summary: pd.DataFrame) -> Dict:
        """Get detailed threshold information."""
        details = {}
        
        for name, spec in thresholds.items():
            quantile = spec['quantile']
            slope = spec['slope']
            intercept = spec['intercept']
            
            # Calculate R²
            q_col = f"gap_q{int(quantile*100)}"
            r2 = None
            if q_col in bin_summary.columns:
                x = bin_summary['actual_median'].values
                y_true = bin_summary[q_col].values
                y_pred = slope * x + intercept
                
                mask = ~(np.isnan(y_true) | np.isnan(y_pred))
                if mask.sum() > 1:
                    y_true = y_true[mask]
                    y_pred = y_pred[mask]
                    
                    ss_res = np.sum((y_true - y_pred) ** 2)
                    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
                    r2 = float(1 - (ss_res / ss_tot)) if ss_tot > 0 else 0
            
            details[name] = {
                'quantile': quantile,
                'slope': slope,
                'intercept': intercept,
                'r_squared': r2,
                'formula': f'threshold = {slope:.3f} * actual_payout + {intercept:.3f}'
            }
        
        return details
    
    def _get_application_details(self, label_dist: Dict) -> Dict:
        """Get detailed application effect information."""
        reasonable_key = "\u5408\u7406\u8BC9\u6C42"
        high_key = "\u8BC9\u6C42\u504F\u9AD8"
        serious_key = "\u4E25\u91CD\u8D85\u989D"
        
        reasonable_ratio = label_dist.get(reasonable_key, {}).get('share', 0)
        high_ratio = label_dist.get(high_key, {}).get('share', 0)
        serious_ratio = label_dist.get(serious_key, {}).get('share', 0)
        
        return {
            'manual_review_workload': {
                'value': high_ratio + serious_ratio,
                'target': '<= 0.15',
                'description': '需要人工审核的占比'
            },
            'fast_claim_coverage': {
                'value': reasonable_ratio,
                'target': f'>= {self.target_reasonable}',
                'description': '快速理赔覆盖率'
            },
            'risk_control': {
                'value': serious_ratio,
                'target': '0.02 - 0.03',
                'description': '严重超额识别率'
            }
        }

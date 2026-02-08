"""
Statistical Process Control (SPC) Calculations Module
Includes control limits calculation, pattern detection, and root cause analysis
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class ControlLimits:
    """Data class to store control limit calculations"""
    center_line: float
    ucl: float
    lcl: float
    sigma: float
    mean: float


@dataclass
class PatternDetection:
    """Data class to store detected patterns"""
    out_of_control_points: List[int]
    runs: List[Dict]
    trends: List[Dict]
    cycles: List[Dict]
    shifts: List[Dict]
    patterns_summary: Dict


@dataclass
class RootCauseAnalysis:
    """Data class to store root cause suggestions"""
    primary_causes: List[str]
    secondary_causes: List[str]
    confidence_level: str
    recommendations: List[str]


class SPCCalculator:
    """Main SPC Calculator class with pattern detection and root cause analysis"""
    
    def __init__(self, data: np.ndarray, mean: Optional[float] = None, 
                 std_dev: Optional[float] = None):
        """
        Initialize SPC Calculator
        
        Args:
            data: Array of measurements
            mean: Process mean (if None, calculated from data)
            std_dev: Process standard deviation (if None, calculated from data)
        """
        self.data = np.array(data)
        self.n = len(data)
        self.mean = mean if mean is not None else np.mean(data)
        self.std_dev = std_dev if std_dev is not None else np.std(data, ddof=1)
        
    def calculate_control_limits(self, sigma_multiplier: float = 3.0) -> ControlLimits:
        """
        Calculate control limits using 3-sigma rule
        
        Args:
            sigma_multiplier: Multiplier for sigma (default 3.0 for 3-sigma)
            
        Returns:
            ControlLimits object
        """
        ucl = self.mean + (sigma_multiplier * self.std_dev)
        lcl = self.mean - (sigma_multiplier * self.std_dev)
        
        return ControlLimits(
            center_line=self.mean,
            ucl=ucl,
            lcl=lcl,
            sigma=self.std_dev,
            mean=self.mean
        )
    
    def detect_out_of_control_points(self, limits: ControlLimits) -> List[int]:
        """
        Identify points outside control limits
        
        Args:
            limits: ControlLimits object
            
        Returns:
            List of indices where points are out of control
        """
        out_of_control = []
        for i, value in enumerate(self.data):
            if value > limits.ucl or value < limits.lcl:
                out_of_control.append(i)
        return out_of_control
    
    def detect_runs(self, limits: ControlLimits, min_run_length: int = 7) -> List[Dict]:
        """
        Detect runs (consecutive points on same side of center line)
        
        Args:
            limits: ControlLimits object
            min_run_length: Minimum length to consider a run
            
        Returns:
            List of detected runs with details
        """
        runs = []
        current_run = []
        current_side = None
        
        for i, value in enumerate(self.data):
            side = 'above' if value > limits.center_line else 'below'
            
            if side == current_side:
                current_run.append(i)
            else:
                if len(current_run) >= min_run_length:
                    runs.append({
                        'type': 'run',
                        'side': current_side,
                        'length': len(current_run),
                        'indices': current_run.copy(),
                        'severity': 'high' if len(current_run) >= 9 else 'medium'
                    })
                current_run = [i]
                current_side = side
        
        # Check final run
        if len(current_run) >= min_run_length:
            runs.append({
                'type': 'run',
                'side': current_side,
                'length': len(current_run),
                'indices': current_run.copy(),
                'severity': 'high' if len(current_run) >= 9 else 'medium'
            })
        
        return runs
    
    def detect_trends(self, min_trend_length: int = 7) -> List[Dict]:
        """
        Detect trends (consecutive increasing or decreasing points)
        
        Args:
            min_trend_length: Minimum length to consider a trend
            
        Returns:
            List of detected trends with details
        """
        trends = []
        current_trend = []
        current_direction = None
        
        for i in range(1, self.n):
            diff = self.data[i] - self.data[i-1]
            direction = 'increasing' if diff > 0 else 'decreasing'
            
            if direction == current_direction:
                if len(current_trend) == 0:
                    current_trend = [i-1, i]
                else:
                    current_trend.append(i)
            else:
                if len(current_trend) >= min_trend_length:
                    trend_slope = (self.data[current_trend[-1]] - self.data[current_trend[0]]) / len(current_trend)
                    trends.append({
                        'type': 'trend',
                        'direction': current_direction,
                        'length': len(current_trend),
                        'indices': current_trend.copy(),
                        'slope': trend_slope,
                        'severity': 'high' if abs(trend_slope) > 2 * self.std_dev else 'medium'
                    })
                current_trend = [i-1, i]
                current_direction = direction
        
        # Check final trend
        if len(current_trend) >= min_trend_length:
            trend_slope = (self.data[current_trend[-1]] - self.data[current_trend[0]]) / len(current_trend)
            trends.append({
                'type': 'trend',
                'direction': current_direction,
                'length': len(current_trend),
                'indices': current_trend.copy(),
                'slope': trend_slope,
                'severity': 'high' if abs(trend_slope) > 2 * self.std_dev else 'medium'
            })
        
        return trends
    
    def detect_cycles(self, min_cycle_length: int = 8) -> List[Dict]:
        """
        Detect cyclic patterns using autocorrelation
        
        Args:
            min_cycle_length: Minimum cycle length to detect
            
        Returns:
            List of detected cycles with details
        """
        cycles = []
        
        # Normalize data
        normalized_data = (self.data - self.mean) / self.std_dev
        
        # Calculate autocorrelation for different lags
        max_lag = min(self.n // 2, 15)
        autocorrs = []
        
        for lag in range(1, max_lag + 1):
            if lag < len(normalized_data):
                corr = np.corrcoef(normalized_data[:-lag], normalized_data[lag:])[0, 1]
                autocorrs.append((lag, corr))
        
        # Find significant autocorrelations (potential cycles)
        threshold = 0.5
        for lag, corr in autocorrs:
            if abs(corr) > threshold and lag >= min_cycle_length:
                cycles.append({
                    'type': 'cycle',
                    'period': lag,
                    'correlation': corr,
                    'severity': 'high' if abs(corr) > 0.7 else 'medium'
                })
        
        return cycles
    
    def detect_shifts(self, limits: ControlLimits, min_shift_length: int = 8) -> List[Dict]:
        """
        Detect process shifts (points consistently shifted from center)
        
        Args:
            limits: ControlLimits object
            min_shift_length: Minimum length to consider a shift
            
        Returns:
            List of detected shifts with details
        """
        shifts = []
        
        # Use moving window to detect shifts
        window_size = min_shift_length
        for i in range(self.n - window_size + 1):
            window_data = self.data[i:i+window_size]
            window_mean = np.mean(window_data)
            
            # Check if window mean is significantly different from process mean
            z_score = abs(window_mean - limits.center_line) / self.std_dev
            
            if z_score > 2.0:  # Significant shift
                direction = 'upward' if window_mean > limits.center_line else 'downward'
                magnitude = abs(window_mean - limits.center_line)
                
                shifts.append({
                    'type': 'shift',
                    'direction': direction,
                    'magnitude': magnitude,
                    'z_score': z_score,
                    'indices': list(range(i, i+window_size)),
                    'severity': 'high' if z_score > 3.0 else 'medium'
                })
        
        # Merge overlapping shifts
        if shifts:
            merged_shifts = []
            current_shift = shifts[0]
            
            for shift in shifts[1:]:
                if set(current_shift['indices']).intersection(set(shift['indices'])):
                    # Merge shifts
                    current_shift['indices'] = sorted(list(set(current_shift['indices'] + shift['indices'])))
                    current_shift['magnitude'] = max(current_shift['magnitude'], shift['magnitude'])
                    current_shift['z_score'] = max(current_shift['z_score'], shift['z_score'])
                else:
                    merged_shifts.append(current_shift)
                    current_shift = shift
            
            merged_shifts.append(current_shift)
            shifts = merged_shifts
        
        return shifts
    
    def detect_all_patterns(self, limits: ControlLimits) -> PatternDetection:
        """
        Detect all patterns in the data
        
        Args:
            limits: ControlLimits object
            
        Returns:
            PatternDetection object with all detected patterns
        """
        out_of_control = self.detect_out_of_control_points(limits)
        runs = self.detect_runs(limits)
        trends = self.detect_trends()
        cycles = self.detect_cycles()
        shifts = self.detect_shifts(limits)
        
        # Create summary
        patterns_summary = {
            'out_of_control_count': len(out_of_control),
            'runs_count': len(runs),
            'trends_count': len(trends),
            'cycles_count': len(cycles),
            'shifts_count': len(shifts),
            'process_status': 'out_of_control' if out_of_control else 'in_control'
        }
        
        return PatternDetection(
            out_of_control_points=out_of_control,
            runs=runs,
            trends=trends,
            cycles=cycles,
            shifts=shifts,
            patterns_summary=patterns_summary
        )
    
    def analyze_root_causes(self, limits: ControlLimits, 
                           patterns: PatternDetection) -> RootCauseAnalysis:
        """
        Sophisticated root cause analysis based on detected patterns
        
        Args:
            limits: ControlLimits object
            patterns: PatternDetection object
            
        Returns:
            RootCauseAnalysis object with suggestions
        """
        primary_causes = []
        secondary_causes = []
        recommendations = []
        confidence_factors = []
        
        # Analyze out-of-control points
        if patterns.out_of_control_points:
            ooc_count = len(patterns.out_of_control_points)
            ooc_percentage = (ooc_count / self.n) * 100
            
            if ooc_percentage > 10:
                primary_causes.append("Systematic process failure or equipment malfunction")
                confidence_factors.append(0.9)
            elif ooc_percentage > 5:
                primary_causes.append("Intermittent equipment issues or material inconsistencies")
                confidence_factors.append(0.7)
            else:
                secondary_causes.append("Random variation or isolated incidents")
                confidence_factors.append(0.5)
            
            # Check if points are clustered
            if len(patterns.out_of_control_points) > 1:
                ooc_indices = np.array(patterns.out_of_control_points)
                if np.std(np.diff(ooc_indices)) < 2:
                    primary_causes.append("Machine calibration drift or tool wear")
                    recommendations.append("Schedule immediate equipment calibration check")
        
        # Analyze runs
        if patterns.runs:
            for run in patterns.runs:
                if run['side'] == 'above':
                    primary_causes.append("Process shift upward - possible causes: tool wear, temperature increase, or material property change")
                    recommendations.append("Check tool condition and environmental controls")
                else:
                    primary_causes.append("Process shift downward - possible causes: material degradation, equipment malfunction, or operator error")
                    recommendations.append("Inspect raw materials and verify equipment settings")
                
                if run['severity'] == 'high':
                    confidence_factors.append(0.85)
                else:
                    confidence_factors.append(0.65)
        
        # Analyze trends
        if patterns.trends:
            for trend in patterns.trends:
                if trend['direction'] == 'increasing':
                    if trend['severity'] == 'high':
                        primary_causes.append("Progressive tool wear or gradual temperature increase")
                        recommendations.append("Implement preventive maintenance schedule")
                    else:
                        secondary_causes.append("Gradual process drift - monitor closely")
                else:
                    if trend['severity'] == 'high':
                        primary_causes.append("Material degradation or equipment performance decline")
                        recommendations.append("Review material specifications and equipment maintenance records")
                    else:
                        secondary_causes.append("Gradual process decline - investigate root cause")
        
        # Analyze cycles
        if patterns.cycles:
            for cycle in patterns.cycles:
                primary_causes.append(f"Cyclic pattern detected (period: {cycle['period']} measurements) - likely environmental fluctuations or shift-related variations")
                recommendations.append("Investigate environmental factors (temperature, humidity) and shift change procedures")
                confidence_factors.append(0.75)
        
        # Analyze shifts
        if patterns.shifts:
            for shift in patterns.shifts:
                if shift['direction'] == 'upward':
                    primary_causes.append("Sudden process shift upward - possible causes: equipment adjustment, material change, or operator intervention")
                else:
                    primary_causes.append("Sudden process shift downward - possible causes: equipment malfunction, material defect, or calibration error")
                
                recommendations.append("Review process logs around shift occurrence for changes")
                
                if shift['severity'] == 'high':
                    confidence_factors.append(0.9)
                else:
                    confidence_factors.append(0.7)
        
        # Default causes if no specific patterns detected but process is out of control
        if not primary_causes and patterns.out_of_control_points:
            secondary_causes.append("Random variation or measurement error")
            secondary_causes.append("Operator error or inconsistent measurement technique")
            recommendations.append("Review measurement procedures and operator training")
        
        # Determine confidence level
        if confidence_factors:
            avg_confidence = np.mean(confidence_factors)
            if avg_confidence >= 0.8:
                confidence_level = "High"
            elif avg_confidence >= 0.6:
                confidence_level = "Medium"
            else:
                confidence_level = "Low"
        else:
            confidence_level = "Low"
        
        # Remove duplicates
        primary_causes = list(dict.fromkeys(primary_causes))
        secondary_causes = list(dict.fromkeys(secondary_causes))
        recommendations = list(dict.fromkeys(recommendations))
        
        # If no causes identified, suggest general causes
        if not primary_causes and not secondary_causes:
            secondary_causes = [
                "Process appears stable - continue monitoring",
                "Normal process variation within acceptable limits"
            ]
        
        return RootCauseAnalysis(
            primary_causes=primary_causes,
            secondary_causes=secondary_causes,
            confidence_level=confidence_level,
            recommendations=recommendations
        )


def generate_synthetic_data(n: int = 25, mean: float = 50.0, 
                          std_dev: float = 1.5, 
                          add_outliers: bool = False,
                          add_trend: bool = False,
                          add_cycle: bool = False,
                          outlier_probability: float = 0.1) -> np.ndarray:
    """
    Generate synthetic process data with optional patterns
    
    Args:
        n: Number of measurements
        mean: Process mean
        std_dev: Process standard deviation
        add_outliers: Whether to add out-of-control points
        add_trend: Whether to add a trend
        add_cycle: Whether to add cyclic pattern
        outlier_probability: Probability of outlier occurrence
        
    Returns:
        Array of synthetic measurements
    """
    # Base data with normal distribution
    data = np.random.normal(mean, std_dev, n)
    
    # Add trend if requested
    if add_trend:
        trend = np.linspace(0, 2 * std_dev, n)
        data += trend
    
    # Add cycle if requested
    if add_cycle:
        cycle_period = n // 3
        cycle = 0.5 * std_dev * np.sin(2 * np.pi * np.arange(n) / cycle_period)
        data += cycle
    
    # Add outliers if requested
    if add_outliers:
        outlier_indices = np.random.choice(n, size=int(n * outlier_probability), replace=False)
        for idx in outlier_indices:
            # Randomly choose above or below
            direction = np.random.choice([-1, 1])
            data[idx] = mean + direction * np.random.uniform(3.5, 5.0) * std_dev
    
    return data


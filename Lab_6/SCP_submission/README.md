# Statistical Process Control (SPC) Charting Dashboard

A comprehensive, interactive web application for Statistical Process Control analysis built with Streamlit. This application provides advanced pattern detection, root cause analysis, and what-if scenario modeling for manufacturing and process monitoring.

## Features

### 📊 Core Functionality
- **Interactive Control Charts**: Real-time visualization with Plotly
- **Control Limits Calculation**: Automatic UCL/LCL calculation using 3-sigma (configurable)
- **Out-of-Control Detection**: Automatic flagging of points outside control limits
- **Data Distribution Analysis**: Histogram with normal distribution overlay

### 🔍 Advanced Pattern Detection
- **Runs Detection**: Identifies consecutive points on the same side of center line (default: 7+ points)
- **Trend Detection**: Detects increasing or decreasing trends (default: 7+ points)
- **Cycle Detection**: Identifies cyclic patterns using autocorrelation analysis
- **Shift Detection**: Detects sudden process shifts using moving window analysis

### 🧠 Sophisticated Root Cause Analysis
- **Primary Causes**: High-confidence root cause suggestions based on detected patterns
- **Secondary Causes**: Additional potential causes for consideration
- **Confidence Levels**: Analysis confidence scoring (High/Medium/Low)
- **Actionable Recommendations**: Specific steps to address identified issues

### 🔬 What-If Analysis
- **Custom Process Parameters**: Adjust mean and standard deviation to simulate different scenarios
- **Configurable Sigma Multiplier**: Test different control limit sensitivities (2σ to 4σ)
- **Real-time Updates**: Instant recalculation and visualization

### 📥 Data Input Options
1. **Synthetic Data Generation**: 
   - Configurable sample size (10-100 measurements)
   - Adjustable mean and standard deviation
   - Optional pattern injection (outliers, trends, cycles)
   
2. **CSV File Upload**: 
   - Upload your own process data
   - Column selection interface
   - Automatic data validation

3. **Manual Entry**: 
   - Direct text input
   - Comma or newline separated values
   - Quick testing and validation

### 💾 Export Capabilities
- Download data as CSV
- Export charts and analysis results

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup Steps

1. **Clone the repository**:
```bash
git clone <your-repo-url>
cd SCP
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Run the application**:
```bash
streamlit run app.py
```

The application will automatically open in your default web browser at `http://localhost:8501`

## Usage Guide

### Getting Started

1. **Select Data Source** (Sidebar):
   - Choose between Synthetic Data, CSV Upload, or Manual Entry
   - Configure parameters based on your selection

2. **Generate/Load Data**:
   - Click the appropriate button to load your data
   - Data will appear in the main dashboard

3. **Configure Analysis** (Optional):
   - Use "What-If Analysis" section to adjust parameters
   - Modify sigma multiplier for different control limit sensitivities

4. **Review Results**:
   - **Control Chart**: Visual representation with control limits
   - **Pattern Summary**: Count of detected patterns
   - **Root Cause Analysis**: Intelligent suggestions for process issues
   - **Data Table**: Detailed measurement-by-measurement breakdown

### Understanding Control Limits

- **UCL (Upper Control Limit)**: Mean + (σ × multiplier)
- **LCL (Lower Control Limit)**: Mean - (σ × multiplier)
- **Center Line**: Process mean
- **Default**: 3-sigma limits (99.73% of data expected within limits)

### Pattern Interpretation

#### Out-of-Control Points
- Points beyond UCL or LCL
- Indicates immediate process issues
- Possible causes: Equipment malfunction, material defects, operator errors

#### Runs
- 7+ consecutive points on same side of center line
- Indicates process shift
- Possible causes: Tool wear, environmental changes, material property shifts

#### Trends
- 7+ consecutive points increasing or decreasing
- Indicates gradual process change
- Possible causes: Progressive tool wear, temperature drift, material degradation

#### Cycles
- Repeating patterns detected via autocorrelation
- Indicates periodic influences
- Possible causes: Environmental fluctuations, shift changes, maintenance cycles

#### Shifts
- Sudden change in process mean
- Indicates abrupt process modification
- Possible causes: Equipment adjustment, material change, calibration error

## Project Structure

```
SCP/
├── app.py                 # Main Streamlit application
├── spc_calculations.py    # SPC calculation engine and pattern detection
├── requirements.txt       # Python dependencies
├── README.md             # This file
└── .gitignore           # Git ignore rules
```

## Technical Details

### Dependencies
- **streamlit**: Web application framework
- **plotly**: Interactive visualization
- **pandas**: Data manipulation
- **numpy**: Numerical computations
- **scipy**: Statistical functions

### Key Algorithms

1. **Control Limits**: Standard 3-sigma calculation
2. **Pattern Detection**:
   - Runs: Sequential side detection
   - Trends: Slope analysis
   - Cycles: Autocorrelation analysis
   - Shifts: Moving window z-score analysis
3. **Root Cause Analysis**: Rule-based expert system with pattern matching

## Example Use Cases

### Manufacturing Quality Control
- Monitor part dimensions (diameter, length, thickness)
- Detect tool wear before defects occur
- Identify material inconsistencies

### Process Monitoring
- Temperature control systems
- Pressure monitoring
- Chemical concentration tracking

### Service Operations
- Call center wait times
- Service delivery times
- Customer satisfaction metrics

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## License

This project is open source and available for educational and commercial use.

## Support

For questions or issues, please open an issue in the GitHub repository.

## Future Enhancements

Potential future features:
- X-bar and R charts for subgroup data
- CUSUM charts for small shifts
- EWMA charts for autocorrelated data
- Machine learning-based anomaly detection
- Multi-variable process monitoring
- Real-time data streaming integration


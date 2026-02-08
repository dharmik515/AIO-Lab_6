"""
Statistical Process Control (SPC) Charting Application
Interactive Streamlit app for process monitoring and analysis
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from scipy import stats
from spc_calculations import (
    SPCCalculator, 
    ControlLimits, 
    PatternDetection,
    RootCauseAnalysis,
    generate_synthetic_data
)

# Page configuration
st.set_page_config(
    page_title="SPC Charting Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .alert-box {
        background-color: #fff3cd;
        border-left: 4px solid #ffc107;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0.25rem;
    }
    .success-box {
        background-color: #d4edda;
        border-left: 4px solid #28a745;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0.25rem;
    }
    .error-box {
        background-color: #f8d7da;
        border-left: 4px solid #dc3545;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0.25rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'calculator' not in st.session_state:
    st.session_state.calculator = None
if 'limits' not in st.session_state:
    st.session_state.limits = None
if 'patterns' not in st.session_state:
    st.session_state.patterns = None
if 'root_causes' not in st.session_state:
    st.session_state.root_causes = None


def create_control_chart(data: np.ndarray, limits: ControlLimits, 
                        patterns: PatternDetection) -> go.Figure:
    """Create interactive Plotly control chart"""
    
    n = len(data)
    x_axis = list(range(1, n + 1))
    
    # Create figure
    fig = go.Figure()
    
    # Add center line
    fig.add_trace(go.Scatter(
        x=x_axis,
        y=[limits.center_line] * n,
        mode='lines',
        name='Center Line (Mean)',
        line=dict(color='blue', width=2, dash='solid'),
        hovertemplate='Center Line: %{y:.3f}<extra></extra>'
    ))
    
    # Add UCL
    fig.add_trace(go.Scatter(
        x=x_axis,
        y=[limits.ucl] * n,
        mode='lines',
        name=f'UCL ({limits.ucl:.3f})',
        line=dict(color='red', width=2, dash='dash'),
        hovertemplate='UCL: %{y:.3f}<extra></extra>'
    ))
    
    # Add LCL
    fig.add_trace(go.Scatter(
        x=x_axis,
        y=[limits.lcl] * n,
        mode='lines',
        name=f'LCL ({limits.lcl:.3f})',
        line=dict(color='red', width=2, dash='dash'),
        hovertemplate='LCL: %{y:.3f}<extra></extra>'
    ))
    
    # Add in-control points
    in_control_indices = [i for i in range(n) if i not in patterns.out_of_control_points]
    if in_control_indices:
        fig.add_trace(go.Scatter(
            x=[x_axis[i] for i in in_control_indices],
            y=[data[i] for i in in_control_indices],
            mode='markers+lines',
            name='In Control',
            marker=dict(color='green', size=8, symbol='circle'),
            line=dict(color='green', width=1),
            hovertemplate='Point %{x}: %{y:.3f}<extra></extra>'
        ))
    
    # Add out-of-control points
    if patterns.out_of_control_points:
        fig.add_trace(go.Scatter(
            x=[x_axis[i] for i in patterns.out_of_control_points],
            y=[data[i] for i in patterns.out_of_control_points],
            mode='markers',
            name='Out of Control',
            marker=dict(color='red', size=12, symbol='x'),
            hovertemplate='Point %{x}: %{y:.3f} (OUT OF CONTROL)<extra></extra>'
        ))
    
    # Highlight runs
    for run in patterns.runs:
        if run['side'] == 'above':
            color = 'orange'
        else:
            color = 'purple'
        fig.add_trace(go.Scatter(
            x=[x_axis[i] for i in run['indices']],
            y=[data[i] for i in run['indices']],
            mode='lines',
            name=f"Run ({run['side']}, length={run['length']})",
            line=dict(color=color, width=3),
            opacity=0.3,
            showlegend=True,
            hoverinfo='skip'
        ))
    
    # Highlight trends
    for trend in patterns.trends:
        fig.add_trace(go.Scatter(
            x=[x_axis[i] for i in trend['indices']],
            y=[data[i] for i in trend['indices']],
            mode='lines',
            name=f"Trend ({trend['direction']}, length={trend['length']})",
            line=dict(color='cyan', width=3),
            opacity=0.4,
            showlegend=True,
            hoverinfo='skip'
        ))
    
    # Update layout
    fig.update_layout(
        title={
            'text': 'Statistical Process Control (SPC) Chart',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 20}
        },
        xaxis_title='Measurement Number',
        yaxis_title='Process Variable Value',
        hovermode='closest',
        height=600,
        template='plotly_white',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    return fig


def create_distribution_chart(data: np.ndarray, limits: ControlLimits) -> go.Figure:
    """Create histogram with normal distribution overlay"""
    
    fig = go.Figure()
    
    # Histogram
    fig.add_trace(go.Histogram(
        x=data,
        nbinsx=15,
        name='Data Distribution',
        marker_color='lightblue',
        opacity=0.7
    ))
    
    # Normal distribution overlay
    x_norm = np.linspace(data.min() - 3*limits.sigma, data.max() + 3*limits.sigma, 100)
    y_norm = stats.norm.pdf(x_norm, limits.mean, limits.sigma) * len(data) * (x_norm[1] - x_norm[0])
    
    fig.add_trace(go.Scatter(
        x=x_norm,
        y=y_norm,
        mode='lines',
        name='Expected Normal Distribution',
        line=dict(color='red', width=2, dash='dash')
    ))
    
    # Add control limits as vertical lines
    fig.add_vline(x=limits.ucl, line_dash="dash", line_color="red", 
                  annotation_text="UCL", annotation_position="top")
    fig.add_vline(x=limits.lcl, line_dash="dash", line_color="red",
                  annotation_text="LCL", annotation_position="top")
    fig.add_vline(x=limits.center_line, line_dash="solid", line_color="blue",
                  annotation_text="Mean", annotation_position="top")
    
    fig.update_layout(
        title='Data Distribution vs Expected Normal Distribution',
        xaxis_title='Process Variable Value',
        yaxis_title='Frequency',
        height=400,
        template='plotly_white'
    )
    
    return fig


def main():
    """Main application function"""
    
    # Header
    st.markdown('<div class="main-header">📊 Statistical Process Control (SPC) Charting Dashboard</div>', 
                unsafe_allow_html=True)
    
    # Sidebar for data input and controls
    with st.sidebar:
        st.header("📥 Data Input")
        
        input_method = st.radio(
            "Select Data Source:",
            ["Synthetic Data", "Upload CSV File", "Manual Entry"],
            key="input_method"
        )
        
        if input_method == "Synthetic Data":
            st.subheader("Synthetic Data Generation")
            
            n_samples = st.slider("Number of Measurements", 10, 100, 25, key="n_samples")
            mean = st.number_input("Process Mean", value=50.0, step=0.1, key="mean")
            std_dev = st.number_input("Standard Deviation", value=1.5, min_value=0.1, step=0.1, key="std_dev")
            
            st.subheader("Pattern Options")
            add_outliers = st.checkbox("Add Outliers", value=False, key="add_outliers")
            add_trend = st.checkbox("Add Trend", value=False, key="add_trend")
            add_cycle = st.checkbox("Add Cycle", value=False, key="add_cycle")
            
            if add_outliers:
                outlier_prob = st.slider("Outlier Probability", 0.0, 0.3, 0.1, step=0.05, key="outlier_prob")
            else:
                outlier_prob = 0.0
            
            if st.button("Generate Synthetic Data", type="primary"):
                with st.spinner("Generating data..."):
                    data = generate_synthetic_data(
                        n=n_samples,
                        mean=mean,
                        std_dev=std_dev,
                        add_outliers=add_outliers,
                        add_trend=add_trend,
                        add_cycle=add_cycle,
                        outlier_probability=outlier_prob
                    )
                    st.session_state.data = data
                    st.success(f"Generated {n_samples} measurements")
        
        elif input_method == "Upload CSV File":
            st.subheader("Upload Data")
            uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'], key="csv_upload")
            
            if uploaded_file is not None:
                try:
                    df = pd.read_csv(uploaded_file)
                    st.write("Preview:", df.head())
                    
                    column = st.selectbox("Select column with measurements", df.columns, key="column_select")
                    
                    if st.button("Load Data", type="primary"):
                        data = df[column].values
                        data = data[~np.isnan(data)]  # Remove NaN values
                        if len(data) > 0:
                            st.session_state.data = data
                            st.success(f"Loaded {len(data)} measurements")
                        else:
                            st.error("No valid data found in selected column")
                except Exception as e:
                    st.error(f"Error reading file: {str(e)}")
        
        else:  # Manual Entry
            st.subheader("Manual Data Entry")
            manual_data = st.text_area(
                "Enter measurements (comma or newline separated)",
                value="50.2, 49.8, 50.1, 50.3, 49.9, 50.0, 50.2, 49.7, 50.4, 50.1",
                key="manual_data"
            )
            
            if st.button("Load Manual Data", type="primary"):
                try:
                    # Parse input
                    values = manual_data.replace('\n', ',').split(',')
                    data = np.array([float(v.strip()) for v in values if v.strip()])
                    if len(data) > 0:
                        st.session_state.data = data
                        st.success(f"Loaded {len(data)} measurements")
                    else:
                        st.error("No valid data entered")
                except Exception as e:
                    st.error(f"Error parsing data: {str(e)}")
        
        st.divider()
        
        # What-if Analysis Controls
        st.header("🔬 What-If Analysis")
        
        use_custom_params = st.checkbox("Use Custom Process Parameters", value=False, key="custom_params")
        
        if use_custom_params:
            custom_mean = st.number_input("Custom Mean", value=50.0, step=0.1, key="custom_mean")
            custom_std = st.number_input("Custom Std Dev", value=1.5, min_value=0.1, step=0.1, key="custom_std")
        else:
            custom_mean = None
            custom_std = None
        
        sigma_multiplier = st.slider("Sigma Multiplier", 2.0, 4.0, 3.0, step=0.1, key="sigma_mult")
        
        st.divider()
        
        # Export options
        st.header("💾 Export")
        if st.session_state.data is not None:
            if st.button("Download Data as CSV"):
                df_export = pd.DataFrame({
                    'Measurement_Number': range(1, len(st.session_state.data) + 1),
                    'Value': st.session_state.data
                })
                csv = df_export.to_csv(index=False)
                st.download_button(
                    label="Download CSV",
                    data=csv,
                    file_name="spc_data.csv",
                    mime="text/csv"
                )
    
    # Main content area
    if st.session_state.data is not None:
        data = st.session_state.data
        
        # Calculate SPC metrics
        calculator = SPCCalculator(data, mean=custom_mean, std_dev=custom_std)
        limits = calculator.calculate_control_limits(sigma_multiplier=sigma_multiplier)
        patterns = calculator.detect_all_patterns(limits)
        root_causes = calculator.analyze_root_causes(limits, patterns)
        
        # Store in session state
        st.session_state.calculator = calculator
        st.session_state.limits = limits
        st.session_state.patterns = patterns
        st.session_state.root_causes = root_causes
        
        # Key Metrics Row
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric("Mean", f"{limits.mean:.3f}")
        with col2:
            st.metric("Std Dev", f"{limits.sigma:.3f}")
        with col3:
            st.metric("UCL", f"{limits.ucl:.3f}")
        with col4:
            st.metric("LCL", f"{limits.lcl:.3f}")
        with col5:
            status_color = "🔴" if patterns.out_of_control_points else "🟢"
            status_text = "Out of Control" if patterns.out_of_control_points else "In Control"
            st.metric("Status", f"{status_color} {status_text}")
        
        # Alert for out-of-control points
        if patterns.out_of_control_points:
            st.markdown(f"""
            <div class="alert-box">
                <strong>⚠️ Alert:</strong> {len(patterns.out_of_control_points)} point(s) outside control limits detected!
                <br>Out-of-control points: {[i+1 for i in patterns.out_of_control_points]}
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="success-box">
                <strong>✅ Process Status:</strong> All points within control limits. Process appears stable.
            </div>
            """, unsafe_allow_html=True)
        
        # Control Chart
        st.subheader("Control Chart")
        fig_chart = create_control_chart(data, limits, patterns)
        st.plotly_chart(fig_chart, use_container_width=True)
        
        # Two columns for additional charts and analysis
        col_left, col_right = st.columns(2)
        
        with col_left:
            st.subheader("Data Distribution")
            fig_dist = create_distribution_chart(data, limits)
            st.plotly_chart(fig_dist, use_container_width=True)
        
        with col_right:
            st.subheader("Pattern Summary")
            
            summary_data = {
                'Pattern Type': ['Out of Control', 'Runs', 'Trends', 'Cycles', 'Shifts'],
                'Count': [
                    len(patterns.out_of_control_points),
                    len(patterns.runs),
                    len(patterns.trends),
                    len(patterns.cycles),
                    len(patterns.shifts)
                ]
            }
            df_summary = pd.DataFrame(summary_data)
            st.dataframe(df_summary, use_container_width=True, hide_index=True)
            
            # Detailed pattern information
            if patterns.runs:
                st.write("**Detected Runs:**")
                for run in patterns.runs:
                    st.write(f"- {run['side'].capitalize()} side run of length {run['length']} (points {[i+1 for i in run['indices']]})")
            
            if patterns.trends:
                st.write("**Detected Trends:**")
                for trend in patterns.trends:
                    st.write(f"- {trend['direction'].capitalize()} trend of length {trend['length']} (slope: {trend['slope']:.3f})")
            
            if patterns.cycles:
                st.write("**Detected Cycles:**")
                for cycle in patterns.cycles:
                    st.write(f"- Cycle period: {cycle['period']} measurements (correlation: {cycle['correlation']:.3f})")
            
            if patterns.shifts:
                st.write("**Detected Shifts:**")
                for shift in patterns.shifts:
                    st.write(f"- {shift['direction'].capitalize()} shift (magnitude: {shift['magnitude']:.3f}, z-score: {shift['z_score']:.2f})")
        
        # Root Cause Analysis Section
        st.divider()
        st.header("🔍 Root Cause Analysis")
        
        col_cause1, col_cause2 = st.columns(2)
        
        with col_cause1:
            st.subheader("Primary Causes")
            if root_causes.primary_causes:
                for cause in root_causes.primary_causes:
                    st.markdown(f"• **{cause}**")
            else:
                st.info("No primary causes identified")
        
        with col_cause2:
            st.subheader("Secondary Causes")
            if root_causes.secondary_causes:
                for cause in root_causes.secondary_causes:
                    st.markdown(f"• {cause}")
            else:
                st.info("No secondary causes identified")
        
        st.subheader("Recommendations")
        if root_causes.recommendations:
            for rec in root_causes.recommendations:
                st.markdown(f"📋 {rec}")
        else:
            st.info("Continue monitoring process")
        
        st.metric("Analysis Confidence", root_causes.confidence_level)
        
        # Data Table
        st.divider()
        st.subheader("Detailed Data Table")
        
        df_detailed = pd.DataFrame({
            'Measurement #': range(1, len(data) + 1),
            'Value': data,
            'Status': ['Out of Control' if i in patterns.out_of_control_points else 'In Control' 
                      for i in range(len(data))],
            'Deviation from Mean': data - limits.mean,
            'Z-Score': (data - limits.mean) / limits.sigma
        })
        
        st.dataframe(df_detailed, use_container_width=True, hide_index=True)
        
    else:
        # Welcome screen
        st.info("👈 Please select a data source from the sidebar to begin analysis")
        
        st.markdown("""
        ### Welcome to the SPC Charting Dashboard!
        
        This application provides comprehensive Statistical Process Control analysis with:
        
        - **Interactive Control Charts**: Visualize your process data with control limits
        - **Pattern Detection**: Automatically detect runs, trends, cycles, and shifts
        - **Root Cause Analysis**: Get intelligent suggestions for process issues
        - **What-If Analysis**: Explore different scenarios by adjusting parameters
        - **Data Export**: Download your analysis results
        
        #### Getting Started:
        1. Choose a data source (Synthetic, CSV Upload, or Manual Entry)
        2. Configure your process parameters
        3. Explore the interactive charts and analysis
        4. Use What-If Analysis to test different scenarios
        """)


if __name__ == "__main__":
    main()


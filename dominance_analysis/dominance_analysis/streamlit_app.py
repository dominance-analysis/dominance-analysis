"""
Dominance Analysis Interactive Dashboard
=========================================

A web-based interactive dashboard for dominance analysis built with Streamlit.

Features:
  . CSV file upload with preview
  . Configuration sidebar for analysis parameters
  . Interactive visualizations with Plotly
  . Results table with sorting and filtering
  . Download results as CSV
  . Multi-tab interface

Installation:
    pip install streamlit plotly pandas numpy scikit-learn

Usage:
    streamlit run streamlit_app.py

Then open http://localhost:8501 in your browser.
"""

import os
import warnings
from io import BytesIO, StringIO

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings('ignore')

try:
    from dominance_analysis import Dominance, TaskType
except ImportError:
    try:
        from dominance_analysis.dominance_v2 import Dominance, TaskType
    except ImportError:
        st.error("dominance_analysis package or dominance_v2 not found. Install with: pip install dominance-analysis>=2.0.0")


def _stretch_kwargs() -> dict:
    """Return full-width kwargs compatible with both old and new Streamlit."""
    parts = st.__version__.split(".")[:2]
    try:
        major, minor = int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return {"use_container_width": True}
    return {"width": "stretch"} if (major, minor) >= (1, 50) else {"use_container_width": True}


_STRETCH = _stretch_kwargs()


# Page configuration
st.set_page_config(
    page_title="Dominance Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main { padding: 1rem; }
    .metric-container { display: flex; gap: 1rem; margin: 1rem 0; }
    h2 { margin-top: 2rem; color: #1f77b4; }
</style>
""", unsafe_allow_html=True)


def load_data(uploaded_file):
    """Load CSV file and return DataFrame."""
    try:
        df = pd.read_csv(uploaded_file)
        return df
    except Exception as e:
        st.error(f"Error loading file: {e}")
        return None


def validate_data(df, target):
    """Validate data before analysis."""
    if df is None:
        st.error("No data loaded")
        return False

    if target not in df.columns:
        st.error(f"Target '{target}' not found in columns")
        return False

    # Check for missing values
    if df.isnull().any().any():
        st.warning("Data contains missing values. They will be dropped.")
        df = df.dropna()

    # Check for non-numeric data
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) < 2:
        st.error("Data must contain at least 2 numeric columns")
        return False

    return True


def run_dominance_analysis(df, target, task_type, top_k, n_jobs, verbose):
    """Run dominance analysis and return results."""
    try:
        with st.spinner("Running dominance analysis..."):
            # Prepare data (ensure missing values are dropped before fitting)
            data = df.dropna().copy()

            # Map task type
            objective_map = {
                'Regression': TaskType.REGRESSION,
                'Classification': TaskType.CLASSIFICATION,
            }
            task = objective_map[task_type]

            # Run analysis
            dom = Dominance(
                data=data,
                target=target,
                objective=task,
                top_k=top_k,
                n_jobs=n_jobs,
                verbose=verbose
            )

            # Get results (v2 puts feature names in stats.index and full-model score on dom.complete_r_squared)
            raw_stats = dom.dominance_stats()
            stats = raw_stats.reset_index(names='Feature') if 'Feature' not in raw_stats.columns else raw_stats.copy()
            model_stats = {
                'Complete Model R²': float(dom.complete_r_squared),
                'Task': task.name,
                'Top K': len(stats),
            }

            return {
                'stats': stats,
                'model_stats': model_stats,
                'success': True
            }

    except Exception as e:
        st.error(f"Analysis failed: {e}")
        return {'success': False, 'error': str(e)}


def create_bar_chart(stats, top_k):
    """Create interactive bar chart of top features."""
    df_plot = stats.reset_index(names='Feature') if 'Feature' not in stats.columns else stats.copy()
    score_col = 'Total Dominance' if 'Total Dominance' in df_plot.columns else df_plot.columns[1]
    top_features = df_plot.head(top_k).sort_values(score_col, ascending=True)
    values = top_features[score_col].astype(float)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=top_features['Feature'],
        x=values,
        orientation='h',
        marker={
            'color': values,
            'colorscale': 'Viridis',
            'showscale': True,
            'colorbar': {'title': "Importance"}
        },
        text=values.round(4),
        textposition='outside',
        hovertemplate='<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>'
    ))

    fig.update_layout(
        title=f"Top {top_k} Features by Dominance",
        xaxis_title="Dominance Importance",
        yaxis_title="Feature",
        height=500,
        hovermode='y unified',
        plot_bgcolor='rgba(240,240,240,0.5)',
    )

    return fig


def create_correlation_heatmap(df):
    """Create correlation heatmap."""
    numeric_df = df.select_dtypes(include=[np.number])

    corr_matrix = numeric_df.corr()

    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.columns,
        colorscale='RdBu',
        zmid=0,
        text=np.round(corr_matrix.values, 2),
        texttemplate='%{text}',
        textfont={"size": 8},
        hovertemplate='%{x} - %{y}: %{z:.3f}<extra></extra>'
    ))

    fig.update_layout(
        title="Feature Correlation Matrix",
        height=600,
        width=700,
    )

    return fig


def main():
    """Main Streamlit app."""

    # Header
    st.title("📊 Dominance Analysis Dashboard")
    st.markdown("**Interactive tool for feature importance analysis using dominance analysis**")

    # Sidebar configuration
    st.sidebar.header("Configuration")

    # File upload
    uploaded_file = st.sidebar.file_uploader(
        "Upload CSV File",
        type=['csv'],
        help="Upload your data as a CSV file"
    )

    if uploaded_file is None:
        st.info("Please upload a CSV file to get started")
        st.markdown("""
### About Dominance Analysis

**Dominance analysis** determines the relative importance of predictors in regression and classification models.

**Key Features:**
- Compute relative importance of features
- Support for regression and classification
- 5-8x faster with parallel processing
- Automatic caching for repeated analyses
- Type-safe with full documentation

**Quick Start:**
1. Upload a CSV file
2. Select target variable
3. Choose analysis type (Regression/Classification)
4. Click "Run Analysis"
5. View results and download

**Requirements:**
- Numeric features
- One target variable
- No missing values (automatically handled)
        """)
        return

    # Load data
    df = load_data(uploaded_file)

    if df is None:
        return

    # Data preview
    with st.expander("Data Preview", expanded=False):
        st.write(f"**Shape:** {df.shape[0]} rows × {df.shape[1]} columns")
        st.dataframe(df.head(10), **_STRETCH)
        st.write(f"**Data Types:**\n{df.dtypes.to_string()}")

    # Configuration options
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if not numeric_cols:
        st.error("No numeric columns found in data")
        return

    target = st.sidebar.selectbox(
        "Select Target Variable",
        numeric_cols,
        help="The variable to analyze"
    )

    task_type = st.sidebar.radio(
        "Analysis Type",
        ["Regression", "Classification"],
        help="Type of problem"
    )

    top_k = st.sidebar.slider(
        "Top K Features",
        min_value=1,
        max_value=len(numeric_cols) - 1,
        value=min(10, len(numeric_cols) - 1),
        help="Number of features to display"
    )

    use_all_cores = st.sidebar.checkbox(
        "Use All CPU Cores",
        value=True,
        help="Automatically allocate safe worker count across available cores"
    )
    if use_all_cores:
        n_jobs = -1
    else:
        n_jobs = st.sidebar.slider(
            "Parallel Jobs",
            min_value=1,
            max_value=max(1, os.cpu_count() or 4),
            value=1,
            step=1,
            help="Number of parallel worker processes"
        )

    verbose = st.sidebar.checkbox(
        "Verbose Output",
        value=False,
        help="Show detailed progress"
    )

    # Run button
    if st.sidebar.button("Run Analysis", type="primary", **_STRETCH):
        # Validate data
        if not validate_data(df, target):
            return

        # Run analysis
        results = run_dominance_analysis(
            df, target, task_type, top_k, n_jobs, verbose
        )

        if results['success']:
            st.session_state.analysis_results = results
            st.success("Analysis complete!")
        else:
            st.error(f"Analysis failed: {results.get('error', 'Unknown error')}")

    # Display results if available
    if 'analysis_results' in st.session_state:
        results = st.session_state.analysis_results
        stats = results['stats']
        model_stats = results['model_stats']

        # Metrics row
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Features Analyzed",
                len(stats),
                help="Total number of features"
            )

        with col2:
            complete_r2 = model_stats.get('Complete Model R²', 0.0)
            st.metric(
                "Complete R²",
                f"{complete_r2:.4f}",
                help="Model R² value"
            )

        with col3:
            if len(stats) > 0:
                top_feature = stats.iloc[0]['Feature']
                st.metric(
                    "Top Feature",
                    top_feature,
                    help="Most important feature"
                )

        with col4:
            if len(stats) > 0:
                score_col = 'Total Dominance' if 'Total Dominance' in stats.columns else stats.columns[1]
                top_importance = float(stats.iloc[0][score_col])
                st.metric(
                    "Top Importance",
                    f"{top_importance:.4f}",
                    help="Importance score of top feature"
                )

        # Tabs for different views
        tab1, tab2, tab3, tab4 = st.tabs([
            "Visualizations",
            "Results Table",
            "Feature Relations",
            "Download"
        ])

        with tab1:
            st.subheader("Feature Importance Visualization")
            col1, col2 = st.columns([2, 1])

            with col1:
                fig_bar = create_bar_chart(stats, top_k)
                st.plotly_chart(fig_bar, **_STRETCH)

            with col2:
                st.write("### Legend")
                st.write("""
                - **Y-axis**: Feature names
                - **X-axis**: Importance score (0-1)
                - **Color**: Intensity of importance
                - **Hover**: See exact values
                """)

        with tab2:
            st.subheader("Detailed Results")

            # Search/filter
            search_term = st.text_input(
                "Search Features",
                help="Filter results by feature name"
            )

            # Sort options
            sort_col = st.selectbox(
                "Sort by",
                stats.columns.tolist(),
                index=0
            )

            filtered_stats = stats.copy()
            if search_term:
                filtered_stats = filtered_stats[
                    filtered_stats['Feature'].str.contains(search_term, case=False, na=False)
                ]

            filtered_stats = filtered_stats.sort_values(sort_col, ascending=False)

            st.dataframe(
                filtered_stats,
                **_STRETCH,
                height=400
            )

        with tab3:
            st.subheader("Feature Correlations")
            st.write("Correlation matrix of all numeric features")

            fig_heatmap = create_correlation_heatmap(df)
            st.plotly_chart(fig_heatmap, **_STRETCH)

        with tab4:
            st.subheader("Download Results")

            # CSV download
            csv_buffer = StringIO()
            stats.to_csv(csv_buffer, index=False)
            csv_data = csv_buffer.getvalue()

            st.download_button(
                label="Download Results (CSV)",
                data=csv_data,
                file_name="dominance_analysis_results.csv",
                mime="text/csv",
                **_STRETCH
            )

            # Excel download (if openpyxl available)
            try:
                excel_buffer = BytesIO()
                with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
                    stats.to_excel(writer, sheet_name='Results', index=False)
                    df.head(100).to_excel(writer, sheet_name='Data Sample', index=False)

                excel_buffer.seek(0)

                st.download_button(
                    label="Download Results (Excel)",
                    data=excel_buffer,
                    file_name="dominance_analysis_results.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    **_STRETCH
                )
            except ImportError:
                st.info("Install openpyxl for Excel export: pip install openpyxl")

            # Summary statistics
            st.write("### Summary Statistics")
            col1, col2 = st.columns(2)

            with col1:
                st.write("**Top 5 Features:**")
                score_col = 'Total Dominance' if 'Total Dominance' in stats.columns else stats.columns[1]
                top_5 = stats.head(5)[['Feature', score_col]]
                st.table(top_5)

            with col2:
                st.write("**Analysis Parameters:**")
                params = {
                    'Target Variable': target,
                    'Analysis Type': task_type,
                    'Total Features': len(numeric_cols),
                    'Top K Displayed': top_k,
                    'Parallel Jobs': n_jobs if n_jobs != -1 else 'All cores'
                }
                for k, v in params.items():
                    st.write(f"- {k}: {v}")


if __name__ == "__main__":
    main()

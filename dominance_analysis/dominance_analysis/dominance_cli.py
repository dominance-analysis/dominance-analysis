"""
Command-Line Interface for Dominance Analysis
==============================================

CLI tool for running dominance analysis from the command line.

Installation:
    pip install click pandas numpy scikit-learn

Usage Examples:
    # Basic analysis
    dominance analyze --data data.csv --target target_col

    # With options
    dominance analyze --data data.csv --target target_col --type regression --top-k 10

    # Monitor mode
    dominance monitor --baseline baseline.csv --current current.csv --threshold 0.1

    # Export to HTML
    dominance analyze --data data.csv --target target_col --format html --output results.html

    # Verbose output
    dominance analyze --data data.csv --target target_col --verbose
"""

import json
import warnings
from pathlib import Path

import click
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

try:
    from dominance_analysis import Dominance, TaskType
except ImportError:
    try:
        from .dominance_v2 import Dominance, TaskType
    except ImportError:
        click.echo(
            click.style(
                "Error: dominance_analysis package or dominance_v2 not found. Install with: pip install dominance-analysis>=2.0.0",
                fg='red'
            ),
            err=True
        )


# Color theme
class Colors:
    """ANSI color codes."""
    GREEN = '\033[92m'
    BLUE = '\033[94m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    RESET = '\033[0m'
    BOLD = '\033[1m'


def print_header(text: str):
    """Print colored header."""
    click.echo(f"\n{Colors.BOLD}{Colors.BLUE}{'=' * 60}{Colors.RESET}")
    click.echo(f"{Colors.BOLD}{Colors.BLUE}{text:^60}{Colors.RESET}")
    click.echo(f"{Colors.BOLD}{Colors.BLUE}{'=' * 60}{Colors.RESET}\n")


def print_success(text: str):
    """Print success message."""
    click.echo(f"{Colors.GREEN}✓ {text}{Colors.RESET}")


def print_error(text: str):
    """Print error message."""
    click.echo(f"{Colors.RED}✗ {text}{Colors.RESET}", err=True)


def print_info(text: str):
    """Print info message."""
    click.echo(f"{Colors.BLUE}ℹ {text}{Colors.RESET}")


def print_warning(text: str):
    """Print warning message."""
    click.echo(f"{Colors.YELLOW}⚠ {text}{Colors.RESET}")


def validate_csv_file(path: str) -> pd.DataFrame:
    """Validate and load CSV file."""
    try:
        df = pd.read_csv(path)
        if df.empty:
            raise ValueError("CSV file is empty")
        return df
    except FileNotFoundError:
        print_error(f"File not found: {path}")
        raise click.Abort()
    except Exception as e:
        print_error(f"Failed to load CSV: {e}")
        raise click.Abort()


def validate_target_column(df: pd.DataFrame, target: str):
    """Validate target column exists."""
    if target not in df.columns:
        print_error(f"Target column '{target}' not found in data")
        print_info(f"Available columns: {', '.join(df.columns.tolist())}")
        raise click.Abort()


@click.group()
@click.version_option(version='2.0.0', prog_name='dominance')
def cli():
    """Dominance Analysis CLI Tool

    Run feature importance analysis using dominance analysis.
    """


@cli.command()
@click.option(
    '--data', '-d',
    required=True,
    type=click.Path(exists=True),
    help='Path to CSV data file'
)
@click.option(
    '--target', '-t',
    required=True,
    help='Target variable column name'
)
@click.option(
    '--type', '-ty',
    type=click.Choice(['regression', 'classification'], case_sensitive=False),
    default='regression',
    help='Analysis type'
)
@click.option(
    '--top-k', '-k',
    type=int,
    default=10,
    help='Number of top features to display'
)
@click.option(
    '--jobs', '-j',
    type=int,
    default=-1,
    help='Number of parallel jobs (-1 for all cores)'
)
@click.option(
    '--format', '-f',
    type=click.Choice(['csv', 'json', 'html', 'txt'], case_sensitive=False),
    default='txt',
    help='Output format'
)
@click.option(
    '--output', '-o',
    type=click.Path(),
    help='Output file path'
)
@click.option(
    '--verbose', '-v',
    is_flag=True,
    help='Verbose output'
)
def analyze(data, target, type, top_k, jobs, format, output, verbose):
    """Analyze feature importance using dominance analysis.

    Example:
        dominance analyze --data data.csv --target target_col --type regression --top-k 10
    """
    print_header("Dominance Analysis")

    # Load and validate data
    print_info("Loading data...")
    df = validate_csv_file(data)
    print_success(f"Data loaded: {df.shape[0]} rows × {df.shape[1]} columns")

    print_info(f"Validating target column: {target}")
    validate_target_column(df, target)
    print_success("Target column valid")

    # Check for numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) < 2:
        print_error("Data must contain at least 2 numeric columns")
        raise click.Abort()

    # Handle missing values
    if df.isnull().any().any():
        print_warning("Data contains missing values")
        initial_rows = len(df)
        df = df.dropna()
        print_info(f"Removed {initial_rows - len(df)} rows with missing values")

    # Prepare analysis
    print_info(f"Running {type} analysis...")
    print_info(f"Selecting top {top_k} features")

    try:
        # Map task type
        objective_map = {
            'regression': TaskType.REGRESSION,
            'classification': TaskType.CLASSIFICATION,
        }
        task = objective_map[type.lower()]

        # Run analysis
        dom = Dominance(
            data=df,
            target=target,
            objective=task,
            top_k=top_k,
            n_jobs=jobs,
            verbose=verbose
        )

        # Get results (v2 puts feature names in stats.index and full-model score on dom.complete_r_squared)
        raw_stats = dom.dominance_stats()
        stats = raw_stats.reset_index(names='Feature') if 'Feature' not in raw_stats.columns else raw_stats.copy()
        complete_r2 = float(dom.complete_r_squared)
        model_stats = {
            'Complete Model R²': complete_r2,
            'Task': task.name,
            'Top K': len(stats),
        }

        print_success("Analysis complete!")

        # Display summary
        click.echo("\n" + "=" * 60)
        click.echo(f"{Colors.BOLD}RESULTS SUMMARY{Colors.RESET}")
        click.echo("=" * 60)

        click.echo(f"Model R²: {complete_r2:.6f}")
        click.echo(f"Total Features: {len(stats)}")
        click.echo("\nTop 5 Features:")

        score_col = 'Total Dominance' if 'Total Dominance' in stats.columns else stats.columns[1]
        for rank, (_, row) in enumerate(stats.head(5).iterrows(), start=1):
            feature = str(row['Feature'])
            importance = float(row[score_col])
            click.echo(f"  {rank}. {feature:<30} {importance:.6f}")

        # Format output
        output_data = _format_results(stats, model_stats, format)

        # Save or display
        if output:
            _save_results(output_data, output, format, stats, model_stats)
            print_success(f"Results saved to: {output}")
        else:
            click.echo("\n" + output_data)

    except Exception as e:
        print_error(f"Analysis failed: {e}")
        if verbose:
            import traceback
            traceback.print_exc()
        raise click.Abort()


@cli.command()
@click.option(
    '--baseline', '-b',
    required=True,
    type=click.Path(exists=True),
    help='Path to baseline results CSV'
)
@click.option(
    '--current', '-c',
    required=True,
    type=click.Path(exists=True),
    help='Path to current results CSV'
)
@click.option(
    '--threshold', '-th',
    type=float,
    default=0.1,
    help='Threshold for significant change detection'
)
@click.option(
    '--output', '-o',
    type=click.Path(),
    help='Output report path'
)
def monitor(baseline, current, threshold, output):
    """Monitor changes in feature importance between two analyses.

    Detects significant changes in feature rankings and importance scores.

    Example:
        dominance monitor --baseline old_results.csv --current new_results.csv --threshold 0.1
    """
    print_header("Feature Importance Monitor")

    # Load results
    print_info("Loading baseline results...")
    baseline_df = validate_csv_file(baseline)
    print_success("Baseline loaded")

    print_info("Loading current results...")
    current_df = validate_csv_file(current)
    print_success("Current results loaded")

    # Compare results
    print_info("Analyzing changes...")

    # Merge on feature name
    comparison = baseline_df.merge(
        current_df,
        on='Feature',
        how='outer',
        suffixes=('_baseline', '_current')
    )

    # Pick Total Dominance when available, otherwise first importance column
    def _pick_imp_col(cols):
        if 'Total Dominance' in cols:
            return 'Total Dominance'
        matches = [c for c in cols if 'Dominance' in c or 'Importance' in c]
        return matches[0] if matches else None

    base_name = _pick_imp_col(baseline_df.columns)
    curr_name = _pick_imp_col(current_df.columns)

    if base_name and curr_name:
        baseline_col = f"{base_name}_baseline" if f"{base_name}_baseline" in comparison.columns else base_name
        current_col = f"{curr_name}_current" if f"{curr_name}_current" in comparison.columns else curr_name

        # Calculate percentage change safely (avoid division by zero)
        denom = comparison[baseline_col].replace(0, np.nan)
        comparison['pct_change'] = (
            (comparison[current_col] - comparison[baseline_col]) / denom
        ).abs() * 100

        # Filter significant changes
        significant_changes = comparison[comparison['pct_change'] > threshold].sort_values(
            'pct_change',
            ascending=False
        )

        if len(significant_changes) > 0:
            print_warning(f"Found {len(significant_changes)} significant changes (threshold: {threshold}%)")

            click.echo("\n" + "-" * 60)
            click.echo(f"{'Feature':<25} {'Baseline':<15} {'Current':<15} {'% Change':<10}")
            click.echo("-" * 60)

            for _, row in significant_changes.iterrows():
                feature = str(row['Feature'])[:25]
                baseline_val = float(row[baseline_col])
                current_val = float(row[current_col])
                pct_change = float(row['pct_change'])

                click.echo(
                    f"{feature:<25} {baseline_val:<15.6f} {current_val:<15.6f} {pct_change:>8.2f}%"
                )
        else:
            print_success(f"No significant changes detected (threshold: {threshold}%)")

    # Save report
    if output:
        report = _generate_monitor_report(comparison, threshold)
        with open(output, 'w') as f:
            f.write(report)
        print_success(f"Report saved to: {output}")


def _format_results(stats: pd.DataFrame, model_stats: dict, format: str) -> str:
    """Format results based on output format."""
    if format.lower() == 'json':
        data = {
            'model': model_stats,
            'features': stats.to_dict(orient='records')
        }
        return json.dumps(data, indent=2)

    elif format.lower() == 'csv':
        return stats.to_csv(index=False)

    elif format.lower() == 'html':
        html = f"""
        <html>
        <head>
            <title>Dominance Analysis Results</title>
            <style>
                body {{ font-family: Arial; margin: 20px; }}
                h1 {{ color: #333; }}
                table {{ border-collapse: collapse; width: 100%; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #4CAF50; color: white; }}
                tr:nth-child(even) {{ background-color: #f9f9f9; }}
            </style>
        </head>
        <body>
            <h1>Dominance Analysis Results</h1>
            <h2>Model Statistics</h2>
            <p>Complete Model R²: {model_stats.get('Complete Model R²', 0.0):.6f}</p>
            <h2>Feature Importance</h2>
            {stats.to_html(index=False)}
        </body>
        </html>
        """
        return html

    else:  # txt
        output = f"""
DOMINANCE ANALYSIS RESULTS
{'=' * 50}

Model Statistics:
  Complete R²: {model_stats.get('Complete Model R²', 0.0):.6f}

Feature Importance (Top Features):
{'-' * 50}
        """
        score_col = 'Total Dominance' if 'Total Dominance' in stats.columns else stats.columns[1]
        for rank, (_, row) in enumerate(stats.iterrows(), start=1):
            feature = str(row['Feature'])
            importance = float(row[score_col])
            output += f"\n{rank:2d}. {feature:<30} {importance:.6f}"

        return output


def _save_results(output_data: str, path: str, format: str, stats: pd.DataFrame, model_stats: dict):
    """Save results to file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    if format.lower() == 'csv':
        stats.to_csv(path, index=False)
    elif format.lower() == 'html':
        with open(path, 'w') as f:
            f.write(output_data)
    else:
        with open(path, 'w') as f:
            f.write(output_data)


def _generate_monitor_report(comparison: pd.DataFrame, threshold: float) -> str:
    """Generate monitoring report."""
    report = f"""
FEATURE IMPORTANCE MONITORING REPORT
{'=' * 60}

Threshold: {threshold}%
Date: {pd.Timestamp.now()}

Comparison Summary:
{'-' * 60}
{comparison.to_string()}

Generated by Dominance Analysis CLI
"""
    return report


if __name__ == '__main__':
    cli()

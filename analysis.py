#!/usr/bin/env python3

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from pathlib import Path

plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12

class CSVAnalyzer:
    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.df = None
        self.insights = []
        
    def load_data(self):
        try:
            self.df = pd.read_csv(self.csv_path)
            print(f"✅ Successfully loaded data from {self.csv_path}")
            print(f"📊 Dataset shape: {self.df.shape}")
            return True
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return False
    
    def explore_data(self):
        if self.df is None:
            print("❌ No data loaded. Call load_data() first.")
            return
        
        print("\n" + "="*50)
        print("🔍 DATA EXPLORATION")
        print("="*50)
        
        print("\n📋 Dataset Info:")
        print(f"Rows: {len(self.df)}")
        print(f"Columns: {len(self.df.columns)}")
        print(f"Memory usage: {self.df.memory_usage().sum() / 1024**2:.2f} MB")
        
        print(f"\n📝 Columns: {list(self.df.columns)}")
        print(f"\n🔢 Data Types:")
        print(self.df.dtypes)
        
        missing = self.df.isnull().sum()
        if missing.any():
            print(f"\n⚠️  Missing Values:")
            print(missing[missing > 0])
        else:
            print(f"\n✅ No missing values found")
        
        print(f"\n👀 First 5 rows:")
        print(self.df.head())
        
        return self.df.describe()
    
    def calculate_statistics(self):
        if self.df is None:
            return None
        
        print("\n" + "="*50)
        print("📊 STATISTICAL ANALYSIS")
        print("="*50)
        
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) == 0:
            print("❌ No numeric columns found for analysis")
            return None
        
        stats_summary = {}
        
        for col in numeric_cols:
            col_data = self.df[col].dropna()
            
            stats = {
                'mean': col_data.mean(),
                'median': col_data.median(),
                'mode': col_data.mode().iloc[0] if not col_data.mode().empty else 'N/A',
                'std': col_data.std(),
                'min': col_data.min(),
                'max': col_data.max(),
                'range': col_data.max() - col_data.min(),
                'q1': col_data.quantile(0.25),
                'q3': col_data.quantile(0.75),
                'iqr': col_data.quantile(0.75) - col_data.quantile(0.25),
                'skewness': col_data.skew(),
                'kurtosis': col_data.kurtosis()
            }
            
            stats_summary[col] = stats
            
            print(f"\n📈 Statistics for '{col}':")
            print(f"  Mean: {stats['mean']:.2f}")
            print(f"  Median: {stats['median']:.2f}")
            print(f"  Mode: {stats['mode']}")
            print(f"  Std Dev: {stats['std']:.2f}")
            print(f"  Range: {stats['range']:.2f} (Min: {stats['min']:.2f}, Max: {stats['max']:.2f})")
            print(f"  IQR: {stats['iqr']:.2f} (Q1: {stats['q1']:.2f}, Q3: {stats['q3']:.2f})")
            print(f"  Skewness: {stats['skewness']:.2f}")
            print(f"  Kurtosis: {stats['kurtosis']:.2f}")
            
            # Add insights
            if abs(stats['skewness']) > 1:
                skew_type = "right" if stats['skewness'] > 0 else "left"
                self.insights.append(f"'{col}' is highly {skew_type}-skewed (skewness: {stats['skewness']:.2f})")
            
            if stats['kurtosis'] > 3:
                self.insights.append(f"'{col}' has heavy tails (kurtosis: {stats['kurtosis']:.2f})")
        
        return stats_summary
    
    def create_visualizations(self):
        if self.df is None:
            return
        
        print("\n" + "="*50)
        print("🎨 CREATING VISUALIZATIONS")
        print("="*50)
        
        visuals_dir = Path("visuals")
        visuals_dir.mkdir(exist_ok=True)
        
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        
        if len(numeric_cols) > 0:
            self._create_distribution_plots(numeric_cols)
        
        if len(categorical_cols) > 0:
            self._create_bar_charts(categorical_cols)
        
        if len(numeric_cols) >= 2:
            self._create_scatter_plots(numeric_cols)
        
        if len(numeric_cols) >= 2:
            self._create_correlation_heatmap(numeric_cols)
        
        if len(numeric_cols) > 0:
            self._create_box_plots(numeric_cols)
        
        print("✅ All visualizations saved to 'visuals/' folder")
    
    def _create_distribution_plots(self, numeric_cols):
        n_cols = min(3, len(numeric_cols))
        n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
        if n_rows == 1 and n_cols == 1:
            axes = [axes]
        elif n_rows == 1 or n_cols == 1:
            axes = axes.flatten()
        else:
            axes = axes.flatten()
        
        for i, col in enumerate(numeric_cols):
            if i < len(axes):
                sns.histplot(self.df[col].dropna(), kde=True, ax=axes[i])
                axes[i].set_title(f'Distribution of {col}')
                axes[i].set_xlabel(col)
                axes[i].set_ylabel('Frequency')
        
        for i in range(len(numeric_cols), len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        plt.savefig('visuals/distribution_plots.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("📊 Distribution plots saved")
    
    def _create_bar_charts(self, categorical_cols):
        n_cols = min(2, len(categorical_cols))
        n_rows = (len(categorical_cols) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 6*n_rows))
        if n_rows == 1 and n_cols == 1:
            axes = [axes]
        elif n_rows == 1 or n_cols == 1:
            axes = axes.flatten()
        else:
            axes = axes.flatten()
        
        for i, col in enumerate(categorical_cols):
            if i < len(axes):
                value_counts = self.df[col].value_counts().head(10)
                sns.barplot(x=value_counts.values, y=value_counts.index, ax=axes[i])
                axes[i].set_title(f'Top Categories in {col}')
                axes[i].set_xlabel('Count')
        
        for i in range(len(categorical_cols), len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        plt.savefig('visuals/bar_charts.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("📊 Bar charts saved")
    
    def _create_scatter_plots(self, numeric_cols):
        col1, col2 = numeric_cols[0], numeric_cols[1]
        
        plt.figure(figsize=(10, 8))
        sns.scatterplot(data=self.df, x=col1, y=col2, alpha=0.6)
        plt.title(f'Scatter Plot: {col1} vs {col2}')
        plt.xlabel(col1)
        plt.ylabel(col2)
        
        corr = self.df[col1].corr(self.df[col2])
        plt.text(0.05, 0.95, f'Correlation: {corr:.3f}', 
                transform=plt.gca().transAxes, 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        plt.savefig('visuals/scatter_plot.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("📊 Scatter plot saved")
        
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0 and len(numeric_cols) >= 2:
            cat_col = categorical_cols[0]
            unique_cats = self.df[cat_col].nunique()
            
            if unique_cats <= 10:
                plt.figure(figsize=(12, 8))
                sns.scatterplot(data=self.df, x=col1, y=col2, hue=cat_col, alpha=0.7)
                plt.title(f'Scatter Plot: {col1} vs {col2} (colored by {cat_col})')
                plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
                plt.tight_layout()
                plt.savefig('visuals/scatter_plot_colored.png', dpi=300, bbox_inches='tight')
                plt.close()
                print("📊 Colored scatter plot saved")
    
    def _create_correlation_heatmap(self, numeric_cols):
        corr_matrix = self.df[numeric_cols].corr()
        
        plt.figure(figsize=(10, 8))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=0.5, cbar_kws={"shrink": 0.5})
        plt.title('Correlation Heatmap')
        plt.tight_layout()
        plt.savefig('visuals/correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("📊 Correlation heatmap saved")
        
        strong_corr = []
        for i, col1 in enumerate(numeric_cols):
            for j, col2 in enumerate(numeric_cols):
                if i < j:
                    corr_val = corr_matrix.loc[col1, col2]
                    if abs(corr_val) > 0.7:
                        strong_corr.append(f"Strong correlation between '{col1}' and '{col2}': {corr_val:.3f}")
        
        self.insights.extend(strong_corr)
    
    def _create_box_plots(self, numeric_cols):
        """Create box plots for numeric columns."""
        n_cols = min(3, len(numeric_cols))
        n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
        if n_rows == 1 and n_cols == 1:
            axes = [axes]
        elif n_rows == 1 or n_cols == 1:
            axes = axes.flatten()
        else:
            axes = axes.flatten()
        
        for i, col in enumerate(numeric_cols):
            if i < len(axes):
                sns.boxplot(y=self.df[col].dropna(), ax=axes[i])
                axes[i].set_title(f'Box Plot of {col}')
                axes[i].set_ylabel(col)
        
        # Hide empty subplots
        for i in range(len(numeric_cols), len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        plt.savefig('visuals/box_plots.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("📊 Box plots saved")
    
    def generate_insights(self):
        """Generate and display insights from the analysis."""
        print("\n" + "="*50)
        print("💡 INSIGHTS AND OBSERVATIONS")
        print("="*50)
        
        if not self.insights:
            print("📝 Generating insights...")
            
            # Dataset overview insights
            self.insights.append(f"Dataset contains {len(self.df)} rows and {len(self.df.columns)} columns")
            
            numeric_cols = self.df.select_dtypes(include=[np.number]).columns
            categorical_cols = self.df.select_dtypes(include=['object']).columns
            
            self.insights.append(f"Found {len(numeric_cols)} numeric columns and {len(categorical_cols)} categorical columns")
            
            # Missing data insights
            missing_pct = (self.df.isnull().sum() / len(self.df) * 100).round(2)
            missing_cols = missing_pct[missing_pct > 0]
            if len(missing_cols) > 0:
                for col, pct in missing_cols.items():
                    self.insights.append(f"Column '{col}' has {pct}% missing values")
            
            # Outlier detection using IQR method
            for col in numeric_cols:
                q1 = self.df[col].quantile(0.25)
                q3 = self.df[col].quantile(0.75)
                iqr = q3 - q1
                outlier_count = len(self.df[(self.df[col] < q1 - 1.5*iqr) | (self.df[col] > q3 + 1.5*iqr)])
                outlier_pct = (outlier_count / len(self.df)) * 100
                if outlier_pct > 5:  # More than 5% outliers
                    self.insights.append(f"Column '{col}' has {outlier_pct:.1f}% potential outliers")
        
        # Display all insights
        for i, insight in enumerate(self.insights, 1):
            print(f"{i}. {insight}")
        
        return self.insights
    
    def run_complete_analysis(self):
        """Run the complete analysis pipeline."""
        print("🚀 Starting CSV Data Analysis...")
        
        # Load and explore data
        if not self.load_data():
            return False
        
        self.explore_data()
        
        # Perform statistical analysis
        self.calculate_statistics()
        
        # Create visualizations
        self.create_visualizations()
        
        # Generate insights
        self.generate_insights()
        
        print("\n" + "="*50)
        print("✅ ANALYSIS COMPLETE!")
        print("="*50)
        print("📁 Check the 'visuals/' folder for all generated charts and plots.")
        print("📊 Review the statistical summaries and insights above.")
        
        return True


def main():
    """Main function to run the analysis."""
    # Look for CSV files in the data directory
    data_dir = Path("data")
    csv_files = list(data_dir.glob("*.csv"))
    
    if not csv_files:
        print("❌ No CSV files found in the 'data/' directory.")
        print("📝 Please place your CSV file in the 'data/' folder and run again.")
        
        # Create a sample dataset for demonstration
        print("\n🔧 Creating a sample dataset for demonstration...")
        create_sample_dataset()
        csv_files = list(data_dir.glob("*.csv"))
    
    # Use the first CSV file found
    csv_path = csv_files[0]
    print(f"📂 Using dataset: {csv_path}")
    
    # Run analysis
    analyzer = CSVAnalyzer(csv_path)
    analyzer.run_complete_analysis()


def create_sample_dataset():
    """Create a sample dataset for demonstration purposes."""
    np.random.seed(42)  # For reproducible results
    
    n_samples = 1000
    
    # Generate sample data
    data = {
        'age': np.random.normal(35, 12, n_samples).astype(int),
        'income': np.random.lognormal(10.5, 0.5, n_samples).astype(int),
        'education_years': np.random.normal(14, 3, n_samples).round().astype(int),
        'experience_years': np.random.normal(10, 6, n_samples).round().astype(int),
        'satisfaction_score': np.random.normal(7, 1.5, n_samples).round(1),
        'department': np.random.choice(['Engineering', 'Marketing', 'Sales', 'HR', 'Finance'], n_samples),
        'city': np.random.choice(['New York', 'San Francisco', 'Chicago', 'Boston', 'Seattle'], n_samples),
        'performance_rating': np.random.choice(['Excellent', 'Good', 'Average', 'Below Average'], n_samples, p=[0.2, 0.4, 0.3, 0.1])
    }
    
    # Ensure realistic constraints
    data['age'] = np.clip(data['age'], 22, 65)
    data['education_years'] = np.clip(data['education_years'], 12, 20)
    data['experience_years'] = np.clip(data['experience_years'], 0, data['age'] - 22)
    data['satisfaction_score'] = np.clip(data['satisfaction_score'], 1, 10)
    
    # Create DataFrame and save
    df = pd.DataFrame(data)
    df.to_csv('data/sample_employee_data.csv', index=False)
    print("✅ Sample dataset created: data/sample_employee_data.csv")


if __name__ == "__main__":
    main()

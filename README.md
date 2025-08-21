# 📊 CSV Data Analysis Project

A comprehensive data analysis tool that loads CSV files and performs statistical analysis with beautiful visualizations using Pandas, Matplotlib, and Seaborn.

## 🚀 Features

- **Data Loading & Exploration**: Automatic CSV loading with dataset overview
- **Statistical Analysis**: Comprehensive statistics including mean, median, mode, standard deviation, skewness, kurtosis, and outlier detection
- **Multiple Visualizations**:
  - Distribution plots with KDE curves
  - Bar charts for categorical data
  - Scatter plots with correlation coefficients
  - Correlation heatmaps
  - Box plots for outlier visualization
- **Automated Insights**: AI-generated observations about data patterns
- **Sample Data**: Automatic generation of sample dataset for testing

## 📁 Project Structure

```
CSV_Data_Analysis_Project/
├── data/                    # Place your CSV files here
│   └── sample_employee_data.csv  # Auto-generated sample data
├── visuals/                 # Generated visualizations
│   ├── distribution_plots.png
│   ├── bar_charts.png
│   ├── scatter_plot.png
│   ├── scatter_plot_colored.png
│   ├── correlation_heatmap.png
│   └── box_plots.png
├── analysis.py             # Main analysis script
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## 🛠️ Installation & Setup

1. **Clone or download** this project
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 📈 Usage

### Option 1: Use with your own CSV data
1. Place your CSV file in the `data/` folder
2. Run the analysis:
   ```bash
   python analysis.py
   ```

### Option 2: Use sample data (automatic)
1. Simply run the script - it will automatically create sample data if none exists:
   ```bash
   python analysis.py
   ```

## 📊 What the Analysis Provides

### Statistical Measures
- **Central Tendency**: Mean, Median, Mode
- **Variability**: Standard Deviation, Range, IQR
- **Distribution Shape**: Skewness, Kurtosis
- **Outlier Detection**: IQR-based outlier identification

### Visualizations Generated
1. **Distribution Plots**: Histograms with KDE for numeric columns
2. **Bar Charts**: Category frequency for categorical columns
3. **Scatter Plots**: Relationship between numeric variables
4. **Correlation Heatmap**: Correlation matrix visualization
5. **Box Plots**: Quartile distribution and outlier visualization

### Automated Insights
- Data quality assessment
- Missing value analysis
- Outlier detection results
- Distribution characteristics
- Strong correlation identification

## 📋 Sample Dataset

If no CSV file is found in the `data/` folder, the script automatically generates a sample employee dataset with:
- **Numeric columns**: age, income, education_years, experience_years, satisfaction_score
- **Categorical columns**: department, city, performance_rating
- **1000 rows** of realistic synthetic data

## 🔧 Requirements

- Python 3.7+
- pandas >= 1.5.0
- matplotlib >= 3.6.0
- seaborn >= 0.12.0
- numpy >= 1.24.0

## 💡 Example Output

The script provides:
- Detailed console output with statistics and insights
- High-quality PNG visualizations saved in `visuals/` folder
- Comprehensive analysis suitable for data exploration and reporting

## 🎯 Use Cases

- **Data Exploration**: Quick overview of any CSV dataset
- **Quality Assessment**: Identify missing values and outliers
- **Relationship Analysis**: Discover correlations between variables
- **Reporting**: Generate publication-ready visualizations
- **Educational**: Learn data analysis techniques

## 📞 Support

For issues or questions about this analysis tool, check the console output for detailed error messages and ensure your CSV file is properly formatted.

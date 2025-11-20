# Bitcoin Market Sentiment & Trader Performance Analysis

Analysis of the relationship between Fear/Greed market sentiment and trading outcomes on Hyperliquid.

## 📊 Project Overview

This project analyzes 211,000+ trades to understand how Bitcoin market sentiment affects trader performance. Using historical trading data from Hyperliquid and the Fear & Greed Index, we uncover patterns that can drive smarter trading strategies.

## 📁 Dataset

- **Historical Trading Data**: 211,224 trades from Hyperliquid
  - Columns: Account, Coin, Execution Price, Size, Side, Timestamp, Closed PnL, etc.
- **Fear & Greed Index**: 2,644 sentiment records
  - Columns: Date, Classification (Fear/Greed)

## 🔍 Key Findings

[Results will be added after analysis]

## 📈 Visualizations

- `sentiment_comparison.png` - Performance metrics by sentiment
- `pnl_distribution.png` - PnL distribution across sentiments
- `pnl_timeline.png` - Daily PnL trends over time
- `top_traders.png` - Top 10 trader analysis
- `coin_performance.png` - Coin-specific performance

## 🛠️ Technologies Used

- Python 3.12
- pandas - Data manipulation
- matplotlib & seaborn - Data visualization
- NumPy - Numerical computations

## 🚀 How to Run

1. Install required packages:
```bash
pip install pandas numpy matplotlib seaborn
```

2. Place your CSV files in the project directory:
   - `historical_data.csv`
   - `fear_greed_index.csv`

3. Run the analysis:
```bash
python3 sentiment_analysis.py
```

## 📄 Output Files

- **Charts**: 5 PNG visualizations
- **Data**: `sentiment_metrics.csv`, `top_traders.csv`
- **Report**: `analysis_insights.txt`

## 👨‍💻 Author

[Your Name]

## 📅 Date

November 2024
```

---

## 🚫 **STEP 5: Create .gitignore File**

Create a file called `.gitignore` to exclude sensitive/large files:
```
# Data files (too large for git)
historical_data.csv
fear_greed_index.csv

# Output files
*.png
*.csv
*.txt

# Python cache
__pycache__/
*.py[cod]
*$py.class

# Virtual environment
venv/
env/

# OS files
.DS_Store
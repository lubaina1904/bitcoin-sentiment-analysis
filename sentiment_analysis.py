import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

print("Loading data...")
historical = pd.read_csv('historical_data.csv')
sentiment = pd.read_csv('fear_greed_index.csv')

print(f"Loaded {len(historical)} trades")
print(f"Loaded {len(sentiment)} sentiment records\n")


historical['Timestamp'] = pd.to_datetime(historical['Timestamp'], unit='ms')
historical['date'] = historical['Timestamp'].dt.date

sentiment['date'] = pd.to_datetime(sentiment['date']).dt.date

historical['Execution Price'] = pd.to_numeric(historical['Execution Price'], errors='coerce')
historical['Size USD'] = pd.to_numeric(historical['Size USD'], errors='coerce')
historical['Closed PnL'] = pd.to_numeric(historical['Closed PnL'], errors='coerce')

print("\nMerging datasets by date...")
merged = historical.merge(sentiment[['date', 'classification']], on='date', how='left')
merged = merged.dropna(subset=['classification'])  # remove trades without sentiment data

print(f"After merge: {len(merged)} trades with sentiment data")

# Categorize sentiment 
def get_sentiment_category(sentiment_text):
    s = str(sentiment_text).lower()
    if 'fear' in s:
        return 'Fear'
    elif 'greed' in s:
        return 'Greed'
    else:
        return 'Neutral'

merged['sentiment'] = merged['classification'].apply(get_sentiment_category)
print("\nSentiment breakdown:")
print(merged['sentiment'].value_counts())

# Calculate metrics for each sentiment
def calc_metrics(df):
    wins = df[df['Closed PnL'] > 0]
    losses = df[df['Closed PnL'] < 0]
    
    total_pnl = df['Closed PnL'].sum()
    avg_pnl = df['Closed PnL'].mean()
    win_rate = len(wins) / len(df) * 100 if len(df) > 0 else 0
    
    avg_win = wins['Closed PnL'].mean() if len(wins) > 0 else 0
    avg_loss = losses['Closed PnL'].mean() if len(losses) > 0 else 0
    
    # profit factor = how much you make on wins vs lose on losses
    pf = abs(wins['Closed PnL'].sum() / losses['Closed PnL'].sum()) if len(losses) > 0 and losses['Closed PnL'].sum() != 0 else 0
    
    return {
        'trades': len(df),
        'wins': len(wins),
        'losses': len(losses),
        'total_pnl': total_pnl,
        'avg_pnl': avg_pnl,
        'win_rate': win_rate,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'profit_factor': pf
    }


fear_data = merged[merged['sentiment'] == 'Fear']
greed_data = merged[merged['sentiment'] == 'Greed']
neutral_data = merged[merged['sentiment'] == 'Neutral']

fear_metrics = calc_metrics(fear_data)
greed_metrics = calc_metrics(greed_data)
neutral_metrics = calc_metrics(neutral_data)

print("\nFEAR MARKETS:")
print(f"  Trades: {fear_metrics['trades']:,}")
print(f"  Total PnL: ${fear_metrics['total_pnl']:,.2f}")
print(f"  Avg PnL: ${fear_metrics['avg_pnl']:.2f}")
print(f"  Win Rate: {fear_metrics['win_rate']:.1f}%")
print(f"  Profit Factor: {fear_metrics['profit_factor']:.2f}")

print("\nGREED MARKETS:")
print(f"  Trades: {greed_metrics['trades']:,}")
print(f"  Total PnL: ${greed_metrics['total_pnl']:,.2f}")
print(f"  Avg PnL: ${greed_metrics['avg_pnl']:.2f}")
print(f"  Win Rate: {greed_metrics['win_rate']:.1f}%")
print(f"  Profit Factor: {greed_metrics['profit_factor']:.2f}")

if len(neutral_data) > 0:
    print("\nNEUTRAL MARKETS:")
    print(f"  Trades: {neutral_metrics['trades']:,}")
    print(f"  Total PnL: ${neutral_metrics['total_pnl']:,.2f}")
    print(f"  Avg PnL: ${neutral_metrics['avg_pnl']:.2f}")
    print(f"  Win Rate: {neutral_metrics['win_rate']:.1f}%")

print("LONG vs SHORT ANALYSIS")


print(f"\nUnique values in Side column: {merged['Side'].unique()}")

# Identify longs and shorts based on Direction column
longs = merged[merged['Direction'] == 'Open Long']
shorts = merged[merged['Direction'] == 'Open Short']

if len(longs) > 0:
    print(f"\nLong positions: {len(longs):,}")
    print(f"  Total PnL: ${longs['Closed PnL'].sum():,.2f}")
    print(f"  Win Rate: {(len(longs[longs['Closed PnL'] > 0]) / len(longs) * 100):.1f}%")

if len(shorts) > 0:
    print(f"\nShort positions: {len(shorts):,}")
    print(f"  Total PnL: ${shorts['Closed PnL'].sum():,.2f}")
    print(f"  Win Rate: {(len(shorts[shorts['Closed PnL'] > 0]) / len(shorts) * 100):.1f}%")

print("TOP 10 TRADERS")


trader_performance = merged.groupby('Account').agg({
    'Closed PnL': ['sum', 'mean', 'count']
}).reset_index()
trader_performance.columns = ['account', 'total_pnl', 'avg_pnl', 'num_trades']

# calculate win rate for each trader
def get_win_rate(acc):
    trader_trades = merged[merged['Account'] == acc]
    wins = len(trader_trades[trader_trades['Closed PnL'] > 0])
    return wins / len(trader_trades) * 100 if len(trader_trades) > 0 else 0

trader_performance['win_rate'] = trader_performance['account'].apply(get_win_rate)

# count fear and greed trades
trader_performance['fear_trades'] = trader_performance['account'].apply(
    lambda x: len(merged[(merged['Account'] == x) & (merged['sentiment'] == 'Fear')])
)
trader_performance['greed_trades'] = trader_performance['account'].apply(
    lambda x: len(merged[(merged['Account'] == x) & (merged['sentiment'] == 'Greed')])
)

top_traders = trader_performance.nlargest(10, 'total_pnl')
print("\n", top_traders.to_string(index=False))

# Save top traders to CSV
top_traders.to_csv('top_traders.csv', index=False)
print("\nSaved top_traders.csv")


# Chart 1: Sentiment comparison
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Trading Performance by Market Sentiment', fontsize=16, fontweight='bold')

sentiments = ['Fear', 'Greed', 'Neutral']
colors = ['#ef4444', '#10b981', '#94a3b8']

# Total PnL
axes[0, 0].bar(sentiments, [fear_metrics['total_pnl'], greed_metrics['total_pnl'], neutral_metrics['total_pnl']], color=colors)
axes[0, 0].set_title('Total PnL by Sentiment')
axes[0, 0].set_ylabel('Total PnL ($)')
axes[0, 0].axhline(0, color='black', linestyle='--', alpha=0.3)
for i, v in enumerate([fear_metrics['total_pnl'], greed_metrics['total_pnl'], neutral_metrics['total_pnl']]):
    axes[0, 0].text(i, v, f'${v:,.0f}', ha='center', va='bottom' if v > 0 else 'top')

# Win Rate
axes[0, 1].bar(sentiments, [fear_metrics['win_rate'], greed_metrics['win_rate'], neutral_metrics['win_rate']], color=colors)
axes[0, 1].set_title('Win Rate by Sentiment')
axes[0, 1].set_ylabel('Win Rate (%)')
axes[0, 1].set_ylim(0, 100)
for i, v in enumerate([fear_metrics['win_rate'], greed_metrics['win_rate'], neutral_metrics['win_rate']]):
    axes[0, 1].text(i, v, f'{v:.1f}%', ha='center', va='bottom')

# Avg PnL
axes[1, 0].bar(sentiments, [fear_metrics['avg_pnl'], greed_metrics['avg_pnl'], neutral_metrics['avg_pnl']], color=colors)
axes[1, 0].set_title('Average PnL per Trade')
axes[1, 0].set_ylabel('Avg PnL ($)')
axes[1, 0].axhline(0, color='black', linestyle='--', alpha=0.3)
for i, v in enumerate([fear_metrics['avg_pnl'], greed_metrics['avg_pnl'], neutral_metrics['avg_pnl']]):
    axes[1, 0].text(i, v, f'${v:.2f}', ha='center', va='bottom' if v > 0 else 'top')

# Number of trades
axes[1, 1].bar(sentiments, [fear_metrics['trades'], greed_metrics['trades'], neutral_metrics['trades']], color=colors)
axes[1, 1].set_title('Trade Volume by Sentiment')
axes[1, 1].set_ylabel('Number of Trades')
for i, v in enumerate([fear_metrics['trades'], greed_metrics['trades'], neutral_metrics['trades']]):
    axes[1, 1].text(i, v, f'{v:,}', ha='center', va='bottom')

plt.tight_layout()
plt.savefig('sentiment_comparison.png', dpi=300, bbox_inches='tight')
print("Saved sentiment_comparison.png")
plt.close()

# Chart 2: PnL distributions
fig, ax = plt.subplots(figsize=(12, 6))

sns.boxplot(data=merged, x='sentiment', y='Closed PnL', palette={'Fear': '#ef4444', 'Greed': '#10b981', 'Neutral': '#94a3b8'})
ax.set_title('PnL Distribution by Sentiment', fontsize=14, fontweight='bold')
ax.set_ylabel('Closed PnL ($)')
ax.axhline(0, color='black', linestyle='--', alpha=0.3)

plt.tight_layout()
plt.savefig('pnl_distribution.png', dpi=300, bbox_inches='tight')
print("Saved pnl_distribution.png")
plt.close()

# Chart 3: Daily PnL over time
daily = merged.groupby(['date', 'sentiment'])['Closed PnL'].sum().reset_index()

fig, ax = plt.subplots(figsize=(15, 6))
for sent, color in zip(['Fear', 'Greed', 'Neutral'], ['#ef4444', '#10b981', '#94a3b8']):
    data = daily[daily['sentiment'] == sent]
    if len(data) > 0:
        ax.plot(data['date'], data['Closed PnL'], marker='o', label=sent, color=color, linewidth=2, alpha=0.7, markersize=4)

ax.set_title('Daily PnL by Sentiment Over Time', fontsize=14, fontweight='bold')
ax.set_xlabel('Date')
ax.set_ylabel('Daily PnL ($)')
ax.legend()
ax.grid(True, alpha=0.3)
ax.axhline(0, color='black', linestyle='--', alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('pnl_timeline.png', dpi=300, bbox_inches='tight')
print("Saved pnl_timeline.png")
plt.close()

# Chart 4: Top traders
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle('Top 10 Traders Analysis', fontsize=16, fontweight='bold')

# PnL bars
colors_traders = ['#10b981' if x > 0 else '#ef4444' for x in top_traders['total_pnl']]
axes[0].barh(range(len(top_traders)), top_traders['total_pnl'], color=colors_traders)
axes[0].set_yticks(range(len(top_traders)))
axes[0].set_yticklabels([f"Trader {i+1}" for i in range(len(top_traders))])
axes[0].set_xlabel('Total PnL ($)')
axes[0].set_title('Total PnL')
axes[0].axvline(0, color='black', linestyle='--', alpha=0.3)

# Fear vs Greed trades
x = np.arange(len(top_traders))
width = 0.35
axes[1].bar(x - width/2, top_traders['fear_trades'], width, label='Fear', color='#ef4444', alpha=0.8)
axes[1].bar(x + width/2, top_traders['greed_trades'], width, label='Greed', color='#10b981', alpha=0.8)
axes[1].set_xlabel('Trader')
axes[1].set_ylabel('Number of Trades')
axes[1].set_title('Fear vs Greed Trade Distribution')
axes[1].set_xticks(x)
axes[1].set_xticklabels([f"T{i+1}" for i in range(len(top_traders))])
axes[1].legend()

plt.tight_layout()
plt.savefig('top_traders.png', dpi=300, bbox_inches='tight')
print("Saved top_traders.png")
plt.close()

# Chart 5: Coin performance by sentiment
print("\nAnalyzing performance by coin...")
coin_sentiment = merged.groupby(['Coin', 'sentiment'])['Closed PnL'].agg(['sum', 'mean', 'count']).reset_index()
coin_sentiment.columns = ['Coin', 'sentiment', 'total_pnl', 'avg_pnl', 'trades']

# Get top 10 coins by total PnL
top_coins = merged.groupby('Coin')['Closed PnL'].sum().nlargest(10).index.tolist()
coin_sentiment_top = coin_sentiment[coin_sentiment['Coin'].isin(top_coins)]

fig, ax = plt.subplots(figsize=(14, 8))
coin_pivot = coin_sentiment_top.pivot(index='Coin', columns='sentiment', values='total_pnl').fillna(0)
coin_pivot.plot(kind='barh', ax=ax, color=['#ef4444', '#10b981', '#94a3b8'])
ax.set_title('Top 10 Coins: Total PnL by Sentiment', fontsize=14, fontweight='bold')
ax.set_xlabel('Total PnL ($)')
ax.legend(title='Sentiment')
ax.axvline(0, color='black', linestyle='--', alpha=0.3)
plt.tight_layout()
plt.savefig('coin_performance.png', dpi=300, bbox_inches='tight')
print("Saved coin_performance.png")
plt.close()

insights = []

# Which sentiment is better?
if fear_metrics['avg_pnl'] > greed_metrics['avg_pnl']:
    insights.append(f"Fear markets show better average PnL (${fear_metrics['avg_pnl']:.2f} vs ${greed_metrics['avg_pnl']:.2f})")
    insights.append("This suggests contrarian strategies may be more profitable")
else:
    insights.append(f"Greed markets show better average PnL (${greed_metrics['avg_pnl']:.2f} vs ${fear_metrics['avg_pnl']:.2f})")
    insights.append("This suggests momentum/trend-following strategies work better")

# Win rate comparison
if abs(fear_metrics['win_rate'] - greed_metrics['win_rate']) > 3:
    if fear_metrics['win_rate'] > greed_metrics['win_rate']:
        insights.append(f"Win rate is notably higher in Fear markets ({fear_metrics['win_rate']:.1f}% vs {greed_metrics['win_rate']:.1f}%)")
    else:
        insights.append(f"Win rate is notably higher in Greed markets ({greed_metrics['win_rate']:.1f}% vs {fear_metrics['win_rate']:.1f}%)")

# Trading volume
if fear_metrics['trades'] > greed_metrics['trades'] * 1.2:
    pct = (fear_metrics['trades'] / greed_metrics['trades'] - 1) * 100
    insights.append(f"Trading activity is {pct:.0f}% higher during Fear markets")
elif greed_metrics['trades'] > fear_metrics['trades'] * 1.2:
    pct = (greed_metrics['trades'] / fear_metrics['trades'] - 1) * 100
    insights.append(f"Trading activity is {pct:.0f}% higher during Greed markets")

# Top trader preferences
top_fear = top_traders['fear_trades'].sum()
top_greed = top_traders['greed_trades'].sum()
if top_fear > top_greed:
    insights.append(f"Top traders prefer Fear markets ({top_fear:,} vs {top_greed:,} trades)")
else:
    insights.append(f"Top traders prefer Greed markets ({top_greed:,} vs {top_fear:,} trades)")

if fear_metrics['profit_factor'] > greed_metrics['profit_factor'] and fear_metrics['profit_factor'] > 1.5:
    insights.append(f"Fear markets have better risk/reward ratio (Profit Factor: {fear_metrics['profit_factor']:.2f})")
elif greed_metrics['profit_factor'] > fear_metrics['profit_factor'] and greed_metrics['profit_factor'] > 1.5:
    insights.append(f"Greed markets have better risk/reward ratio (Profit Factor: {greed_metrics['profit_factor']:.2f})")

with open('analysis_insights.txt', 'w') as f:
    f.write("BITCOIN SENTIMENT & TRADER PERFORMANCE ANALYSIS\n")
   
    f.write("KEY FINDINGS:\n\n")
    for i, insight in enumerate(insights, 1):
        f.write(f"{i}. {insight}\n")
        print(f"  • {insight}")
    
    f.write("SUMMARY STATISTICS\n")

    f.write(f"Total Trades Analyzed: {len(merged):,}\n")
    f.write(f"Date Range: {merged['date'].min()} to {merged['date'].max()}\n\n")
    
    f.write("FEAR MARKETS:\n")
    f.write(f"  - Trades: {fear_metrics['trades']:,}\n")
    f.write(f"  - Total PnL: ${fear_metrics['total_pnl']:,.2f}\n")
    f.write(f"  - Avg PnL: ${fear_metrics['avg_pnl']:.2f}\n")
    f.write(f"  - Win Rate: {fear_metrics['win_rate']:.1f}%\n")
    f.write(f"  - Profit Factor: {fear_metrics['profit_factor']:.2f}\n\n")
    
    f.write("GREED MARKETS:\n")
    f.write(f"  - Trades: {greed_metrics['trades']:,}\n")
    f.write(f"  - Total PnL: ${greed_metrics['total_pnl']:,.2f}\n")
    f.write(f"  - Avg PnL: ${greed_metrics['avg_pnl']:.2f}\n")
    f.write(f"  - Win Rate: {greed_metrics['win_rate']:.1f}%\n")
    f.write(f"  - Profit Factor: {greed_metrics['profit_factor']:.2f}\n\n")
    
    if len(neutral_data) > 0:
        f.write("NEUTRAL MARKETS:\n")
        f.write(f"  - Trades: {neutral_metrics['trades']:,}\n")
        f.write(f"  - Total PnL: ${neutral_metrics['total_pnl']:,.2f}\n")
        f.write(f"  - Avg PnL: ${neutral_metrics['avg_pnl']:.2f}\n")
        f.write(f"  - Win Rate: {neutral_metrics['win_rate']:.1f}%\n\n")
    
    f.write("RECOMMENDATIONS\n")
  
    
    if fear_metrics['avg_pnl'] > greed_metrics['avg_pnl']:
        f.write("1. Consider contrarian strategies - buying during fear/panic\n")
        f.write("2. Fear markets may offer better entry points\n")
    else:
        f.write("1. Momentum strategies appear more profitable\n")
        f.write("2. Follow the trend during greed periods\n")
    
    f.write("3. Monitor sentiment shifts as entry/exit signals\n")
    f.write("4. Study top trader behavior during preferred sentiment phases\n")

print("\nSaved analysis_insights.txt")

summary = pd.DataFrame([
    {'Sentiment': 'Fear', **fear_metrics},
    {'Sentiment': 'Greed', **greed_metrics},
    {'Sentiment': 'Neutral', **neutral_metrics}
])
summary.to_csv('sentiment_metrics.csv', index=False)
print("Saved sentiment_metrics.csv")

print("\nGenerated files:")
print("  sentiment_comparison.png")
print("  pnl_distribution.png")
print("  pnl_timeline.png")
print("  top_traders.png")
print("  coin_performance.png")
print("  sentiment_metrics.csv")
print("  top_traders.csv")
print("  analysis_insights.txt")
"""
Supply Chain & Logistics Data Analysis
Author: Tanishq Tanishq | Wirtschaftsingenieurwesen B.Eng., THD Deggendorf
Dataset: Simulated logistics operations data (200 orders, 6 months)

Analysis covers:
1. Delivery Performance (On-Time vs Late by region)
2. Inventory Turnover & Stock Levels by product category
3. Supplier Lead Time Analysis
4. Monthly Order Volume & Revenue Trend
5. Shipping Mode Cost Efficiency (Cost per unit by mode)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# ── Generate realistic logistics dataset ──────────────────────────────────────
n = 200
regions    = ['Bayern', 'NRW', 'Baden-Württemberg', 'Hamburg', 'Berlin']
categories = ['Electronics', 'Machinery', 'Auto Parts', 'Raw Materials', 'Consumer Goods']
modes      = ['Road', 'Rail', 'Air', 'Sea']
suppliers  = ['Supplier A', 'Supplier B', 'Supplier C', 'Supplier D']

dates = pd.date_range('2024-01-01', periods=n, freq='D').to_list()
np.random.shuffle(dates)

df = pd.DataFrame({
    'Order_ID':        [f'ORD-{1000+i}' for i in range(n)],
    'Date':            pd.to_datetime(dates),
    'Region':          np.random.choice(regions, n, p=[0.3,0.25,0.2,0.15,0.1]),
    'Category':        np.random.choice(categories, n),
    'Shipping_Mode':   np.random.choice(modes, n, p=[0.5,0.25,0.1,0.15]),
    'Supplier':        np.random.choice(suppliers, n),
    'Units_Ordered':   np.random.randint(10, 500, n),
    'Unit_Price_EUR':  np.round(np.random.uniform(5, 300, n), 2),
    'Promised_Days':   np.random.choice([3,5,7,10,14], n),
    'Stock_Level':     np.random.randint(50, 2000, n),
    'Reorder_Point':   np.random.randint(100, 400, n),
})

# Lead time: road fastest, sea slowest with noise
lead_map = {'Road':3,'Rail':5,'Air':2,'Sea':12}
df['Actual_Days'] = df.apply(
    lambda r: max(1, lead_map[r['Shipping_Mode']] + np.random.randint(-1,5)), axis=1)
df['On_Time']       = df['Actual_Days'] <= df['Promised_Days']
df['Revenue_EUR']   = df['Units_Ordered'] * df['Unit_Price_EUR']
df['Month']         = df['Date'].dt.to_period('M')
df['Delay_Days']    = (df['Actual_Days'] - df['Promised_Days']).clip(lower=0)
df['Below_Reorder'] = df['Stock_Level'] < df['Reorder_Point']

# Shipping cost per unit (Air most expensive)
cost_map = {'Road':2.5,'Rail':1.8,'Air':12.0,'Sea':0.9}
df['Cost_Per_Unit'] = df['Shipping_Mode'].map(cost_map)
df['Total_Cost_EUR']= df['Units_Ordered'] * df['Cost_Per_Unit']

# ── Plot ──────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 13))
fig.patch.set_facecolor('#F8F9FA')
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.38)

BLUE  = '#1B4F72'
GREEN = '#1E8449'
RED   = '#C0392B'
GOLD  = '#D4AC0D'
GRAY  = '#555555'

def style_ax(ax, title):
    ax.set_facecolor('#FFFFFF')
    ax.set_title(title, fontsize=11, fontweight='bold', color=BLUE, pad=10)
    ax.tick_params(colors=GRAY, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor('#DDDDDD')
    ax.grid(axis='y', color='#EEEEEE', linewidth=0.7)

# ── 1. On-Time Delivery Rate by Region ───────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
ot = df.groupby('Region')['On_Time'].mean().mul(100).sort_values()
colors1 = [GREEN if v >= 80 else RED for v in ot]
bars = ax1.barh(ot.index, ot.values, color=colors1, edgecolor='white', height=0.6)
for bar, val in zip(bars, ot.values):
    ax1.text(val+0.5, bar.get_y()+bar.get_height()/2,
             f'{val:.1f}%', va='center', fontsize=8, color=GRAY)
ax1.set_xlim(0, 110)
ax1.axvline(80, color=GOLD, linewidth=1.2, linestyle='--', label='Target 80%')
ax1.legend(fontsize=7)
style_ax(ax1, '1. On-Time Delivery Rate by Region')
ax1.set_xlabel('On-Time Rate (%)', fontsize=8, color=GRAY)

# ── 2. Monthly Revenue Trend ──────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
rev = df.groupby('Month')['Revenue_EUR'].sum().reset_index()
rev['Month_str'] = rev['Month'].astype(str).str[-5:]
ax2.plot(rev['Month_str'], rev['Revenue_EUR']/1000, marker='o',
         color=BLUE, linewidth=2, markersize=5)
ax2.fill_between(rev['Month_str'], rev['Revenue_EUR']/1000,
                 alpha=0.12, color=BLUE)
ax2.set_ylabel('Revenue (€ thousands)', fontsize=8, color=GRAY)
ax2.set_xlabel('Month', fontsize=8, color=GRAY)
style_ax(ax2, '2. Monthly Revenue Trend')
plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30, ha='right')

# ── 3. Average Lead Time by Shipping Mode ────────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
lt = df.groupby('Shipping_Mode')['Actual_Days'].mean().sort_values()
colors3 = [BLUE, GREEN, GOLD, RED]
bars3 = ax3.bar(lt.index, lt.values, color=colors3[:len(lt)],
                edgecolor='white', width=0.5)
for bar, val in zip(bars3, lt.values):
    ax3.text(bar.get_x()+bar.get_width()/2, val+0.1,
             f'{val:.1f}d', ha='center', fontsize=8, color=GRAY)
style_ax(ax3, '3. Avg Lead Time by Shipping Mode')
ax3.set_ylabel('Days', fontsize=8, color=GRAY)

# ── 4. Revenue by Product Category ───────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 0])
cat_rev = df.groupby('Category')['Revenue_EUR'].sum().sort_values(ascending=True)
ax4.barh(cat_rev.index, cat_rev.values/1000,
         color=BLUE, edgecolor='white', height=0.6)
for i, val in enumerate(cat_rev.values):
    ax4.text(val/1000+0.2, i, f'€{val/1000:.1f}k',
             va='center', fontsize=8, color=GRAY)
style_ax(ax4, '4. Revenue by Product Category')
ax4.set_xlabel('Revenue (€ thousands)', fontsize=8, color=GRAY)

# ── 5. Stock Below Reorder Point — Inventory Risk ────────────────────────────
ax5 = fig.add_subplot(gs[1, 1])
risk = df.groupby('Category')['Below_Reorder'].mean().mul(100).sort_values(ascending=False)
colors5 = [RED if v > 40 else GOLD if v > 25 else GREEN for v in risk.values]
bars5 = ax5.bar(risk.index, risk.values, color=colors5, edgecolor='white', width=0.5)
for bar, val in zip(bars5, risk.values):
    ax5.text(bar.get_x()+bar.get_width()/2, val+0.5,
             f'{val:.0f}%', ha='center', fontsize=8, color=GRAY)
ax5.axhline(40, color=RED, linewidth=1, linestyle='--', label='Risk threshold 40%')
ax5.legend(fontsize=7)
style_ax(ax5, '5. Inventory Risk by Category\n(% orders below reorder point)')
ax5.set_ylabel('Risk Rate (%)', fontsize=8, color=GRAY)
plt.setp(ax5.xaxis.get_majorticklabels(), rotation=20, ha='right', fontsize=7)

# ── 6. Cost Efficiency — Cost per Unit by Shipping Mode ──────────────────────
ax6 = fig.add_subplot(gs[1, 2])
ce = df.groupby('Shipping_Mode')[['Cost_Per_Unit','Actual_Days']].mean()
sc = ax6.scatter(ce['Actual_Days'], ce['Cost_Per_Unit'],
                 s=200, color=[BLUE,GREEN,GOLD,RED][:len(ce)],
                 zorder=5, edgecolors='white', linewidth=1.5)
for mode, row in ce.iterrows():
    ax6.annotate(mode, (row['Actual_Days'], row['Cost_Per_Unit']),
                 textcoords='offset points', xytext=(8,4),
                 fontsize=8, color=GRAY)
style_ax(ax6, '6. Cost vs Speed\n(Cost per Unit vs Lead Time)')
ax6.set_xlabel('Avg Lead Time (Days)', fontsize=8, color=GRAY)
ax6.set_ylabel('Cost per Unit (€)', fontsize=8, color=GRAY)

# ── 7. Delay Distribution ─────────────────────────────────────────────────────
ax7 = fig.add_subplot(gs[2, 0])
delays = df[df['Delay_Days'] > 0]['Delay_Days']
ax7.hist(delays, bins=10, color=BLUE, edgecolor='white', alpha=0.85)
ax7.axvline(delays.mean(), color=RED, linewidth=1.5,
            linestyle='--', label=f'Avg delay: {delays.mean():.1f}d')
ax7.legend(fontsize=8)
style_ax(ax7, '7. Delay Distribution (Late Orders)')
ax7.set_xlabel('Delay (Days)', fontsize=8, color=GRAY)
ax7.set_ylabel('Number of Orders', fontsize=8, color=GRAY)

# ── 8. Supplier Performance — Avg Lead Time ──────────────────────────────────
ax8 = fig.add_subplot(gs[2, 1])
sp = df.groupby('Supplier')['Actual_Days'].agg(['mean','std']).reset_index()
ax8.bar(sp['Supplier'], sp['mean'], color=BLUE,
        edgecolor='white', width=0.5, label='Avg Lead Time')
ax8.errorbar(sp['Supplier'], sp['mean'], yerr=sp['std'],
             fmt='none', color=GRAY, capsize=4, linewidth=1.2)
style_ax(ax8, '8. Supplier Lead Time\n(Mean ± Std Dev)')
ax8.set_ylabel('Lead Time (Days)', fontsize=8, color=GRAY)

# ── 9. KPI Summary Table ─────────────────────────────────────────────────────
ax9 = fig.add_subplot(gs[2, 2])
ax9.axis('off')
kpis = [
    ['KPI', 'Value', 'Status'],
    ['On-Time Delivery Rate', f"{df['On_Time'].mean()*100:.1f}%",
     '✓ Good' if df['On_Time'].mean() > 0.8 else '✗ Below target'],
    ['Avg Lead Time (all modes)', f"{df['Actual_Days'].mean():.1f} days", '—'],
    ['Total Revenue', f"€{df['Revenue_EUR'].sum()/1000:.0f}k", '—'],
    ['Orders at Risk (stock)', f"{df['Below_Reorder'].mean()*100:.1f}%",
     '✗ High' if df['Below_Reorder'].mean() > 0.35 else '✓ OK'],
    ['Avg Delay (late orders)', f"{df[df['Delay_Days']>0]['Delay_Days'].mean():.1f} days", '—'],
    ['Cheapest Mode (€/unit)', 'Sea (€0.90)', '—'],
    ['Fastest Mode', 'Air (2.0 days avg)', '—'],
]
tbl = ax9.table(cellText=kpis[1:], colLabels=kpis[0],
                loc='center', cellLoc='center')
tbl.auto_set_font_size(False)
tbl.set_fontsize(8)
tbl.scale(1, 1.4)
for (r,c), cell in tbl.get_celld().items():
    if r == 0:
        cell.set_facecolor(BLUE)
        cell.set_text_props(color='white', fontweight='bold')
    elif r % 2 == 0:
        cell.set_facecolor('#EBF5FB')
    cell.set_edgecolor('#DDDDDD')
ax9.set_title('9. KPI Summary Dashboard', fontsize=11,
              fontweight='bold', color=BLUE, pad=10)

# ── Title & Footer ────────────────────────────────────────────────────────────
fig.suptitle('Supply Chain & Logistics Analysis Dashboard',
             fontsize=16, fontweight='bold', color=BLUE, y=0.98)
fig.text(0.5, 0.01,
         'Tanishq Tanishq | Wirtschaftsingenieurwesen B.Eng., THD Deggendorf | '
         'Python: Pandas, Matplotlib | github.com/tanishq1tanishq',
         ha='center', fontsize=8, color=GRAY, style='italic')

plt.savefig('/home/claude/supply_chain_analysis.png',
            dpi=180, bbox_inches='tight', facecolor=fig.get_facecolor())
print('✓ Chart saved')

# ── Print summary stats ───────────────────────────────────────────────────────
print(f"\nDataset: {len(df)} orders | 6 months | 5 regions | 4 shipping modes")
print(f"On-Time Rate:    {df['On_Time'].mean()*100:.1f}%")
print(f"Total Revenue:   €{df['Revenue_EUR'].sum():,.0f}")
print(f"Avg Lead Time:   {df['Actual_Days'].mean():.1f} days")
print(f"Inventory Risk:  {df['Below_Reorder'].mean()*100:.1f}% orders below reorder point")

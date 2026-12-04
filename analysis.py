"""Builds the six report figures from the Our World in Data CO2 dataset."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns

d = pd.read_csv("data/owid-co2-data.csv")
Y = 2024
w = d[d.country == "World"].set_index("year")
c = d[d.iso_code.str.len() == 3].copy()
sns.set_theme(style="whitegrid", font="DejaVu Sans")
plt.rcParams.update({"axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.dpi": 200})
COL = ["#2a78d6", "#1baa7a", "#eda100", "#e34948", "#7a5cc7"]

def save(name):
    plt.tight_layout(); plt.savefig(f"figures/{name}.png", bbox_inches="tight"); plt.close()

# 1 Stacked area: sources
s = w.loc[1900:Y, ["coal_co2", "oil_co2", "gas_co2", "cement_co2", "flaring_co2"]] / 1000
plt.figure(figsize=(9, 5))
plt.stackplot(s.index, s.T, labels=["Coal", "Oil", "Gas", "Cement", "Flaring"], colors=COL)
for yr, t in [(1945, "End of WWII"), (2008.8, "Financial crisis"), (2020, "COVID-19")]:
    v = s.loc[int(yr)].sum()
    plt.annotate(t, (int(yr), v), (int(yr) - 28, v + 5), arrowprops=dict(arrowstyle="->", color="black"), fontsize=9)
plt.legend(loc="upper left"); plt.ylabel("Billion tonnes CO2"); plt.xlim(1900, Y); plt.ylim(0, 45)
plt.title("Global fossil CO2 emissions by source, 1900-2024"); save("fig1_sources")

# 2 Total vs per capita
top = c[c.year == Y].nlargest(10, "co2")
fig, ax = plt.subplots(1, 2, figsize=(10, 5))
for a, col, t, div in [(ax[0], "co2", "Total (billion tonnes)", 1000), (ax[1], "co2_per_capita", "Per person (tonnes)", 1)]:
    q = top.sort_values(col)
    b = a.barh(q.country, q[col] / div, color=["#e34948" if n == "India" else "#2a78d6" for n in q.country])
    a.bar_label(b, fmt="%.1f", padding=3, fontsize=9); a.set_title(t); a.grid(axis="y", visible=False); a.margins(x=.12)
w_pc = w.loc[Y, "co2_per_capita"]
ax[1].axvline(w_pc, ls="--", color="black", lw=1); ax[1].text(w_pc + .3, -.45, f"World {w_pc:.1f}", fontsize=8)
fig.suptitle("Ten largest emitters, 2024: the ranking depends on the measure", fontweight="bold"); save("fig2_emitters")

# 3 Cumulative share
names = ["United States", "European Union (27)", "China", "India"]
plt.figure(figsize=(9, 5))
for n, col in zip(names, COL):
    q = d[(d.country == n) & d.year.between(1900, Y)]
    plt.plot(q.year, q.share_global_cumulative_co2, color=col, lw=2.2, label=n)
    plt.text(Y + 1, q.share_global_cumulative_co2.iloc[-1] + {"European Union (27)": .8, "China": -.8}.get(n, 0), f"{q.share_global_cumulative_co2.iloc[-1]:.1f}%", color=col, va="center", fontsize=9)
plt.legend(); plt.xlim(1900, Y + 9); plt.ylabel("Share of all CO2 emitted to date (%)")
plt.title("Historical responsibility: share of cumulative emissions"); save("fig3_cumulative")

# 4 Bubble: income vs emissions
q = c[c.year == 2022].dropna(subset=["gdp", "population", "co2_per_capita"]).copy()
q = q[(q.population > 1e6) & (q.co2_per_capita > 0)]
q["gpc"] = q.gdp / q.population
r = np.corrcoef(np.log(q.gpc), np.log(q.co2_per_capita))[0, 1]
plt.figure(figsize=(9, 6))
plt.scatter(q.gpc, q.co2_per_capita, s=q.population / 2.5e6 + 15, alpha=.55, color="#2a78d6", edgecolor="white")
for n in ["India", "China", "United States", "Qatar", "France", "Sweden", "Nigeria", "Switzerland", "South Africa", "Brazil"]:
    z = q[q.country == n]
    if len(z): plt.annotate(n, (z.gpc.iloc[0], z.co2_per_capita.iloc[0]), fontsize=9, xytext=(4, 4), textcoords="offset points")
plt.xscale("log"); plt.yscale("log")
plt.xlabel("GDP per person, 2022 (international $, log scale)"); plt.ylabel("CO2 per person, tonnes (log scale)")
plt.title(f"Richer countries usually emit more (log-log r = {r:.2f}, n = {len(q)})"); save("fig4_income")

# 5 Heatmap
hn = ["Qatar", "United States", "Russia", "Japan", "Germany", "China", "United Kingdom", "France", "World", "Brazil", "India", "Nigeria"]
h = d[d.country.isin(hn) & d.year.isin([1970, 1980, 1990, 2000, 2010, 2020, 2024])].pivot(index="country", columns="year", values="co2_per_capita")
h = h.sort_values(Y, ascending=False)
plt.figure(figsize=(9, 5.5))
sns.heatmap(h, annot=True, fmt=".1f", cmap="YlOrRd", vmax=22, linewidths=1, cbar_kws={"label": "Tonnes per person (colour capped at 22)"})
plt.title("CO2 per person across five decades"); plt.xlabel(""); plt.ylabel(""); save("fig5_heatmap")

# 6 Dumbbell: decoupling
dn = ["United Kingdom", "France", "Germany", "United States", "Japan", "Poland", "Brazil", "China", "India", "Vietnam"]
rows = []
for n in dn:
    z = d[d.country == n].set_index("year")
    rows.append((n, *[(z.loc[2022, k] / z.loc[2005, k] - 1) * 100 for k in ["gdp", "co2", "consumption_co2"]]))
t = pd.DataFrame(rows, columns=["country", "gdp", "co2", "cons"]).sort_values("co2", ascending=False)
plt.figure(figsize=(9, 5.5)); yy = np.arange(len(t))
plt.hlines(yy, t[["gdp", "co2", "cons"]].min(axis=1), t[["gdp", "co2", "cons"]].max(axis=1), color="#bbb")
for k, col, lab, m in [("gdp", COL[1], "GDP", "o"), ("co2", COL[3], "CO2 (territorial)", "o"), ("cons", COL[0], "CO2 (consumption-based)", "D")]:
    plt.scatter(t[k], yy, color=col, label=lab, s=60, marker=m, zorder=3)
plt.axvline(0, color="black", lw=1); plt.yticks(yy, t.country); plt.xscale("symlog", linthresh=50)
ticks = [-40, -20, 0, 20, 40, 100, 200, 400]; plt.xticks(ticks, [f"{v:+d}%" if v else "0" for v in ticks])
plt.xlabel("Change 2005-2022 (scale compressed beyond ±50%)"); plt.legend(loc="upper right")
plt.title("Decoupling: has growth separated from emissions?"); save("fig6_decoupling")

# Facts quoted in the report
print(w.loc[[1950, 1990, 2019, 2020, Y], ["co2", "co2_per_capita"]])
print((s.loc[Y] / s.loc[Y].sum() * 100).round(1), s.loc[Y].sum(), w.loc[Y, "co2"])
print(top[["country", "co2", "co2_per_capita", "share_global_co2"]].to_string())
for n in names: print(n, d[(d.country == n) & (d.year == Y)].share_global_cumulative_co2.values)
print(r, len(q)); print(q[q.country.isin(["India","France","Sweden","United States","China","South Africa","Switzerland","Qatar"])][["country","gpc","co2_per_capita"]])
print(h); print(t)

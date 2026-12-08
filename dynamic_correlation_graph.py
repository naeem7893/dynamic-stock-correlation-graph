# Dynamic Correlation Graphs of Stocks
#
# From daily stock returns to rolling correlation matrices, adjacency matrices and dynamic correlation graphs,
# for any companies and any time span.
#
# Pipeline: prices -> daily returns -> rolling window -> correlation matrices -> threshold -> adjacency matrices -> dynamic correlation graphs
#
# How to run: run the cells in order, or run the whole file. The code asks for your price file, then for the rolling window
# and the threshold. The window moves forward one day at a time through the whole history, and a correlation matrix, an
# adjacency matrix and a graph are built and saved for every window position. Everything goes into the outputs folder,
# and a viewer page lets you browse all windows in your web browser.


# %%
# Step 1: Required Libraries

import json
import shutil
import time
import webbrowser
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

# pandas holds the price tables and does the return and correlation calculations, and numpy stores and processes the
# many matrices at once. networkx builds the graphs, and matplotlib with seaborn draws the heatmaps and graphs. scipy
# is used only to place similar stocks next to each other in the heatmaps. json and webbrowser are used at the end to
# write the viewer page and open it, time measures how long the drawing takes, and pathlib builds file paths that work
# on every computer.


# %%
# Step 2: Settings

DATA_FILE = None        # None = ask for the file when the code runs, or give a path such as r"C:\data\prices.xlsx"
WINDOW = None           # None = ask when the code runs, or a number such as 90
THRESHOLD = None        # None = ask when the code runs, or a number such as 0.30
STEP = 1                # the window moves forward by this many days each time (1 = every day)
IMAGE_EVERY = 10000         # draw an image for every n-th window (1 = every window; use 5 or 10 for very long data)
MAX_LINKS_DRAWN = None  # None = draw every link above the threshold, or a number to draw only the strongest links
DAY_FIRST = False       # True if the dates in your file are written day first (dd/mm/yyyy)
GROUP_SIMILAR_STOCKS = True   # heatmaps: place stocks that move together next to each other
THRESHOLD_TRIALS = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60]   # only used to show how many links each threshold keeps
OPEN_VIEWER = True      # open the viewer page in the web browser when everything is finished

try:
    HERE = Path(__file__).resolve().parent
except NameError:                   # when the cells are run in an interactive window
    HERE = Path.cwd()
OUTPUT_DIR = HERE / "outputs"

# Every value you may want to change is here, so the rest of the code never needs editing. The window and the threshold are
# left empty on purpose: the code then asks for them while it runs, and typing nothing gives a sensible default. STEP
# decides how far the window moves each time. IMAGE_EVERY matters only for very
# long histories: the matrices and graphs are always calculated for every window, but drawing thousands of images takes
# time, so every n-th image can be drawn instead. MAX_LINKS_DRAWN = None means every graph shows exactly the links of its
# adjacency matrix.


# %%
# Step 3: Choose and Read the Data File

DATE_NAMES = ["date", "datetime", "timestamp", "trading date"]
STOCK_NAMES = ["ticker", "symbol", "company", "name", "stock", "code", "scrip"]
CLOSE_NAMES = ["close", "close price", "closing price", "adj close", "price", "last"]


def ask_for_file():
    """Open a file window; if that is not possible, ask for the path in the terminal."""
    path = ""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askopenfilename(title="Select your stock price file (CSV or Excel)",
                                          filetypes=[("Price files", "*.csv *.xlsx *.xls")])
        root.destroy()
    except Exception:
        pass
    if not path:
        path = input("Paste the full path of your price file (.csv or .xlsx): ")
    return Path(path.strip().strip('"').strip("'"))


def find_column(table, names):
    """Return the table column that matches the first of names (capital letters are ignored)."""
    real_names = {str(column).lower(): column for column in table.columns}
    for name in names:
        if name in real_names:
            return real_names[name]
    return None


def tidy_table(table, label):
    """Turn one table into three columns: date, stock, close.

    Three layouts are understood:
      1. long table: one row per stock per date (a stock column and a close column)
      2. one stock only: a date column and a close column (the stock is named after the sheet or file)
      3. wide table: a date column and one price column per stock
    """
    table = table.copy()
    table.columns = table.columns.astype(str).str.strip()

    date_col = find_column(table, DATE_NAMES)
    if date_col is None:
        raise ValueError(f"no date column found (columns: {list(table.columns)})")
    stock_col = find_column(table, STOCK_NAMES)
    close_col = find_column(table, CLOSE_NAMES)

    if stock_col is not None and close_col is not None:                   # layout 1
        tidy = table[[date_col, stock_col, close_col]]
        tidy.columns = ["date", "stock", "close"]
    elif close_col is not None:                                           # layout 2
        tidy = table[[date_col, close_col]].rename(columns={date_col: "date", close_col: "close"})
        tidy["stock"] = label
    else:                                                                 # layout 3
        tidy = table.melt(id_vars=date_col, var_name="stock", value_name="close")
        tidy = tidy.rename(columns={date_col: "date"})
    return tidy[["date", "stock", "close"]]


def read_prices(path):
    """Read a CSV or Excel file (every sheet of an Excel file) into one tidy price table."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if path.suffix.lower() in (".xlsx", ".xls"):
        tables = pd.read_excel(path, sheet_name=None)
    else:
        tables = {path.stem: pd.read_csv(path)}

    parts = []
    for name, table in tables.items():
        try:
            parts.append(tidy_table(table, name))
        except ValueError as error:
            print(f"Skipped '{name}': {error}")
    if not parts:
        raise ValueError("No usable data found. Expected a date column and a close (price) column, "
                         "for example: date, ticker, close.")

    prices = pd.concat(parts, ignore_index=True)
    prices["date"] = pd.to_datetime(prices["date"], errors="coerce", dayfirst=DAY_FIRST)
    prices["close"] = pd.to_numeric(prices["close"].astype(str).str.replace(",", ""), errors="coerce")
    prices["stock"] = prices["stock"].astype(str).str.strip()
    return prices


data_path = Path(DATA_FILE) if DATA_FILE else ask_for_file()
prices = read_prices(data_path)
print(f"File: {data_path.name} | {len(prices):,} rows read")

# The code asks for the price file when it runs, so the same code works for any dataset without editing. It reads CSV and
# Excel files, and it only needs a date and a closing price for each stock; open, high, low and volume columns are
# ignored if they exist. Three common layouts are understood: one long table with a stock column, one sheet or file per
# company, or one wide table with a column per company. If the file cannot be understood, the code stops with a clear
# message instead of producing wrong results.


# %%
# Step 4: Check the Data

def swap_day_month(dates):
    """Read each date again with day and month exchanged (possible only when the day is 12 or less)."""
    swapped = pd.to_datetime({"year": dates.dt.year, "month": dates.dt.day, "day": dates.dt.month}, errors="coerce")
    return swapped.where(dates.dt.day <= 12, dates)


def fix_swapped_years(prices):
    """Repair years whose dates were stored month-first.

    A year is repaired only when swapping day and month removes almost all of its weekend dates.
    """
    dates = prices["date"].drop_duplicates()
    swapped = swap_day_month(dates)

    fixed_years = []
    for year in sorted(dates.dt.year.unique()):
        this_year = dates.dt.year == year
        weekends_now = int((dates[this_year].dt.dayofweek >= 5).sum())
        weekends_swapped = int((swapped[this_year].dt.dayofweek >= 5).sum())
        if weekends_now >= 3 and weekends_swapped <= 0.2 * weekends_now:
            fixed_years.append(int(year))

    rows = prices["date"].dt.year.isin(fixed_years)
    prices.loc[rows, "date"] = swap_day_month(prices.loc[rows, "date"]).to_numpy()
    return prices, fixed_years


prices = prices.dropna(subset=["date", "close"])
prices = prices[prices["close"] > 0]
prices, fixed_years = fix_swapped_years(prices)

rows_before = len(prices)
prices = prices.drop_duplicates(["date", "stock"], keep="last").sort_values(["stock", "date"])

n_stocks_loaded = prices["stock"].nunique()
if n_stocks_loaded < 3:
    raise ValueError(f"Only {n_stocks_loaded} stock(s) found; at least 3 are needed to build a graph.")

print(f"Stocks: {n_stocks_loaded} | dates: {prices['date'].nunique()} "
      f"({prices['date'].min():%d %b %Y} to {prices['date'].max():%d %b %Y})")
print(f"Duplicate rows removed: {rows_before - len(prices)}")
print(f"Years with month-first dates repaired: {fixed_years if fixed_years else 'none'}")

# Before any calculation the data is cleaned: rows with an unreadable date or price are dropped, prices that are zero or
# negative are removed, and duplicate rows are removed, because a single bad price creates a false jump in the returns.
# The code also checks the dates. If a file mixes day-first and month-first dates (03/04 can mean 3 April or 4 March),
# prices end up on the wrong dates and the time series is scrambled. The sign is dates falling on Saturdays and Sundays,
# so a year is repaired only when swapping day and month removes almost all of them.


# %%
# Step 5: Daily Returns

# Return of stock i on day t:  r(i,t) = (C(i,t) - C(i,t-1)) / C(i,t-1)
previous_close = prices.groupby("stock")["close"].shift(1)
prices["return"] = prices["close"] / previous_close - 1

returns = prices.pivot(index="date", columns="stock", values="return").sort_index()
returns = returns.replace([np.inf, -np.inf], np.nan).dropna(how="all").dropna(axis=1, how="all")

stocks = list(returns.columns)
n = len(stocks)
n_returns = len(returns)
if n_returns < 20:
    raise ValueError(f"Only {n_returns} days of returns are available; at least 20 are needed. "
                     "Use a longer price history.")

print(f"Returns: {n_returns} days x {n} stocks "
      f"({returns.index[0]:%d %b %Y} to {returns.index[-1]:%d %b %Y})")

# The return of a stock is the percentage change of its closing price from one day to the next,
# r = (C_t - C_(t-1)) / C_(t-1). It is calculated for each company separately, so one
# stock is never compared with another by mistake, and the results are arranged in a table with one row per day and one
# column per stock. Returns are used instead of prices because they put stocks with very different price levels on the
# same scale.


# %%
# Step 6: Rolling Window and Correlation Matrices

def ask_number(question, default, kind, low, high):
    """Ask until a valid number is typed; typing nothing gives the default."""
    while True:
        text = input(f"{question} [default {default}]: ").strip()
        if text == "":
            return default
        try:
            value = kind(text)
        except ValueError:
            print("Please type a number.")
            continue
        if value < low or value > high:
            print(f"Please type a value between {low} and {high}.")
            continue
        return value


if WINDOW is None:
    print(f"\nYour data has {n_returns} daily returns. For position trading a window of 20 to 120 days is common "
          "(20 = about 1 month, 60 = 3 months, 90 = 4 months).")
    window = ask_number("How many days should one rolling window contain?", min(90, n_returns), int, 10, n_returns)
else:
    window = min(int(WINDOW), n_returns)

min_days = int(0.8 * window)             # a stock needs at least this many returns inside a window
starts = list(range(0, n_returns - window + 1, STEP))
window_ends = returns.index[[start + window - 1 for start in starts]]
n_windows = len(starts)

# One correlation matrix for every window position: days 1-90, then days 2-91, then days 3-92, and so on.
corr_stack = np.stack([returns.iloc[start:start + window].corr(min_periods=min_days).to_numpy(dtype=np.float32)
                       for start in starts])

window_folder = OUTPUT_DIR / f"window_{window}"
window_folder.mkdir(parents=True, exist_ok=True)
np.savez_compressed(window_folder / "correlation_matrices.npz", correlation=corr_stack,
                    stocks=np.array(stocks, dtype=str), window_ends=window_ends.strftime("%Y-%m-%d").to_numpy(dtype=str))

print(f"\nWindow: {window} days, moving {STEP} day(s) at a time")
print(f"Correlation matrices built: {n_windows} (one per window), each {n} x {n}")
print(f"First window ends on {window_ends[0]:%d %b %Y}, last window ends on {window_ends[-1]:%d %b %Y}")
print(f"Saved: {window_folder.name}/correlation_matrices.npz")

# The code asks for the window length, because the right length depends on the data and on how long positions are held. The
# window does not stay in one place. It covers the first 90 days of returns, then moves forward by one day and covers days
# 2 to 91, then days 3 to 92, and so on until it reaches the last day of the data. Each position gives its own correlation
# matrix, so the number of matrices is the number of returns minus the window length plus one (for example 1,236 returns
# and a 90-day window give 1,147 matrices). All of them are kept in one array and saved in one file, so the relationships
# between stocks can be followed through time instead of being frozen at the end of the data.


# %%
# Step 7: Threshold and Adjacency Matrices

upper = np.triu_indices(n, 1)
n_pairs = len(upper[0])
pair_values = corr_stack[:, upper[0], upper[1]]                       # windows x stock pairs

# How many links would each threshold keep, over all windows? (to help choose the threshold)
trials = pd.DataFrame({
    "threshold": THRESHOLD_TRIALS,
    "average links": [round(float((np.abs(pair_values) >= t).sum(axis=1).mean())) for t in THRESHOLD_TRIALS],
    "lowest": [int((np.abs(pair_values) >= t).sum(axis=1).min()) for t in THRESHOLD_TRIALS],
    "highest": [int((np.abs(pair_values) >= t).sum(axis=1).max()) for t in THRESHOLD_TRIALS],
})
trials["average share of pairs"] = (trials["average links"] / n_pairs).map("{:.1%}".format)
print(f"\nLinks per window at different thresholds (there are {n_pairs} stock pairs):")
print(trials.to_string(index=False))

if THRESHOLD is None:
    print("\nA higher threshold keeps fewer, stronger links and gives a clearer graph.")
    threshold = ask_number("Which correlation threshold should be used?", 0.30, float, 0.01, 1.0)
else:
    threshold = float(THRESHOLD)

# For every window:  A(i,j) = C(i,j) if |C(i,j)| >= threshold, otherwise 0.   The diagonal is 0 (no self links).
adjacency_stack = np.where(np.abs(corr_stack) >= threshold, corr_stack, 0.0).astype(np.float32)
adjacency_stack[:, np.arange(n), np.arange(n)] = 0

links = np.count_nonzero(adjacency_stack[:, upper[0], upper[1]], axis=1)
degrees = np.count_nonzero(adjacency_stack, axis=2)                    # windows x stocks

summary = pd.DataFrame({
    "window_end": window_ends,
    "links": links,
    "share_of_pairs": (links / n_pairs).round(4),
    "average_correlation": np.nanmean(pair_values, axis=1).round(4),
    "most_connected_stock": np.array(stocks)[degrees.argmax(axis=1)],
})

run_folder = window_folder / f"threshold_{threshold:.2f}"
run_folder.mkdir(exist_ok=True)
summary.to_csv(run_folder / "rolling_summary.csv", index=False)
np.savez_compressed(run_folder / "adjacency_matrices.npz", adjacency=adjacency_stack,
                    stocks=np.array(stocks, dtype=str), window_ends=window_ends.strftime("%Y-%m-%d").to_numpy(dtype=str))

print(f"\nThreshold {threshold:.2f} applied to all {n_windows} windows.")
print(f"Links per window: average {links.mean():.0f}, lowest {links.min()}, highest {links.max()} (out of {n_pairs} pairs)")
print(f"Saved: {run_folder.relative_to(OUTPUT_DIR)}/adjacency_matrices.npz and rolling_summary.csv")

# The threshold is asked for after the correlation matrices exist, because the small table above shows what each value would
# do: how many links it keeps in an average window, and in the quietest and busiest windows. The chosen threshold is then
# applied to every correlation matrix, not only to the last one. In each matrix, a correlation stays when its absolute value
# reaches the threshold and becomes 0 otherwise, and the diagonal is set to 0. A non-zero cell therefore means that two
# stocks are linked in that window, and its value keeps the sign and strength of the correlation. The result is one
# adjacency matrix per window, saved together in a single file, because a graph neural network needs exactly these matrices.
# The summary file lists, for every window, how many links it has and which stock is the most connected.


# %%
# Step 8: How the Graph Changes Over Time

fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
axes[0].plot(window_ends, links, color="#1f4e79", linewidth=1.5)
axes[0].set_ylabel(f"Links (|corr| >= {threshold:.2f})")
axes[0].set_title(f"The graph changes as the {window}-day window moves forward ({n_windows} windows)")
axes[1].plot(window_ends, summary["average_correlation"], color="#8e44ad", linewidth=1.5)
axes[1].set_ylabel("Average correlation")
axes[1].set_xlabel("Last day of the window")
fig.tight_layout()
fig.savefig(run_folder / "links_over_time.png", dpi=150, bbox_inches="tight")
plt.show()

# Because there is one graph for every window, this chart shows how the whole structure moves through time. The top panel
# counts the links in each window: when it rises, many stocks are moving together and diversification is weak, and when it
# falls, stocks trade more independently. The bottom panel shows the average correlation of all pairs. This chart is the
# quickest way to see which periods are worth looking at in detail among hundreds of graphs.


# %%
# Step 9: Correlation Matrix Images (every window)

# The same stock order in every heatmap (based on the average correlation over all windows), so the pictures can be compared.
average_corr = np.nanmean(corr_stack, axis=0)
distance = np.clip(1 - np.nan_to_num(average_corr), 0, None)
np.fill_diagonal(distance, 0)

order = np.arange(n)
if GROUP_SIMILAR_STOCKS:
    order = leaves_list(linkage(squareform(distance, checks=False), method="average"))

image_positions = sorted(set(range(0, n_windows, IMAGE_EVERY)) | {n_windows - 1})     # the last window is always drawn
matrix_folder = window_folder / "correlation_matrices"
matrix_folder.mkdir(exist_ok=True)


def draw_matrix(position):
    """Draw and save the correlation matrix of one window."""
    end = window_ends[position]
    shown = pd.DataFrame(corr_stack[position], index=stocks, columns=stocks).iloc[order, order]

    fig, ax = plt.subplots(figsize=(10.5, 9) if n > 40 else (8, 7))
    sns.heatmap(shown, cmap="coolwarm", vmin=-1, vmax=1, center=0, square=True, xticklabels=True, yticklabels=True,
                annot=n <= 15, fmt=".2f", cbar_kws={"label": "Correlation", "shrink": 0.75}, ax=ax)
    ax.tick_params(labelsize=5 if n > 60 else 7 if n > 25 else 9)
    ax.set_title(f"Correlation matrix | window {position + 1} of {n_windows} | {window} days ending {end:%d %b %Y}")
    ax.set_xlabel("Red = move together, blue = move in opposite directions, white = no relation. "
                  "The diagonal is 1 (a stock with itself).", fontsize=8)
    fig.savefig(matrix_folder / f"matrix_{end:%Y-%m-%d}.png", dpi=100, bbox_inches="tight")
    plt.close(fig)


started = time.time()
for count, position in enumerate(image_positions, start=1):
    draw_matrix(position)
    if count == 1 or count % 100 == 0 or count == len(image_positions):
        spent = time.time() - started
        left = spent / count * (len(image_positions) - count)
        print(f"Matrix images: {count}/{len(image_positions)} done | about {left / 60:.1f} min left")

print(f"Saved in: {matrix_folder.relative_to(OUTPUT_DIR)}/")

# One heatmap is drawn for every window. Each cell is a number between -1 and +1: close to +1 means the two stocks moved
# together in that window, close to -1 means they moved in opposite directions, and near 0 means no relation. The diagonal
# is always 1 because it compares a stock with itself. The stocks are placed in the same order in every heatmap, so the
# pictures can be compared directly, and groups such as banks or cement companies appear as red blocks in the same place
# each time. The images are saved and closed one by one instead of being kept open, which keeps the computer's memory free
# even when there are thousands of windows.


# %%
# Step 10: Correlation Graph Images (every window)

# One fixed position for every stock, based on the average correlation, so the graphs of different windows are comparable.
distance_dict = {stocks[i]: {stocks[j]: float(distance[i, j]) for j in range(n)} for i in range(n)}
position_of = nx.kamada_kawai_layout(nx.complete_graph(stocks), dist=distance_dict)

graph_folder = run_folder / "correlation_graphs"
graph_folder.mkdir(exist_ok=True)


def draw_graph(position):
    """Draw and save the correlation graph of one window."""
    end = window_ends[position]
    adjacency = adjacency_stack[position]

    rows, cols = np.nonzero(np.triu(adjacency, 1))
    all_links = sorted(((stocks[i], stocks[j], float(adjacency[i, j])) for i, j in zip(rows, cols)),
                       key=lambda link: abs(link[2]))                   # weakest first, so strong links are drawn on top
    drawn = all_links if MAX_LINKS_DRAWN is None else all_links[-MAX_LINKS_DRAWN:]

    graph = nx.Graph()
    graph.add_nodes_from(stocks)
    graph.add_weighted_edges_from(drawn)

    degree = degrees[position]                                          # links of each stock in this window
    sizes = [30 + 330 * degree[i] / max(degree.max(), 1) for i in range(n)]
    # Strong links are solid, weak links are faint, so a dense graph stays readable.
    colours = []
    for _, _, weight in drawn:
        strength = (abs(weight) - threshold) / max(1 - threshold, 1e-9)
        colours.append((0.18, 0.55, 0.34, 0.12 + 0.7 * strength) if weight > 0 else (0.75, 0.22, 0.17, 0.12 + 0.7 * strength))
    widths = [0.3 + 1.8 * abs(weight) for _, _, weight in drawn]
    labelled = stocks if n <= 40 else [stocks[i] for i in np.argsort(-degree)[:20]]

    fig, ax = plt.subplots(figsize=(11, 9) if n > 25 else (9, 7))
    nx.draw_networkx_edges(graph, position_of, ax=ax, edge_color=colours, width=widths)
    nx.draw_networkx_nodes(graph, position_of, ax=ax, node_size=sizes, node_color="#1f4e79", alpha=0.92)
    nx.draw_networkx_labels(graph, position_of, ax=ax, labels={s: s for s in labelled}, font_size=8 if n <= 25 else 6,
                            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.75})
    if 0 < len(drawn) <= 60:                                            # numbers on the links only when there are few
        nx.draw_networkx_edge_labels(graph, position_of, ax=ax, font_size=6, rotate=False,
                                     edge_labels={(a, b): f"{w:.2f}" for a, b, w in drawn})

    shown_text = f"{len(drawn)} links" if len(drawn) == len(all_links) else f"strongest {len(drawn)} of {len(all_links)} links"
    ax.set_title(f"Correlation graph | window {position + 1} of {n_windows} | {window} days ending {end:%d %b %Y} | "
                 f"{shown_text} (|corr| >= {threshold:.2f})")
    ax.text(0.5, -0.01, "Node size = number of links in this window    |    green link = move together    |    "
            "red link = move opposite    |    solid = strong, faint = weak",
            transform=ax.transAxes, ha="center", fontsize=8)
    ax.axis("off")
    fig.savefig(graph_folder / f"graph_{end:%Y-%m-%d}.jpg", dpi=100, bbox_inches="tight", pil_kwargs={"quality": 88})
    plt.close(fig)


started = time.time()
for count, position in enumerate(image_positions, start=1):
    draw_graph(position)
    if count == 1 or count % 100 == 0 or count == len(image_positions):
        spent = time.time() - started
        left = spent / count * (len(image_positions) - count)
        print(f"Graph images: {count}/{len(image_positions)} done | about {left / 60:.1f} min left")

print(f"Saved in: {graph_folder.relative_to(OUTPUT_DIR)}/")

# Each window is turned into a graph. Every stock is a node, and two stocks are joined by a link when their correlation in
# that window passed the threshold. Green links connect stocks that move together, red links connect stocks that move in
# opposite directions, solid links are strong and faint links are weak, and bigger nodes have more links, so the most
# connected stocks (the hubs) are easy to spot. Every stock keeps the same position in all graphs, so the change from one
# window to another can be seen directly: the same stocks stay in the same places, and only the links and the node sizes
# change. A graph shows exactly the links of its adjacency matrix. If a graph looks too crowded, run the code again with a
# higher threshold: fewer and stronger links are easier to read.


# %%
# Step 11: Viewer Page for All Windows

VIEWER_PAGE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Dynamic correlation graphs</title>
<style>
  body { font-family: Arial, sans-serif; margin: 16px; }
  .row { display: flex; gap: 12px; }
  .col { flex: 1; }
  img { max-width: 100%; }
  button { padding: 5px 12px; margin-right: 6px; }
</style>
</head>
<body>
<h2>Dynamic correlation graphs: every window</h2>
<p id="info"></p>
<input type="range" id="slider" min="0" value="0" style="width: 100%;">
<p><button id="previous">Previous</button><button id="play">Play</button><button id="next">Next</button>
   (the left and right arrow keys also work)</p>
<div class="row">
  <div class="col"><img id="matrix"></div>
  <div class="col"><img id="graph"></div>
</div>
<h3>Links over time</h3>
<img src="links_over_time.png" style="max-width: 800px;">
<script>
  const windows = __WINDOWS__;
  const slider = document.getElementById("slider");
  const info = document.getElementById("info");
  let timer = null;

  slider.max = windows.length - 1;

  function show(index) {
    const w = windows[index];
    slider.value = index;
    info.textContent = "Window " + (index + 1) + " of " + windows.length + " | ending " + w.date + " | " + w.links + " links";
    document.getElementById("matrix").src = w.matrix;
    document.getElementById("graph").src = w.graph;
  }
  function move(step) {
    show((Number(slider.value) + step + windows.length) % windows.length);
  }
  slider.oninput = function () { show(Number(slider.value)); };
  document.getElementById("previous").onclick = function () { move(-1); };
  document.getElementById("next").onclick = function () { move(1); };
  document.getElementById("play").onclick = function () {
    if (timer) { clearInterval(timer); timer = null; this.textContent = "Play"; }
    else { timer = setInterval(function () { move(1); }, 400); this.textContent = "Pause"; }
  };
  document.onkeydown = function (event) {
    if (event.key === "ArrowLeft") { move(-1); }
    if (event.key === "ArrowRight") { move(1); }
  };
  show(0);
</script>
</body>
</html>
"""

pages = [{"date": f"{window_ends[p]:%d %b %Y}",
          "links": int(links[p]),
          "matrix": f"../correlation_matrices/matrix_{window_ends[p]:%Y-%m-%d}.png",
          "graph": f"correlation_graphs/graph_{window_ends[p]:%Y-%m-%d}.jpg"} for p in image_positions]

viewer_file = run_folder / "viewer.html"
viewer_file.write_text(VIEWER_PAGE.replace("__WINDOWS__", json.dumps(pages)), encoding="utf-8")

# %%
# Step 12: Latest Results for GitHub

# The newest graph, matrix and links chart are copied to outputs/latest/ with fixed names. The README shows these files, and
# Git keeps this small folder (the rest of outputs/ is ignored), so a normal commit and push updates the pictures on GitHub.

latest_folder = OUTPUT_DIR / "latest"
latest_folder.mkdir(exist_ok=True)
last_date = f"{window_ends[image_positions[-1]]:%Y-%m-%d}"
shutil.copy(graph_folder / f"graph_{last_date}.jpg", latest_folder / "graph_last.jpg")
shutil.copy(matrix_folder / f"matrix_{last_date}.png", latest_folder / "matrix_last.png")
shutil.copy(run_folder / "links_over_time.png", latest_folder / "links_over_time.png")

print(f"\nAll done. {len(image_positions)} matrix images and {len(image_positions)} graph images were saved.")
print(f"Everything is in: {OUTPUT_DIR}")
print(f"Viewer page (browse every window): {viewer_file}")
if OPEN_VIEWER:
    webbrowser.open(viewer_file.resolve().as_uri())

# Hundreds of graphs cannot be read one by one in a folder, so a small viewer page is written. It opens in the web browser and
# shows the correlation matrix and the correlation graph of one window side by side, with a slider, previous and next
# buttons, and a play button that runs through all windows like a film, so the changes from day to day can be followed.
# The chart of links over time sits below it. For a model such as a graph attention network, no single graph is chosen: each
# date uses the graph of the window that ends on that date, taken from the saved adjacency matrices.

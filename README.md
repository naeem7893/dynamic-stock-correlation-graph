# Dynamic Stock Correlation Graph

From daily stock returns to rolling correlation matrices, adjacency matrices and dynamic correlation graphs, for any companies and any time span. The code runs on any stock data you give it and asks for the data file when it starts.

## Results

The pictures below are replaced by the newest run each time the code finishes.

![Correlation graph of the last window](outputs/latest/graph_last.jpg)

![Correlation matrix of the last window](outputs/latest/matrix_last.png)

![Number of links over time](outputs/latest/links_over_time.png)

## What it does

```
Prices -> Daily returns -> Rolling window -> Correlation matrices -> Threshold -> Adjacency matrices -> Dynamic correlation graphs
```

1. Daily returns: `r(i,t) = (C(i,t) - C(i,t-1)) / C(i,t-1)` for every stock.
2. Rolling window: a window of `W` days (the code asks for it) moves through the whole history one day at a time:
   days 1 to W, then days 2 to W+1, then days 3 to W+2, and so on.
3. Correlation matrices: one for every window position (Pearson correlation of every pair of stocks inside the window).
4. Threshold and adjacency matrices: the code asks for the threshold. For every window,
   `A(i,j) = C(i,j)` if `|C(i,j)| >= threshold`, otherwise 0.
5. Dynamic correlation graphs: one graph for every window. Stocks are nodes, non-zero entries are links
   (green = move together, red = move opposite). Because the graph is rebuilt for every window, it changes with the market.

The number of windows is the number of returns minus the window length plus one. For 1,236 daily returns and a 90-day
window that is 1,147 correlation matrices, 1,147 adjacency matrices and 1,147 graphs.

It works for any number of companies and any length of history.

## With so many graphs, which one goes to a graph model?

None is chosen by hand. A graph neural network works on one date at a time: for the date `t` it takes the graph of the
window that ends on `t` (and the node features of the same window), so each date uses its own graph. The graph of a date
may only use data up to that date. All adjacency matrices are saved in one file for exactly this purpose.
To look at the graphs as a person, use the viewer page (below) and the links-over-time chart.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS / Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

## Data

Market data is usually licensed, so it is not part of this repository. Keep your data file outside the repository (or inside a `data/` folder, which Git ignores).

## How to run (VS Code)

1. Install Python 3.10+ and VS Code with the Python extension (the Jupyter extension adds "Run Cell" buttons).
2. Open the repository folder in VS Code and install the requirements (see Setup below).
3. Open `dynamic_correlation_graph.py` and run it (Run Python File, or run the cells one by one).
4. The code asks three things:
   - the price file (a file window opens),
   - the rolling window in days (Enter = 90),
   - the threshold (Enter = 0.30); a small table shows how many links each threshold keeps before you answer.
5. It then draws every matrix and every graph and opens the viewer page in your web browser.

Time: for 82 stocks and 1,147 windows the drawing takes about 18 minutes. The code prints the time left. For very long data,
set `IMAGE_EVERY` (for example 5) to draw every 5th image; the matrices themselves are always calculated for every window.

## Your data file

CSV or Excel. Only the date and the closing price of each stock are needed; open, high, low and volume are ignored.
Three layouts are understood:

| Layout | Example columns |
|---|---|
| One long table | `date, ticker, close` (one row per stock per date) |
| One sheet (or file) per company | `date, close` on each sheet; the sheet name is the company |
| One wide table | `date, ABL, MCB, HBL, ...` (one price column per company) |

Column names such as `symbol`, `company`, `Close Price` and `Date` are recognised automatically.

## Settings (top of the file)

| Setting | Meaning |
|---|---|
| `WINDOW` | `None` = ask while running, or a number such as 90 |
| `THRESHOLD` | `None` = ask while running, or a number such as 0.30 |
| `STEP` | Days the window moves each time (1 = every day) |
| `IMAGE_EVERY` | Draw an image for every n-th window (1 = every window) |
| `MAX_LINKS_DRAWN` | `None` = every link above the threshold is drawn, or a number to draw only the strongest links |
| `DAY_FIRST` | `True` if the dates in the file are written dd/mm/yyyy |
| `GROUP_SIMILAR_STOCKS` | Heatmaps: place stocks that move together next to each other |
| `OPEN_VIEWER` | Open the viewer page in the browser at the end |

## Output (`outputs/`, created while the code runs)

```
outputs/
└── window_90/
    ├── correlation_matrices.npz            every correlation matrix, in one file
    ├── correlation_matrices/               one heatmap image per window
    └── threshold_0.30/
        ├── adjacency_matrices.npz          every adjacency matrix, in one file
        ├── rolling_summary.csv             per window: links, average correlation, most connected stock
        ├── links_over_time.png             how the graph changes through time
        ├── correlation_graphs/             one graph image per window
        └── viewer.html                     browse every window: slider, play button, arrow keys
```

A different window or threshold creates its own folder, so earlier results are never overwritten.

To read the saved matrices in Python:

```python
import numpy as np

data = np.load("outputs/window_90/threshold_0.30/adjacency_matrices.npz")
adjacency = data["adjacency"]        # shape: (windows, stocks, stocks)
stocks = data["stocks"]
window_ends = data["window_ends"]    # the last day of each window
```

## Choosing the threshold

The threshold is chosen by experiment. At 0.30 an average window usually keeps about a third of all stock pairs,
and in calm periods the graph is easy to read, but when the whole market moves together it becomes very dense, because most
pairs are then linked. A higher threshold (0.40 to 0.60) keeps fewer, stronger links and gives a clearer picture. Run the code
again with another value; each value gets its own folder.

## Checks built in

- Rows with unreadable dates or prices, non-positive prices and duplicates are removed.
- Date check: if the dates of a year were stored month-first (`03/04` read as 3 April instead of 4 March), the weekend
  dates give it away, and that year is repaired automatically.
- Fewer than 3 stocks or fewer than 20 daily returns stop the code with a clear message.

## For GitHub

The `outputs` folder is large and is ignored by Git, except for `outputs/latest/`. At the end of every run the code copies the
newest graph, matrix and links chart into `outputs/latest/`; after a commit and push, the pictures at the top of this README
show the newest results.

## Limitations

- Correlation measures linear co-movement only.
- A window needs enough days: correlations from short windows are noisy.
- Descriptive analysis only, not a forecast and not investment advice.

Educational use only. Not investment advice.

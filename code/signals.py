"""Smooth-winners signal: month-end scores and Grinold-Kahn alphas.

Data-source agnostic: takes a daily panel with columns
    barrid, date, price, return, specific_risk, predicted_beta
where `return` and `specific_risk` are DECIMALS (0.012 = 1.2%).

Signal (same as the competition strategy):
    For each stock and each of the last LOOKBACK calendar months, take the cumulative
    log-return path within the month and the straight line (chord) from the month's
    first to last close. Area = absolute area between them (x unit = 1 trading day;
    crossing segments split into two triangles). AREA6 = sum over the months.
    NA = AREA6 / |6-month log return|   (low = smooth / continuous, high = jumpy)

Raw signals S (one per stock per month-end), oriented so higher = higher expected return:
    smooth_winner   A: 1 if in the smoothest BUCKET and in the top WINNER share of
                       those by 6-month return, else 0  (the competition strategy)
    smooth_mom      B: 6-month momentum z-score within the smoothest BUCKET, 0 elsewhere
    interaction     C: pct_rank(6-month return) x (1 - pct_rank(NA))
    mom6            baseline: 6-month log return

Alpha (Grinold-Kahn, manual eq. 4.3.9):  alpha = IC * sigma * Z,  Z = clipped cross-sectional z-score.
    "specific" sigma = each stock's Barra specific risk (the fund's sf-quant convention)
    "common"   sigma = one common number for all stocks, so alpha is proportional to Z
             (the manual's derivation; scale does not matter at a fixed tracking error)
"""

from __future__ import annotations

import polars as pl

LOOKBACK = 6          # formation window, calendar months
BUCKET = 0.20         # smoothest share of the universe
WINNER = 0.20         # top share by 6-month return within the smooth bucket
MAX_SPAN_DAYS = 160   # first-to-last month of the window (6 months ~ 150 days)
IC = 0.05             # fund convention; any positive constant gives the same portfolio
Z_CLIP = 3.0          # winsorize standardized scores at +/- 3

SIGNALS = ["smooth_winner", "smooth_mom", "interaction", "mom6"]


def monthly_chord_table(daily: pl.DataFrame) -> pl.DataFrame:
    """One row per stock-month: chord area, day count, monthly return, month-end fields."""
    f = (
        daily.sort("barrid", "date")
        .with_columns(
            pl.col("return").log1p().cum_sum().over("barrid").alias("lp"),
            pl.col("date").dt.truncate("1mo").alias("month"),
        )
    )
    k = ["barrid", "month"]
    f = (
        f.with_columns(
            pl.len().over(k).alias("n"),
            pl.int_range(pl.len()).over(k).alias("i"),
            pl.col("lp").first().over(k).alias("s"),
            pl.col("lp").last().over(k).alias("e"),
        )
        .with_columns(
            (pl.col("lp") - (pl.col("s") + (pl.col("e") - pl.col("s")) * pl.col("i")
                             / (pl.col("n") - 1).clip(lower_bound=1))).alias("gap")
        )
        .with_columns(pl.col("gap").shift(-1).over(k).alias("gap_next"))
    )
    a, b = pl.col("gap").abs(), pl.col("gap_next").abs()
    piece = (pl.when(pl.col("gap") * pl.col("gap_next") >= 0)
               .then((a + b) / 2)
               .otherwise((a * a + b * b) / (2 * (a + b))))
    return (
        f.with_columns(piece.alias("piece"))
        .group_by(k)
        .agg(
            pl.col("piece").sum().alias("area_m"),
            pl.len().cast(pl.Int64).alias("n"),
            ((pl.col("return") + 1).product() - 1).alias("ret_m"),
            pl.col("date").last().alias("last_date"),
            pl.col("price").last().alias("price"),
            pl.col("specific_risk").last(),
            pl.col("predicted_beta").last(),
        )
        .sort("barrid", "month")
    )


def month_end_signals(daily: pl.DataFrame, price_filter: float | None = 5.0) -> pl.DataFrame:
    """Month-end raw signals plus next-month return (for IC checks only, never for trading)."""
    m = monthly_chord_table(daily)
    L = LOOKBACK
    lr = (pl.col("ret_m") + 1).log()
    m = m.with_columns(
        pl.col("area_m").rolling_sum(L).over("barrid").alias("area6"),
        lr.rolling_sum(L).over("barrid").alias("pret"),
        pl.col("n").rolling_min(L).over("barrid").alias("min_n"),
        (pl.col("month") - pl.col("month").shift(L - 1).over("barrid")).dt.total_days().alias("span"),
        pl.col("ret_m").shift(-1).over("barrid").alias("next_ret"),          # evaluation only
    )

    # the last trading day of each month in the data = rebalance date
    ends = daily.group_by(pl.col("date").dt.truncate("1mo").alias("month")).agg(pl.col("date").max().alias("date"))
    s = (
        m.join(ends, on="month")
        .filter(pl.col("last_date") == pl.col("date"))                     # traded on the rebalance date
        .filter(
            (pl.col("min_n") >= 2), (pl.col("span") <= MAX_SPAN_DAYS),
            pl.col("specific_risk").is_not_null() & (pl.col("specific_risk") > 0),
            pl.col("predicted_beta").is_not_null(),
        )
        .with_columns((pl.col("area6") / pl.col("pret").abs()).alias("NA"))
        .filter(pl.col("NA").is_finite())
    )
    if price_filter is not None:
        s = s.filter(pl.col("price") > price_filter)

    pct = lambda c, over="date": (pl.col(c).rank("average").over(over) - 1) / (pl.len().over(over) - 1).clip(lower_bound=1)
    s = s.with_columns(pct("NA").alias("na_pct"), pct("pret").alias("ret_pct")).with_columns(
        (pl.col("na_pct") <= BUCKET).alias("smooth")
    )
    s = s.with_columns(
        pl.when(pl.col("smooth")).then(pl.col("pret").rank("ordinal", descending=True).over("date", "smooth"))
        .alias("rank_in_smooth"),
        pl.col("smooth").sum().over("date").alias("n_smooth"),
    )
    z_in = lambda c, over: ((pl.col(c) - pl.col(c).mean()) / pl.col(c).std()).over(over)
    return s.with_columns(
        (pl.col("smooth") & (pl.col("rank_in_smooth") <= (pl.col("n_smooth") * WINNER).floor().clip(lower_bound=1)))
        .cast(pl.Float64).alias("smooth_winner"),
        pl.when(pl.col("smooth")).then(z_in("pret", ["date", "smooth"])).otherwise(0.0).alias("smooth_mom"),
        (pl.col("ret_pct") * (1 - pl.col("na_pct"))).alias("interaction"),
        pl.col("pret").alias("mom6"),
    )


def to_alpha(sig: pl.DataFrame, signal: str, sigma: str = "specific") -> pl.DataFrame:
    """Grinold-Kahn alpha from one raw signal: alpha = IC * sigma * Z."""
    z = ((pl.col(signal) - pl.col(signal).mean()) / pl.col(signal).std()).over("date").clip(-Z_CLIP, Z_CLIP)
    scale = pl.col("specific_risk") if sigma == "specific" else pl.lit(1.0)
    return (
        sig.with_columns(z.alias("z"))
        .with_columns((IC * pl.col("z") * scale).alias("alpha"))
        .filter(pl.col("alpha").is_finite())
        .select("date", "barrid", "alpha", "predicted_beta", "benchmark_weight")
        .sort("date", "barrid")
    )

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed" / "sarajevo_final_dataset.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed" / "eda_figures"

WEATHER_COLUMNS = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
]


def ensure_output_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_dataset(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    df["pm25"] = pd.to_numeric(df["pm25"], errors="coerce")

    for col in WEATHER_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["datetime", "pm25"]).sort_values("datetime").reset_index(drop=True)

    df["month_num"] = df["datetime"].dt.month
    df["month_name"] = pd.Categorical(
        df["datetime"].dt.strftime("%b"),
        categories=["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
        ordered=True,
    )
    df["hour"] = df["datetime"].dt.hour

    def season_from_month(month: int) -> str:
        if month in (12, 1, 2):
            return "Winter"
        if month in (3, 4, 5):
            return "Spring"
        if month in (6, 7, 8):
            return "Summer"
        return "Autumn"

    df["season"] = df["month_num"].apply(season_from_month)
    df["season"] = pd.Categorical(
        df["season"],
        categories=["Winter", "Spring", "Summer", "Autumn"],
        ordered=True,
    )

    return df


def save_plot(output_path: Path) -> None:
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_pm25_timeseries(df: pd.DataFrame, output_dir: Path) -> None:
    ts_df = df[["datetime", "pm25"]].copy().set_index("datetime")

    full_index = pd.date_range(
        start=ts_df.index.min(),
        end=ts_df.index.max(),
        freq="h",
    )
    ts_df = ts_df.reindex(full_index)
    ts_df.index.name = "datetime"

    plt.figure(figsize=(12, 5))
    plt.plot(ts_df.index, ts_df["pm25"], linewidth=0.8)

    ax = plt.gca()
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.xticks(rotation=45)

    plt.title("Time Series of PM2.5 Values in Sarajevo")
    plt.xlabel("Datetime")
    plt.ylabel("PM2.5 Concentration (µg/m³)")
    save_plot(output_dir / "figure_3_1_pm25_timeseries.png")


def plot_pm25_histogram(df: pd.DataFrame, output_dir: Path) -> None:
    plt.figure(figsize=(8, 5))
    plt.hist(df["pm25"].dropna(), bins=40, edgecolor="black")
    plt.title("Distribution of PM2.5 Values")
    plt.xlabel("PM2.5 Concentration (µg/m³)")
    plt.ylabel("Frequency")
    save_plot(output_dir / "figure_3_2_pm25_histogram.png")


def plot_pm25_boxplot(df: pd.DataFrame, output_dir: Path) -> None:
    plt.figure(figsize=(6, 5))
    plt.boxplot(df["pm25"].dropna(), vert=True)
    plt.title("Boxplot of PM2.5 Values")
    plt.ylabel("PM2.5 Concentration (µg/m³)")
    save_plot(output_dir / "figure_3_3_pm25_boxplot.png")


def plot_correlation_heatmap(df: pd.DataFrame, output_dir: Path) -> None:
    corr_cols = ["pm25"] + [col for col in WEATHER_COLUMNS if col in df.columns]
    corr = df[corr_cols].dropna().corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(corr.values)

    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)
    ax.set_title("Correlation Heatmap of PM2.5 and Meteorological Variables")

    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)

    fig.colorbar(im, ax=ax)
    save_plot(output_dir / "figure_3_4_correlation_heatmap.png")


def plot_monthly_average_pm25(df: pd.DataFrame, output_dir: Path) -> None:
    monthly_avg = (
        df.groupby("month_name", observed=False)["pm25"]
        .mean()
        .reindex(["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                  "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    )

    plt.figure(figsize=(10, 5))
    plt.bar(monthly_avg.index.astype(str), monthly_avg.values)
    plt.title("Average PM2.5 by Month")
    plt.xlabel("Month")
    plt.ylabel("Average PM2.5 (µg/m³)")
    save_plot(output_dir / "figure_3_5_monthly_average_pm25.png")


def plot_hourly_average_pm25(df: pd.DataFrame, output_dir: Path) -> None:
    hourly_avg = df.groupby("hour")["pm25"].mean().reindex(range(24))

    plt.figure(figsize=(10, 5))
    plt.plot(hourly_avg.index, hourly_avg.values, marker="o", linewidth=1.5)
    plt.xticks(range(24))
    plt.title("Average PM2.5 by Hour of Day")
    plt.xlabel("Hour")
    plt.ylabel("Average PM2.5 (µg/m³)")
    save_plot(output_dir / "figure_3_6_hourly_average_pm25.png")


def plot_seasonal_comparison(df: pd.DataFrame, output_dir: Path) -> None:
    season_order = ["Winter", "Spring", "Summer", "Autumn"]
    grouped = [df.loc[df["season"] == season, "pm25"].dropna() for season in season_order]

    plt.figure(figsize=(8, 5))
    plt.boxplot(grouped, tick_labels=season_order, vert=True)
    plt.title("Seasonal Comparison of PM2.5 Values")
    plt.xlabel("Season")
    plt.ylabel("PM2.5 Concentration (µg/m³)")
    save_plot(output_dir / "figure_3_7_seasonal_comparison.png")


def _sample_for_scatter(df: pd.DataFrame, x_col: str, y_col: str, max_points: int = 10000) -> pd.DataFrame:
    scatter_df = df[[x_col, y_col]].dropna().copy()
    if len(scatter_df) > max_points:
        scatter_df = scatter_df.sample(n=max_points, random_state=42)
    return scatter_df


def plot_pm25_vs_temperature(df: pd.DataFrame, output_dir: Path) -> None:
    if "temperature_2m" not in df.columns:
        return

    scatter_df = _sample_for_scatter(df, "temperature_2m", "pm25")

    plt.figure(figsize=(8, 5))
    plt.scatter(scatter_df["temperature_2m"], scatter_df["pm25"], alpha=0.25, s=10)
    plt.title("PM2.5 vs Temperature")
    plt.xlabel("Temperature at 2m (°C)")
    plt.ylabel("PM2.5 Concentration (µg/m³)")
    save_plot(output_dir / "figure_3_8_pm25_vs_temperature.png")


def plot_pm25_vs_wind_speed(df: pd.DataFrame, output_dir: Path) -> None:
    if "wind_speed_10m" not in df.columns:
        return

    scatter_df = _sample_for_scatter(df, "wind_speed_10m", "pm25")

    plt.figure(figsize=(8, 5))
    plt.scatter(scatter_df["wind_speed_10m"], scatter_df["pm25"], alpha=0.25, s=10)
    plt.title("PM2.5 vs Wind Speed")
    plt.xlabel("Wind Speed at 10m")
    plt.ylabel("PM2.5 Concentration (µg/m³)")
    save_plot(output_dir / "figure_3_9_pm25_vs_wind_speed.png")


def main() -> None:
    ensure_output_dir(OUTPUT_DIR)
    df = load_dataset(PROCESSED_DATA_PATH)

    plot_pm25_timeseries(df, OUTPUT_DIR)
    plot_pm25_histogram(df, OUTPUT_DIR)
    plot_pm25_boxplot(df, OUTPUT_DIR)
    plot_correlation_heatmap(df, OUTPUT_DIR)
    plot_monthly_average_pm25(df, OUTPUT_DIR)
    plot_hourly_average_pm25(df, OUTPUT_DIR)
    plot_seasonal_comparison(df, OUTPUT_DIR)
    plot_pm25_vs_temperature(df, OUTPUT_DIR)
    plot_pm25_vs_wind_speed(df, OUTPUT_DIR)

    print("EDA figures generated successfully.")
    print(f"Saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
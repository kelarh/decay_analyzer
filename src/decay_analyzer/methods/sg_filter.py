"""Savitzky-Golay smoothing for delta-a time series."""

import os

import numpy as np
import pandas as pd


def _validate_delta_df(df: pd.DataFrame) -> pd.DataFrame:
    required = ["t_hour", "delta_a_m"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"输入数据缺少必要列: {missing}")

    out = df.copy()
    out["t_hour"] = out["t_hour"].astype(float)
    out["delta_a_m"] = out["delta_a_m"].astype(float)
    return out


def _load_delta_df(delta_input) -> pd.DataFrame:
    if isinstance(delta_input, pd.DataFrame):
        return _validate_delta_df(delta_input)
    df = pd.read_csv(str(delta_input))
    return _validate_delta_df(df)


def _safe_window_length(n: int, window_length: int, polyorder: int) -> int:
    if n <= polyorder + 1:
        return n
    w = int(window_length)
    if w < polyorder + 2:
        w = polyorder + 2
    if w % 2 == 0:
        w += 1
    if w > n:
        w = n if n % 2 == 1 else n - 1
    return max(w, polyorder + 2)


def _savgol_local_fit(y: np.ndarray, window_length: int, polyorder: int) -> np.ndarray:
    n = len(y)
    if n == 0:
        return y.copy()

    w = _safe_window_length(n, window_length, polyorder)
    if n < polyorder + 2 or w < polyorder + 2:
        return y.copy()

    half = w // 2
    out = np.zeros_like(y, dtype=float)

    for i in range(n):
        start = max(0, i - half)
        end = min(n, i + half + 1)
        yy = y[start:end]
        xx = np.arange(start, end, dtype=float) - float(i)

        # 边缘点窗口不足时，自动降阶保证稳健。
        local_order = min(polyorder, max(1, len(xx) - 1))
        coeff = np.polyfit(xx, yy, local_order)
        out[i] = np.polyval(coeff, 0.0)

    return out


def run_sg_filter_analysis(
    delta_input,
    outdir: str | None = None,
    window_length: int = 180,
    polyorder: int = 1,
    make_plot: bool = True,
):
    """对 Δa 序列执行 SG 滤波。

    输入：
      delta_input: DataFrame 或 CSV 路径，必须包含 [t_hour, delta_a_m]
      outdir: 可选输出目录
      window_length: SG 窗长（奇数）
      polyorder: 多项式阶数
      make_plot: 是否输出图像

    输出：
      dict，核心字段：
        - delta_a_df: 包含原始/滤波/残差三列
        - csv/png: 可选输出文件路径
    """
    df = _load_delta_df(delta_input)
    y = df["delta_a_m"].to_numpy(dtype=float)
    y_sg = _savgol_local_fit(y, window_length=window_length, polyorder=polyorder)
    y_res = y - y_sg

    result_df = pd.DataFrame(
        {
            "t_hour": df["t_hour"].to_numpy(dtype=float),
            "method": "sg_filter",
            "delta_a_m": y,
            "delta_a_sg_m": y_sg,
            "delta_a_residual_m": y_res,
        }
    )

    out_csv = None
    out_png = None
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        out_csv = os.path.abspath(os.path.join(outdir, "sg_filter.csv"))
        result_df.to_csv(out_csv, index=False)

        if make_plot:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            out_png = os.path.abspath(os.path.join(outdir, "sg_filter.png"))
            fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
            axes[0].plot(result_df["t_hour"], result_df["delta_a_m"], label="raw Δa", color="#1f77b4", linewidth=1.4)
            axes[0].plot(result_df["t_hour"], result_df["delta_a_sg_m"], label="SG Δa", color="#2ca02c", linewidth=1.8)
            axes[0].set_ylabel("Δa (m)")
            axes[0].grid(True, alpha=0.3)
            axes[0].legend(loc="best")

            axes[1].plot(result_df["t_hour"], result_df["delta_a_residual_m"], color="#d62728", linewidth=1.2)
            axes[1].set_xlabel("Time (hours)")
            axes[1].set_ylabel("Residual (m)")
            axes[1].grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig(out_png, dpi=200)
            plt.close(fig)

    return {
        "points": len(result_df),
        "window_length": int(_safe_window_length(len(result_df), window_length, polyorder)),
        "polyorder": int(polyorder),
        "delta_a_df": result_df,
        "csv": out_csv,
        "png": out_png,
    }


def run_sg_filter_only(
    delta_input,
    window_length: int = 90,
    polyorder: int = 1,
    out_csv: str | None = None,
) -> pd.DataFrame:
    """仅输出 SG 滤波结果。

    输入：
      delta_input: DataFrame 或 CSV 路径，必须包含 [t_hour, delta_a_m]
      window_length: SG 窗长（奇数）
      polyorder: 多项式阶数
      out_csv: 可选输出 CSV 路径

    输出：
      DataFrame，仅包含 [t_hour, delta_a_sg_m]
    """
    df = _load_delta_df(delta_input)
    y = df["delta_a_m"].to_numpy(dtype=float)
    y_sg = _savgol_local_fit(y, window_length=window_length, polyorder=polyorder)

    out_df = pd.DataFrame(
        {
            "t_hour": df["t_hour"].to_numpy(dtype=float),
            "delta_a_sg_m": y_sg,
        }
    )

    if out_csv:
        out_dir = os.path.dirname(out_csv)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        out_df.to_csv(out_csv, index=False)

    return out_df


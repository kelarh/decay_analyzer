"""Unified plotting for decay methods."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False


def plot_delta_a(result_df, method_name: str, out_png: str, residual_col: str | None = None) -> str:
    """Plot a unified Δa curve, with optional residual subplot."""
    if out_png is None:
        raise ValueError("out_png 不能为空")
    if "t_hour" not in result_df.columns or "delta_a_m" not in result_df.columns:
        raise ValueError("result_df 必须包含 t_hour 和 delta_a_m 列")

    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if residual_col and residual_col in result_df.columns:
        fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
        axes[0].plot(result_df["t_hour"], result_df["delta_a_m"], linewidth=2.0, color="#1f77b4")
        axes[0].set_ylabel("Δa (m)")
        axes[0].set_title(f"{method_name.upper()} 方法：半长轴衰减")
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(result_df["t_hour"], result_df[residual_col], linewidth=1.4, color="#d62728")
        axes[1].set_xlabel("时间 (小时)")
        axes[1].set_ylabel("Residual (m)")
        axes[1].grid(True, alpha=0.3)
    else:
        fig, ax = plt.subplots(1, 1, figsize=(11, 6.5))
        ax.plot(result_df["t_hour"], result_df["delta_a_m"], linewidth=2.2, color="#1f77b4")
        ax.set_xlabel("时间 (小时)")
        ax.set_ylabel("Δa (m)")
        ax.set_title(f"{method_name.upper()} 方法：半长轴衰减")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    return str(out_path.resolve())


"""Plot helper for Dst/Kp/F10.7 outputs."""

import matplotlib.pyplot as plt


def plot_dst_kp_f107(df, out_png: str) -> str:
    """绘制 Dst、Kp、F10.7 三联图。"""
    x = df["t_hour"].to_numpy(dtype=float)

    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)

    axes[0].plot(x, df["dst_nT"].to_numpy(dtype=float), color="#d62728", linewidth=1.3)
    axes[0].set_ylabel("Dst (nT)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x, df["kp"].to_numpy(dtype=float), color="#1f77b4", linewidth=1.3)
    axes[1].set_ylabel("Kp")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(x, df["f107"].to_numpy(dtype=float), color="#2ca02c", linewidth=1.3)
    axes[2].set_ylabel("F10.7")
    axes[2].set_xlabel("Time since start (hours)")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close(fig)
    return out_png


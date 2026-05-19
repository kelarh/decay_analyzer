"""Dst/Kp/F10.7 extraction core.

method 层负责数据读取、时间对齐、CSV 输出；
图像绘制由 tools.viz.dstkp_plot 负责。
"""

import os
from pathlib import Path

import pandas as pd
import spaceweather as sw

from ..data.params_config import DstKpF107Config, RunParams


def output_path(cfg: DstKpF107Config, suffix: str) -> str:
    """构建标准输出路径并确保目录存在。"""
    os.makedirs(cfg.run_params.outdir, exist_ok=True)
    return os.path.join(cfg.run_params.outdir, f"dst_kp_f107{suffix}")


def load_track_times(csv_path: str, hours: float) -> pd.DataFrame:
    """读取轨道时序并裁剪到指定时长。"""
    df = pd.read_csv(csv_path)
    if "t_utc" not in df.columns:
        raise ValueError(f"输入 CSV 缺少 t_utc 列: {csv_path}")

    t = pd.to_datetime(df["t_utc"], errors="raise")
    t0 = t.iloc[0]
    t_hour = (t - t0).dt.total_seconds() / 3600.0
    out = pd.DataFrame({"t_utc": t, "t_hour": t_hour})
    return out[out["t_hour"] <= float(hours)].reset_index(drop=True)


def load_omni_for_years(years) -> pd.DataFrame:
    """按年份加载 OMNI 小时数据并拼接。"""
    frames = []
    for year in sorted(set(int(y) for y in years)):
        try:
            yearly = sw.omnie_hourly(year)
        except Exception:
            # 首次缺缓存时主动拉取，行为保持与原脚本一致。
            sw.cache_omnie(year)
            yearly = sw.omnie_hourly(year)
        frames.append(yearly[["Kp", "Dst", "f107_adj"]])

    omni = pd.concat(frames).sort_index()
    omni = omni[~omni.index.duplicated(keep="last")]
    return omni


def map_space_weather(track_df: pd.DataFrame, omni_df: pd.DataFrame) -> pd.DataFrame:
    """将轨道时刻按小时对齐到 OMNI，并映射 Dst/Kp/F10.7。"""
    key = track_df["t_utc"].dt.floor("h")
    mapped = omni_df.reindex(key)

    out = track_df.copy()
    out["kp"] = mapped["Kp"].to_numpy(dtype=float)
    out["dst_nT"] = mapped["Dst"].to_numpy(dtype=float)
    out["f107"] = mapped["f107_adj"].to_numpy(dtype=float)
    return out


def save_csv(cfg: DstKpF107Config, df: pd.DataFrame) -> str:
    """保存标准化时间格式的输出 CSV。"""
    out_csv = output_path(cfg, ".csv")
    dump = df.copy()
    dump["t_utc"] = dump["t_utc"].dt.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3]
    dump.to_csv(out_csv, index=False, encoding="utf-8")
    return out_csv


def run_dst_kp_f107_analysis(cfg: DstKpF107Config, make_plot: bool = True):
    """执行 Dst/Kp/F10.7 主流程并输出结果。"""
    track_df = load_track_times(cfg.run_params.csv, cfg.run_params.hours)
    years = track_df["t_utc"].dt.year.unique().tolist()
    omni_df = load_omni_for_years(years)
    out_df = map_space_weather(track_df, omni_df)
    out_csv = save_csv(cfg, out_df)

    out_png = output_path(cfg, ".png")
    if make_plot:
        from ..viz.dstkp_plot import plot_dst_kp_f107

        plot_dst_kp_f107(df=out_df, out_png=out_png)

    return {
        "df": out_df,
        "csv": out_csv,
        "png": out_png,
        "missing_dst": int(out_df["dst_nT"].isna().sum()),
        "missing_kp": int(out_df["kp"].isna().sum()),
        "missing_f107": int(out_df["f107"].isna().sum()),
    }

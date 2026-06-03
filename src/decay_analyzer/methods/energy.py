"""Energy method (calculation-only core + optional external plotting hook).

该模块只保留能量法主计算链路，绘图委托给 tools.viz.energy_plot。
这样后续迁移时，method 层可以稳定提供可复用的计算接口。
"""

import time
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..data.sp3_gcrf import load_gcrs_data
from ..data.params_config import EnergyMethodConfig
from .gauss import (
    JB2008_DTC_PATTERN,
    JB2008_SOLFSMY_PATTERN,
    build_jb2008_atmosphere,
    compute_drag_acceleration_inertial,
    cumulative_integral_trapz,
    rv_to_semimajor_axis,
)
from org.orekit.frames import FramesFactory

PROGRESS_BAR_WIDTH = 30
PROGRESS_UPDATES = 50


def run_energy_method_analysis(
    cfg: EnergyMethodConfig,
    gcrs_input=None,
    make_plot: bool = True,
    show_progress: bool = True,
):
    """执行能量法主流程并输出 CSV。

    计算逻辑保持与原 main/energy_method.py 一致：
      1) 按时序读取观测轨道
      2) 用 JB2008 计算瞬时密度和阻力加速度
      3) 根据 da/dt = (2a^2/mu) * v·a_drag 求半长轴变化率
      4) 对 da/dt 进行梯形积分得到 Delta a

    输入：
      cfg: 参数配置（来自 data.params_config）
      gcrs_input: 可选，GCRS CSV 路径或 GCRS DataFrame；为空时使用 cfg.run.csv
      make_plot: 是否绘图

    输出：
      dict，核心字段：
        - delta_a_df: DataFrame，至少包含 [t_hour, delta_a_m]
        - csv/png: 输出文件路径（若配置了 outdir）
    """
    observations = load_gcrs_data(
        gcrs_input if gcrs_input is not None else cfg.run.csv,
        hours=cfg.run.hours,
        as_orekit_pv=True,
    )
    if len(observations) < 10:
        raise ValueError("裁剪后观测点太少，请增大 --hours")

    atmosphere, body_frame = build_jb2008_atmosphere(
        fe=cfg.orbit.earth_flattening,
        gravity_degree=cfg.orbit.gravity_degree,
        gravity_order=cfg.orbit.gravity_order,
        solfsmy_pattern=JB2008_SOLFSMY_PATTERN,
        dtc_pattern=JB2008_DTC_PATTERN,
    )

    start_date = observations[0][0]
    total = len(observations)
    start_time = time.perf_counter()
    update_every = max(1, total // PROGRESS_UPDATES)
    pbar = None
    if show_progress:
        pbar = tqdm(total=total, desc="energy", unit="step")
    mu = cfg.orbit.earth_mu
    frame = FramesFactory.getGCRF()
    cd_a_over_m = cfg.sat.bc

    t_sec = []
    t_hour = []
    a_m = []
    rho = []
    v_rel = []
    v_dot_drag = []
    da_dt = []

    for index, (date, pv) in enumerate(observations):
        pos = pv.getPosition()
        vel = pv.getVelocity()
        a_now = rv_to_semimajor_axis(pos.getNorm(), vel.getNorm(), mu)
        rho_now = atmosphere.getDensity(date, pos, frame)
        drag_acc, v_rel_now = compute_drag_acceleration_inertial(
            date,
            pos,
            vel,
            frame,
            body_frame,
            rho_now,
            cd_a_over_m,
            cfg.orbit.earth_angular_velocity,
        )

        power_per_mass = vel.dotProduct(drag_acc)
        da_dt_now = 2.0 * a_now * a_now * power_per_mass / mu

        dt = date.durationFrom(start_date)
        t_sec.append(dt)
        t_hour.append(dt / 3600.0)
        a_m.append(a_now)
        rho.append(rho_now)
        v_rel.append(v_rel_now)
        v_dot_drag.append(power_per_mass)
        da_dt.append(da_dt_now)

        if show_progress:
            pbar.update(1)
        else:
            if (index + 1) % update_every == 0 or (index + 1) == total:
                elapsed = time.perf_counter() - start_time
                avg = elapsed / (index + 1)
                eta = avg * (total - index - 1)
                filled = int(PROGRESS_BAR_WIDTH * (index + 1) / total)
                bar = "#" * filled + "-" * (PROGRESS_BAR_WIDTH - filled)
                print(
                    f"\r[{bar}] {index + 1}/{total} elapsed {elapsed:.1f}s eta {eta:.1f}s",
                    end="",
                    flush=True,
                )

    if pbar is not None:
        pbar.close()
    else:
        print()
    run_elapsed = time.perf_counter() - start_time

    t_sec = np.array(t_sec, dtype=float)
    t_hour = np.array(t_hour, dtype=float)
    a_m = np.array(a_m, dtype=float)
    rho = np.array(rho, dtype=float)
    v_rel = np.array(v_rel, dtype=float)
    v_dot_drag = np.array(v_dot_drag, dtype=float)
    da_dt = np.array(da_dt, dtype=float)
    delta_a = cumulative_integral_trapz(t_sec, da_dt)

    result_df = pd.DataFrame(
        {
            "t_hour": t_hour,
            "method": "energy",
            "a_m": a_m,
            "rho_kg_m3": rho,
            "v_rel_m_s": v_rel,
            "v_dot_a_drag_m2_s3": v_dot_drag,
            "da_dt_m_s": da_dt,
            "delta_a_m": delta_a,
        }
    )

    out_csv = None
    out_png = None
    if cfg.run.outdir:
        os.makedirs(cfg.run.outdir, exist_ok=True)
        out_csv = os.path.abspath(os.path.join(cfg.run.outdir, "energy.csv"))
        result_df.to_csv(out_csv, index=False)
        out_png = os.path.abspath(os.path.join(cfg.run.outdir, "energy.png"))
    if make_plot:
        from ..viz.unified_plot import plot_delta_a
        plot_delta_a(result_df=result_df, method_name="energy", out_png=out_png)

    return {
        "points": len(observations),
        "delta_a_end": float(delta_a[-1]),
        "da_dt_initial": float(da_dt[0]),
        "delta_a_df": result_df,
        "csv": out_csv,
        "png": out_png,
        "run_elapsed_s": float(run_elapsed),
    }

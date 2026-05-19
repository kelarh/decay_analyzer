"""DSST mean-orbit extraction core.

优化点：
1. Orekit 数据初始化只做一次（线程安全）
2. DSST 上下文（frame/gravity/atmosphere/force models）按参数缓存复用
3. 批处理使用 numpy 预分配，减少 Python append 开销
4. 进度打印可关闭，避免大量 I/O 拖慢
5. 保持原有输出字段与主流程兼容
"""

from __future__ import annotations

import os
import threading
import time
from typing import Dict, Tuple, Any, List

import numpy as np
import pandas as pd
import orekit
from orekit.pyhelpers import setup_orekit_curdir

from java.util import ArrayList
from org.orekit.attitudes import FrameAlignedProvider
from org.orekit.bodies import CelestialBodyFactory, OneAxisEllipsoid
from org.orekit.forces.drag import IsotropicDrag
from org.orekit.forces.gravity.potential import GravityFieldFactory
from org.orekit.forces.radiation import IsotropicRadiationSingleCoefficient
from org.orekit.frames import FramesFactory
from org.orekit.orbits import CartesianOrbit
from org.orekit.propagation import SpacecraftState
from org.orekit.propagation.semianalytical.dsst import DSSTPropagator
from org.orekit.propagation.semianalytical.dsst.forces import (
    DSSTAtmosphericDrag,
    DSSTSolarRadiationPressure,
    DSSTTesseral,
    DSSTThirdBody,
    DSSTZonal,
)
from org.orekit.utils import IERSConventions

from ..data.sp3_gcrf import load_gcrs_data
from ..data.params_config import DecayExtractionConfig, resolve_orekit_data_path
from .gauss import JB2008_DTC_PATTERN, JB2008_SOLFSMY_PATTERN, build_jb2008_atmosphere


# -------------------- 全局状态 --------------------

vm = orekit.initVM()

PROGRESS_BAR_WIDTH = 30
PROGRESS_UPDATES = 50

_init_lock = threading.Lock()
_orekit_initialized = False
_orekit_data_path = None

_context_lock = threading.Lock()
_context_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}


# -------------------- 初始化与缓存 --------------------

def attach_vm():
    """确保当前线程可调用 JVM。"""
    try:
        vm.attachCurrentThread()
    except Exception:
        pass


def init_orekit():
    """初始化 Orekit 数据环境（仅首次执行）。"""
    global _orekit_initialized, _orekit_data_path
    if _orekit_initialized:
        return

    with _init_lock:
        if _orekit_initialized:
            return
        data_path = resolve_orekit_data_path()
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"未找到 Orekit 数据文件：{data_path}")
        setup_orekit_curdir(data_path)
        _orekit_data_path = data_path
        _orekit_initialized = True


def load_config() -> DecayExtractionConfig:
    """加载默认配置。"""
    return DecayExtractionConfig()


def load_observations(cfg: DecayExtractionConfig, gcrs_input=None):
    """读取并按时长裁剪 SP3 观测。"""
    return load_gcrs_data(
        gcrs_input if gcrs_input is not None else cfg.csv_path,
        hours=cfg.hours,
        as_orekit_pv=True,
    )


def osc_state(date, pv, cfg: DecayExtractionConfig, frame):
    """构建单个历元密切轨道状态。"""
    osc_orbit = CartesianOrbit(pv, frame, date, float(cfg.earth_mu))
    return SpacecraftState(osc_orbit, float(cfg.mass))


def gravity_provider(degree: int = 6, order: int = 4):
    """构建地球重力场提供器（非归一化系数）。"""
    return GravityFieldFactory.getUnnormalizedProvider(int(degree), int(order))


def dsst_force_models(cfg: DecayExtractionConfig, gravity, atmosphere, itrf):
    """构建 DSST 力模型列表。"""
    mu = float(cfg.earth_mu)
    area = float(cfg.area)
    cd = float(cfg.cd)
    cr = float(cfg.cr)

    models = ArrayList()
    models.add(DSSTZonal(gravity))
    models.add(DSSTTesseral(itrf, cfg.physics_params.earth_angular_velocity, gravity))

    drag_sensitive = IsotropicDrag(area, cd)
    models.add(DSSTAtmosphericDrag(atmosphere, drag_sensitive, mu))

    sun = CelestialBodyFactory.getSun()
    moon = CelestialBodyFactory.getMoon()
    earth = OneAxisEllipsoid(gravity.getAe(), cfg.earth_flattening, itrf)
    srp_model = IsotropicRadiationSingleCoefficient(area, cr)
    models.add(DSSTSolarRadiationPressure(sun, earth, srp_model, mu))
    models.add(DSSTThirdBody(sun, mu))
    models.add(DSSTThirdBody(moon, mu))
    return models


def _context_key(cfg: DecayExtractionConfig, gravity_degree: int, gravity_order: int):
    """根据影响 DSST 力模型的参数构造缓存键。"""
    return (
        int(gravity_degree),
        int(gravity_order),
        float(cfg.earth_mu),
        float(cfg.earth_flattening),
        float(cfg.area),
        float(cfg.cd),
        float(cfg.cr),
        float(cfg.mass),
        float(cfg.physics_params.earth_angular_velocity),
    )


def get_dsst_context(cfg: DecayExtractionConfig, gravity_degree: int = 6, gravity_order: int = 4):
    """获取（或构建并缓存）DSST 计算上下文。"""
    key = _context_key(cfg, gravity_degree, gravity_order)
    ctx = _context_cache.get(key)
    if ctx is not None:
        return ctx

    with _context_lock:
        ctx = _context_cache.get(key)
        if ctx is not None:
            return ctx

        frame = FramesFactory.getGCRF()
        itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
        gravity = gravity_provider(gravity_degree, gravity_order)

        atmosphere, _body_frame = build_jb2008_atmosphere(
            fe=cfg.earth_flattening,
            gravity_degree=gravity_degree,
            gravity_order=gravity_order,
            solfsmy_pattern=JB2008_SOLFSMY_PATTERN,
            dtc_pattern=JB2008_DTC_PATTERN,
        )

        force_models = dsst_force_models(cfg, gravity, atmosphere, itrf)
        attitude_provider = FrameAlignedProvider.of(frame)

        ctx = {
            "frame": frame,
            "itrf": itrf,
            "gravity": gravity,
            "atmosphere": atmosphere,
            "force_models": force_models,
            "attitude_provider": attitude_provider,
        }
        _context_cache[key] = ctx
        return ctx


# -------------------- 计算核心 --------------------

def mean_state_from_osc(osc_state, force_models, attitude_provider):
    """单个历元转换，返回平均状态（computeMeanState）。"""
    return DSSTPropagator.computeMeanState(osc_state, attitude_provider, force_models)


def output_path(cfg: DecayExtractionConfig, suffix: str):
    """构建标准输出路径。"""
    os.makedirs(cfg.outdir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(__file__))[0]
    return os.path.join(cfg.outdir, f"{base_name}{suffix}")


def progress_line(current: int, total: int, start_time: float):
    """生成单行进度信息。"""
    elapsed = time.perf_counter() - start_time
    avg = elapsed / max(current, 1)
    eta = avg * max(total - current, 0)
    filled = int(PROGRESS_BAR_WIDTH * current / max(total, 1))
    bar = "#" * filled + "-" * (PROGRESS_BAR_WIDTH - filled)
    return f"\r[{bar}] {current}/{total} elapsed {elapsed:.1f}s eta {eta:.1f}s"


def batch_converter(
    observations,
    force_models,
    attitude_provider,
    frame,
    cfg: DecayExtractionConfig,
    show_progress: bool = True,
):
    """批处理密切轨道到平均轨道转换，输出 t_hour 与 a_mean。"""
    if not observations:
        return [], []

    total = len(observations)
    t_hour = np.empty(total, dtype=float)
    a_mean = np.empty(total, dtype=float)

    start_time = time.perf_counter()
    update_every = max(1, total // PROGRESS_UPDATES)
    t0 = observations[0][0]

    failed = 0
    valid = 0
    for index, (date, pv) in enumerate(observations):
        try:
            state = osc_state(date, pv, cfg, frame)
            mean_state = mean_state_from_osc(state, force_models, attitude_provider)
            mean_orbit = mean_state.getOrbit()

            t_hour[valid] = date.durationFrom(t0) / 3600.0
            a_mean[valid] = mean_orbit.getA()
            valid += 1
        except Exception as exc:
            failed += 1
            if failed <= 3:
                print(f"警告：第 {index} 个数据点转换失败：{exc}")

        if show_progress and ((index + 1) % update_every == 0 or (index + 1) == total):
            print(progress_line(index + 1, total, start_time), end="", flush=True)

    if show_progress:
        print()

    return t_hour[:valid].tolist(), a_mean[:valid].tolist()


def compute_linear_trend(t_hour, a_mean):
    """线性拟合 a(t)=a0+a_dot*t，返回 a0、a_dot、R^2。"""
    n = len(t_hour)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    if n == 1:
        return float(a_mean[0]), 0.0, float("nan")

    t = np.asarray(t_hour, dtype=float)
    a = np.asarray(a_mean, dtype=float)
    a_dot, a0 = np.polyfit(t, a, 1)

    fit = a0 + a_dot * t
    ss_res = float(np.sum((a - fit) ** 2))
    ss_tot = float(np.sum((a - np.mean(a)) ** 2))
    r_squared = float("nan") if ss_tot <= 0.0 else 1.0 - ss_res / ss_tot
    return float(a0), float(a_dot), r_squared


def detrend_a(t_hour, a_mean, a0, a_dot):
    """计算残差 a_residual(t)=a_mean(t)-(a0+a_dot*t)。"""
    t = np.asarray(t_hour, dtype=float)
    a = np.asarray(a_mean, dtype=float)
    return a - (a0 + a_dot * t)


def run_dsst_average_analysis(
    cfg: DecayExtractionConfig,
    gcrs_input=None,
    make_plot: bool = True,
    show_progress: bool = True,
    gravity_degree: int = 6,
    gravity_order: int = 4,
):
    """执行 DSST 平均轨道流程并输出结果。

    输入：
      cfg: 参数配置（来自 data.params_config）
      gcrs_input: 可选，GCRS CSV 路径或 GCRS DataFrame；为空时使用 cfg.csv_path
      make_plot: 是否绘图
      show_progress: 是否输出进度条
      gravity_degree/gravity_order: 重力场阶次（默认 6/4）

    输出：
      dict，核心字段：
        - delta_a_df: DataFrame，至少包含 [t_hour, delta_a_m]
        - csv/png: 输出文件路径（若配置了 outdir）
    """
    attach_vm()
    init_orekit()

    observations = load_observations(cfg, gcrs_input=gcrs_input)
    if not observations:
        raise ValueError("没有加载到有效数据点")

    ctx = get_dsst_context(cfg, gravity_degree=gravity_degree, gravity_order=gravity_order)
    frame = ctx["frame"]
    force_models = ctx["force_models"]
    attitude_provider = ctx["attitude_provider"]

    if show_progress:
        print(f"开始执行 DSST computeMeanState 平均轨道转换，共 {len(observations)} 个数据点")

    run_start = time.perf_counter()
    t_hour, a_mean = batch_converter(
        observations=observations,
        force_models=force_models,
        attitude_provider=attitude_provider,
        frame=frame,
        cfg=cfg,
        show_progress=show_progress,
    )
    run_elapsed = time.perf_counter() - run_start

    if not t_hour:
        raise RuntimeError("转换失败，未返回有效结果")

    a0, a_dot, r_squared = compute_linear_trend(t_hour, a_mean)
    a_residual = detrend_a(t_hour, a_mean, a0, a_dot)

    a_arr = np.asarray(a_mean, dtype=float)
    delta_a = a_arr - float(a_arr[0])

    result_df = pd.DataFrame(
        {
            "t_hour": np.asarray(t_hour, dtype=float),
            "method": "dsst",
            "a_m": a_arr,
            "delta_a_m": delta_a,
            "a_residual_m": np.asarray(a_residual, dtype=float),
        }
    )

    out_csv = None
    out_png = None
    if cfg.outdir:
        out_csv = output_path(cfg, ".csv")
        result_df.to_csv(out_csv, index=False)
        out_png = output_path(cfg, ".png")

    if make_plot:
        from ..viz.unified_plot import plot_delta_a

        plot_delta_a(
            result_df=result_df,
            method_name="dsst",
            out_png=out_png,
            residual_col="a_residual_m",
        )

    return {
        "points": len(t_hour),
        "a0_m": a0,
        "a_dot_m_per_h": a_dot,
        "r_squared": r_squared,
        "delta_a_df": result_df,
        "csv": out_csv,
        "png": out_png,
        "run_elapsed_s": float(run_elapsed),
    }
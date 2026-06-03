import time
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..data.params_config import GaussVariationalConfig, OrbitPhysicsParams
from ..data.sp3_gcrf import load_gcrs_data

from org.orekit.bodies import CelestialBodyFactory, OneAxisEllipsoid
from org.orekit.frames import FramesFactory
from org.orekit.forces.gravity.potential import GravityFieldFactory
from org.hipparchus.geometry.euclidean.threed import Vector3D
from org.orekit.models.earth.atmosphere import JB2008
from org.orekit.models.earth.atmosphere.data import JB2008SpaceEnvironmentData
from org.orekit.utils import IERSConventions, PVCoordinates

PROGRESS_BAR_WIDTH = 30
PROGRESS_UPDATES = 50

JB2008_SOLFSMY_PATTERN = r"(?i).*SOLFSMY\.TXT"
JB2008_DTC_PATTERN = r"(?i).*DTCFILE\.TXT"


def vector_to_array(v):
    return np.array([v.getX(), v.getY(), v.getZ()], dtype=float)


def array_to_vector(x):
    return Vector3D(float(x[0]), float(x[1]), float(x[2]))


def run_gauss_variational_analysis(cfg: GaussVariationalConfig, gcrs_input=None, make_plot=True, show_progress: bool = True):
    """执行路径 2：高斯变分数值法分析。

    核心特点：
      1. 时间序列循环：每个观测时刻进行一次计算
      2. JB2008 大气模型：获取瞬时大气密度 ρ
      3. 严格的高斯变分方程：按式 2.35 计算 da/dt
      4. 梯形积分：累计 da/dt 得到 Δa(t)
      5. 禁止额外平滑：输出应为纯积分结果，不加后续滤波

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

    start_date = observations[0][0]
    total = len(observations)
    start_time = time.perf_counter()
    update_every = max(1, total // PROGRESS_UPDATES)
    pbar = None
    if show_progress:
        pbar = tqdm(total=total, desc="gauss", unit="step")
    atmosphere, body_frame = build_jb2008_atmosphere(
        fe=cfg.orbit.earth_flattening,
        gravity_degree=cfg.orbit.gravity_degree,
        gravity_order=cfg.orbit.gravity_order,
        solfsmy_pattern=JB2008_SOLFSMY_PATTERN,
        dtc_pattern=JB2008_DTC_PATTERN,
    )
    mu = cfg.orbit.earth_mu
    frame = FramesFactory.getGCRF()

    t_sec = []
    t_hour = []
    a_m = []
    e = []
    rho = []
    v_rel = []
    inc_rad = []
    raan_rad = []
    argp_rad = []
    true_anomaly_rad = []
    mean_anomaly_rad = []
    s_m_s2 = []
    t_m_s2 = []
    n_m_s2 = []
    da_dt_drag_formula = []
    de_dt = []
    di_dt = []
    draan_dt = []
    dargp_dt = []
    dmean_dt = []

    cd_a_over_m = cfg.sat.bc

    initial_pos = observations[0][1].getPosition()
    initial_vel = observations[0][1].getVelocity()
    y = elements_from_rv(vector_to_array(initial_pos), vector_to_array(initial_vel), mu)

    for obs_index, (date, _) in enumerate(observations):
        r_vec, v_vec = rv_from_elements(y, mu)
        deriv, diag = gauss_element_derivatives(
            date,
            y,
            mu,
            frame,
            body_frame,
            atmosphere,
            cd_a_over_m,
            cfg.orbit.earth_angular_velocity,
        )

        dt = date.durationFrom(start_date)
        t_sec.append(dt)
        t_hour.append(dt / 3600.0)
        a_m.append(y[0])
        e.append(y[1])
        inc_rad.append(y[2])
        raan_rad.append(y[3])
        argp_rad.append(y[4])
        mean_anomaly_rad.append(y[5])
        true_anomaly_rad.append(diag["true_anomaly_rad"])
        rho.append(diag["rho"])
        v_rel.append(diag["v_rel"])
        s_m_s2.append(diag["S"])
        t_m_s2.append(diag["T"])
        n_m_s2.append(diag["N"])
        da_dt_drag_formula.append(deriv[0])
        de_dt.append(deriv[1])
        di_dt.append(deriv[2])
        draan_dt.append(deriv[3])
        dargp_dt.append(deriv[4])
        dmean_dt.append(deriv[5])

        if obs_index < len(observations) - 1:
            step = observations[obs_index + 1][0].durationFrom(date)
            y = rk4_step_gauss(
                date,
                y,
                step,
                mu,
                frame,
                body_frame,
                atmosphere,
                cd_a_over_m,
                cfg.orbit.earth_angular_velocity,
            )

        if show_progress:
            pbar.update(1)
        else:
            if (obs_index + 1) % update_every == 0 or (obs_index + 1) == total:
                elapsed = time.perf_counter() - start_time
                avg = elapsed / (obs_index + 1)
                eta = avg * (total - obs_index - 1)
                filled = int(PROGRESS_BAR_WIDTH * (obs_index + 1) / total)
                bar = "#" * filled + "-" * (PROGRESS_BAR_WIDTH - filled)
                print(
                    f"\r[{bar}] {obs_index + 1}/{total} elapsed {elapsed:.1f}s eta {eta:.1f}s",
                    end="",
                    flush=True,
                )

    if pbar is not None:
        pbar.close()
    else:
        print()
    run_elapsed = time.perf_counter() - start_time

    t_sec = np.array(t_sec)
    t_hour = np.array(t_hour)
    a_m = np.array(a_m)
    e = np.array(e)
    rho = np.array(rho)
    v_rel = np.array(v_rel)
    inc_rad = np.array(inc_rad)
    raan_rad = np.array(raan_rad)
    argp_rad = np.array(argp_rad)
    true_anomaly_rad = np.array(true_anomaly_rad)
    mean_anomaly_rad = np.array(mean_anomaly_rad)
    s_m_s2 = np.array(s_m_s2)
    t_m_s2 = np.array(t_m_s2)
    n_m_s2 = np.array(n_m_s2)
    da_dt_drag_formula = np.array(da_dt_drag_formula)
    de_dt = np.array(de_dt)
    di_dt = np.array(di_dt)
    draan_dt = np.array(draan_dt)
    dargp_dt = np.array(dargp_dt)
    dmean_dt = np.array(dmean_dt)

    # 直接对原始 da/dt 进行梯形积分，得到物理真实的 Δa 序列
    delta_a_gauss = a_m - a_m[0]

    result_df = pd.DataFrame(
        {
            "t_hour": t_hour,
            "method": "gauss",
            "a_m": a_m,
            "e": e,
            "i_rad": inc_rad,
            "raan_rad": raan_rad,
            "argp_rad": argp_rad,
            "true_anomaly_rad": true_anomaly_rad,
            "mean_anomaly_rad": mean_anomaly_rad,
            "rho_kg_m3": rho,
            "v_rel_m_s": v_rel,
            "S_m_s2": s_m_s2,
            "T_m_s2": t_m_s2,
            "N_m_s2": n_m_s2,
            "da_dt_m_s": da_dt_drag_formula,
            "de_dt_1_s": de_dt,
            "di_dt_rad_s": di_dt,
            "draan_dt_rad_s": draan_dt,
            "dargp_dt_rad_s": dargp_dt,
            "dM_dt_rad_s": dmean_dt,
            "delta_a_m": delta_a_gauss,
        }
    )

    out_csv = None
    out_png = None
    if cfg.run.outdir:
        os.makedirs(cfg.run.outdir, exist_ok=True)
        out_csv = os.path.abspath(os.path.join(cfg.run.outdir, "gauss.csv"))
        result_df.to_csv(out_csv, index=False)
        out_png = os.path.abspath(os.path.join(cfg.run.outdir, "gauss.png"))

    if make_plot:
        from ..viz.unified_plot import plot_delta_a
        plot_delta_a(result_df=result_df, method_name="gauss", out_png=out_png)

    return {
        "points": len(observations),
        "delta_a_end": float(delta_a_gauss[-1]),
        "delta_a_df": result_df,
        "csv": out_csv,
        "png": out_png,
        "run_elapsed_s": float(run_elapsed),
    }


def build_jb2008_atmosphere(
    fe=OrbitPhysicsParams().earth_flattening,
    gravity_degree=OrbitPhysicsParams().gravity_degree,
    gravity_order=OrbitPhysicsParams().gravity_order,
    solfsmy_pattern=r"(?i).*SOLFSMY\.TXT",
    dtc_pattern=r"(?i).*DTCFILE\.TXT",
):
    """构建JB2008模型，用于得到密度和相对速度。"""
    sun = CelestialBodyFactory.getSun()
    gravity_provider = GravityFieldFactory.getNormalizedProvider(gravity_degree, gravity_order)
    itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
    earth = OneAxisEllipsoid(gravity_provider.getAe(), fe, itrf)
    data = JB2008SpaceEnvironmentData(solfsmy_pattern, dtc_pattern)
    atmosphere = JB2008(data, sun, earth)
    return atmosphere, itrf


def rv_to_semimajor_axis(r_norm, v_norm, mu):
    """由位置/速度模长通过活力公式反算半长轴。"""
    inv_a = 2.0 / r_norm - (v_norm * v_norm) / mu
    return 1.0 / inv_a


def normalize_angle(x):
    return float(np.mod(x, 2.0 * np.pi))


def solve_kepler(mean_anomaly, eccentricity, tol=1.0e-13, max_iter=30):
    """求解椭圆轨道 Kepler 方程 M = E - e sin E。"""
    m = normalize_angle(mean_anomaly)
    if eccentricity < 1.0e-12:
        return m

    ecc_anomaly = m if eccentricity < 0.8 else np.pi
    for _ in range(max_iter):
        f = ecc_anomaly - eccentricity * np.sin(ecc_anomaly) - m
        fp = 1.0 - eccentricity * np.cos(ecc_anomaly)
        step = f / fp
        ecc_anomaly -= step
        if abs(step) < tol:
            break
    return normalize_angle(ecc_anomaly)


def true_to_mean_anomaly(true_anomaly, eccentricity):
    if eccentricity < 1.0e-12:
        return normalize_angle(true_anomaly)
    sin_e = np.sqrt(1.0 - eccentricity * eccentricity) * np.sin(true_anomaly) / (
        1.0 + eccentricity * np.cos(true_anomaly)
    )
    cos_e = (eccentricity + np.cos(true_anomaly)) / (1.0 + eccentricity * np.cos(true_anomaly))
    ecc_anomaly = np.arctan2(sin_e, cos_e)
    return normalize_angle(ecc_anomaly - eccentricity * np.sin(ecc_anomaly))


def mean_to_true_anomaly(mean_anomaly, eccentricity):
    if eccentricity < 1.0e-12:
        return normalize_angle(mean_anomaly)
    ecc_anomaly = solve_kepler(mean_anomaly, eccentricity)
    sin_f = np.sqrt(1.0 - eccentricity * eccentricity) * np.sin(ecc_anomaly) / (
        1.0 - eccentricity * np.cos(ecc_anomaly)
    )
    cos_f = (np.cos(ecc_anomaly) - eccentricity) / (1.0 - eccentricity * np.cos(ecc_anomaly))
    return normalize_angle(np.arctan2(sin_f, cos_f))


def elements_from_rv(r_vec, v_vec, mu):
    """由惯性系 r/v 转为六个经典根数 [a,e,i,Omega,omega,M]。"""
    r = np.linalg.norm(r_vec)
    v = np.linalg.norm(v_vec)
    h_vec = np.cross(r_vec, v_vec)
    h = np.linalg.norm(h_vec)
    k_vec = np.array([0.0, 0.0, 1.0])
    n_vec = np.cross(k_vec, h_vec)
    n = np.linalg.norm(n_vec)
    e_vec = np.cross(v_vec, h_vec) / mu - r_vec / r
    eccentricity = np.linalg.norm(e_vec)

    a = rv_to_semimajor_axis(r, v, mu)
    inc = np.arccos(np.clip(h_vec[2] / h, -1.0, 1.0))

    raan = 0.0
    if n > 1.0e-14:
        raan = normalize_angle(np.arctan2(n_vec[1], n_vec[0]))

    argp = 0.0
    if n > 1.0e-14 and eccentricity > 1.0e-12:
        argp = normalize_angle(
            np.arctan2(np.dot(np.cross(n_vec, e_vec), h_vec) / (n * eccentricity * h), np.dot(n_vec, e_vec) / (n * eccentricity))
        )

    true_anomaly = 0.0
    if eccentricity > 1.0e-12:
        true_anomaly = normalize_angle(
            np.arctan2(np.dot(np.cross(e_vec, r_vec), h_vec) / (eccentricity * r * h), np.dot(e_vec, r_vec) / (eccentricity * r))
        )
    elif n > 1.0e-14:
        true_anomaly = normalize_angle(
            np.arctan2(np.dot(np.cross(n_vec, r_vec), h_vec) / (n * r * h), np.dot(n_vec, r_vec) / (n * r))
        )

    mean_anomaly = true_to_mean_anomaly(true_anomaly, eccentricity)
    return np.array([a, eccentricity, inc, raan, argp, mean_anomaly], dtype=float)


def rv_from_elements(elements, mu):
    """由六个经典根数生成惯性系 r/v。"""
    a, eccentricity, inc, raan, argp, mean_anomaly = elements
    eccentricity = float(np.clip(eccentricity, 0.0, 0.999999))
    true_anomaly = mean_to_true_anomaly(mean_anomaly, eccentricity)
    p = a * (1.0 - eccentricity * eccentricity)
    r_pf = np.array(
        [
            p * np.cos(true_anomaly) / (1.0 + eccentricity * np.cos(true_anomaly)),
            p * np.sin(true_anomaly) / (1.0 + eccentricity * np.cos(true_anomaly)),
            0.0,
        ]
    )
    v_pf = np.sqrt(mu / p) * np.array([-np.sin(true_anomaly), eccentricity + np.cos(true_anomaly), 0.0])

    cO, sO = np.cos(raan), np.sin(raan)
    co, so = np.cos(argp), np.sin(argp)
    ci, si = np.cos(inc), np.sin(inc)
    rot = np.array(
        [
            [cO * co - sO * so * ci, -cO * so - sO * co * ci, sO * si],
            [sO * co + cO * so * ci, -sO * so + cO * co * ci, -cO * si],
            [so * si, co * si, ci],
        ]
    )
    return rot @ r_pf, rot @ v_pf


def rtn_basis(r_vec, v_vec):
    r_hat = r_vec / np.linalg.norm(r_vec)
    h_vec = np.cross(r_vec, v_vec)
    n_hat = h_vec / np.linalg.norm(h_vec)
    t_hat = np.cross(n_hat, r_hat)
    return r_hat, t_hat, n_hat


def drag_diagnostics_from_elements(date, elements, mu, inertial_frame, body_frame, atmosphere, cd_a_over_m, earth_angular_velocity):
    r_vec, v_vec = rv_from_elements(elements, mu)
    pos = array_to_vector(r_vec)
    vel = array_to_vector(v_vec)
    rho = atmosphere.getDensity(date, pos, inertial_frame)
    drag_acc, v_rel = compute_drag_acceleration_inertial(
        date,
        pos,
        vel,
        inertial_frame,
        body_frame,
        rho,
        cd_a_over_m,
        earth_angular_velocity,
    )
    a_drag = vector_to_array(drag_acc)
    r_hat, t_hat, n_hat = rtn_basis(r_vec, v_vec)
    return {
        "r_vec": r_vec,
        "v_vec": v_vec,
        "rho": float(rho),
        "v_rel": float(v_rel),
        "S": float(np.dot(a_drag, r_hat)),
        "T": float(np.dot(a_drag, t_hat)),
        "N": float(np.dot(a_drag, n_hat)),
        "true_anomaly_rad": mean_to_true_anomaly(elements[5], elements[1]),
    }


def gauss_element_derivatives(date, elements, mu, inertial_frame, body_frame, atmosphere, cd_a_over_m, earth_angular_velocity):
    """按高斯变分六根数方程计算导数。"""
    a, eccentricity, inc, _raan, argp, mean_anomaly = elements
    eccentricity = max(float(eccentricity), 1.0e-10)
    sin_inc = np.sin(inc)
    if abs(sin_inc) < 1.0e-10:
        sin_inc = np.copysign(1.0e-10, sin_inc if sin_inc != 0.0 else 1.0)

    diag = drag_diagnostics_from_elements(
        date,
        elements,
        mu,
        inertial_frame,
        body_frame,
        atmosphere,
        cd_a_over_m,
        earth_angular_velocity,
    )
    true_anomaly = diag["true_anomaly_rad"]
    S = diag["S"]
    T = diag["T"]
    N = diag["N"]

    one_minus_e2 = max(1.0e-14, 1.0 - eccentricity * eccentricity)
    sqrt_one_minus_e2 = np.sqrt(one_minus_e2)
    p = a * one_minus_e2
    r = p / (1.0 + eccentricity * np.cos(true_anomaly))
    n_mean = np.sqrt(mu / (a ** 3))
    u = argp + true_anomaly

    da_dt = 2.0 / (n_mean * sqrt_one_minus_e2) * (
        S * eccentricity * np.sin(true_anomaly) + T * p / r
    )
    de_dt = sqrt_one_minus_e2 / (n_mean * a) * (
        S * np.sin(true_anomaly)
        + T * (np.cos(true_anomaly) + (r / p) * (1.0 + eccentricity * np.cos(true_anomaly)))
    )
    di_dt = r * np.cos(u) * N / (n_mean * a * a * sqrt_one_minus_e2)
    draan_dt = r * np.sin(u) * N / (n_mean * a * a * sqrt_one_minus_e2 * sin_inc)
    common = -S * np.cos(true_anomaly) + T * (1.0 + r / p) * np.sin(true_anomaly)
    dargp_dt = sqrt_one_minus_e2 * common / (n_mean * a * eccentricity) - np.cos(inc) * draan_dt
    dmean_dt = n_mean - 2.0 * S * r / (n_mean * a * a) - one_minus_e2 * common * r / (
        n_mean * a * a * eccentricity
    )

    return np.array([da_dt, de_dt, di_dt, draan_dt, dargp_dt, dmean_dt], dtype=float), diag


def sanitize_elements(elements):
    out = elements.astype(float).copy()
    out[1] = float(np.clip(out[1], 1.0e-10, 0.999999))
    out[2] = normalize_angle(out[2])
    if out[2] > np.pi:
        out[2] = 2.0 * np.pi - out[2]
    out[3] = normalize_angle(out[3])
    out[4] = normalize_angle(out[4])
    out[5] = normalize_angle(out[5])
    return out


def rk4_step_gauss(date, elements, dt, mu, inertial_frame, body_frame, atmosphere, cd_a_over_m, earth_angular_velocity):
    """用 RK4 积分高斯变分方程。"""
    k1, _ = gauss_element_derivatives(
        date, elements, mu, inertial_frame, body_frame, atmosphere, cd_a_over_m, earth_angular_velocity
    )
    k2, _ = gauss_element_derivatives(
        date.shiftedBy(0.5 * dt),
        sanitize_elements(elements + 0.5 * dt * k1),
        mu,
        inertial_frame,
        body_frame,
        atmosphere,
        cd_a_over_m,
        earth_angular_velocity,
    )
    k3, _ = gauss_element_derivatives(
        date.shiftedBy(0.5 * dt),
        sanitize_elements(elements + 0.5 * dt * k2),
        mu,
        inertial_frame,
        body_frame,
        atmosphere,
        cd_a_over_m,
        earth_angular_velocity,
    )
    k4, _ = gauss_element_derivatives(
        date.shiftedBy(dt),
        sanitize_elements(elements + dt * k3),
        mu,
        inertial_frame,
        body_frame,
        atmosphere,
        cd_a_over_m,
        earth_angular_velocity,
    )
    return sanitize_elements(elements + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0)


def compute_drag_acceleration_inertial(
    date,
    pos,
    vel,
    inertial_frame,
    body_frame,
    rho,
    cd_a_over_m,
    earth_angular_velocity,
):
    """按共转大气假设构建阻力加速度，并转换到惯性系。"""
    inertial_to_body = inertial_frame.getTransformTo(body_frame, date)
    pv_body = inertial_to_body.transformPVCoordinates(PVCoordinates(pos, vel))

    r_body = pv_body.getPosition()
    v_body = pv_body.getVelocity()

    omega = earth_angular_velocity
    v_atm_body = Vector3D(-omega * r_body.getY(), omega * r_body.getX(), 0.0)
    v_rel_body = v_body.subtract(v_atm_body)
    v_rel_norm = v_rel_body.getNorm()

    factor = -0.5 * cd_a_over_m * rho * v_rel_norm
    a_drag_body = v_rel_body.scalarMultiply(factor)

    body_to_inertial = inertial_to_body.getInverse()
    pv_acc_body = PVCoordinates(Vector3D.ZERO, a_drag_body)
    a_drag_inertial = body_to_inertial.transformPVCoordinates(pv_acc_body).getVelocity()
    return a_drag_inertial, v_rel_norm


def cumulative_integral_trapz(t_sec, y):
    """使用梯形积分将导数序列累计为增量序列。"""
    out = np.zeros_like(y)
    for i in range(1, len(y)):
        dt = t_sec[i] - t_sec[i - 1]
        out[i] = out[i - 1] + 0.5 * (y[i] + y[i - 1]) * dt
    return out

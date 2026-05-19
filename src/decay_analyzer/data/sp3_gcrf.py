"""SP3 轨道数据读取、格式转换与坐标系变换。"""

import os
import re
from datetime import datetime

import astropy.time as astrotime
import pandas as pd

import orekit
from orekit.pyhelpers import setup_orekit_curdir

orekit.initVM()
from decay_analyzer.data.params_config import resolve_orekit_data_path
setup_orekit_curdir(resolve_orekit_data_path())   

from org.hipparchus.geometry.euclidean.threed import Vector3D
from org.orekit.frames import FramesFactory
from org.orekit.time import AbsoluteDate, TimeScalesFactory
from org.orekit.utils import IERSConventions, PVCoordinates

GCRS_COLUMNS = ["t_utc", "x", "y", "z", "vx", "vy", "vz"]

# ============================================================================
# 第一步：从 SP3 原始文件读取 → ITRS 坐标系 DataFrame
# ============================================================================

def read_sp3_file(sp3_path: str) -> pd.DataFrame:
    """读取 SP3 格式文件，返回 ITRS 坐标系下的 DataFrame。
    
    SP3 文件格式：
      * 行：时间戳（*开头）
      P 行：位置信息（km，需转换为 m）
      V 行：速度信息（dm/s，需转换为 m/s）
    
    参数：
      sp3_path: SP3 文件路径
    
    返回：
      DataFrame，列为 [t_utc, px, py, pz, vx, vy, vz]
      其中时间为 ISO 8601 格式（UTC），坐标单位为米。
    """
    if not os.path.exists(sp3_path):
        raise FileNotFoundError(f"SP3 文件不存在: {sp3_path}")

    with open(sp3_path, 'r') as f:
        lines = f.readlines()

    data = []
    row = {}

    for line in lines:
        line = line.rstrip()

        # 时间戳行：* 2017 9 7 0 0 0.00000000
        if line.startswith('*'):
            if row and 't_utc' in row:
                # 补全之前未完成的行（缺少速度则补充默认值）
                if 'vx' not in row:
                    row.update({'vx': 0.0, 'vy': 0.0, 'vz': 0.0})
                if len(row) == 7:
                    data.append(row)
                    row = {}

            parts = line.split()
            year, month, day = int(parts[1]), int(parts[2]), int(parts[3])
            hour, minute, sec = int(parts[4]), int(parts[5]), float(parts[6])

            # 将秒拆分为整数秒和微秒（兼容 datetime）
            sec_int = int(sec)
            microsec = int((sec - sec_int) * 1e6)

            # 使用 astropy 进行时间转换
            epoch = datetime(year, month, day, hour, minute, sec_int, microsec)
            t_utc = astrotime.Time(epoch, scale='utc')
            row['t_utc'] = t_utc.iso

        # 位置行：P xxx +xxxxx +xxxxx +xxxxx ...
        elif line.startswith('P'):
            match = re.search(
                r'^P\S*\s+(?:\d+\s+)?([-\d\.]+)\s+([-\d\.]+)\s+([-\d\.]+)',
                line
            )
            if match:
                row['px'] = float(match.group(1)) * 1000.0  # km → m
                row['py'] = float(match.group(2)) * 1000.0
                row['pz'] = float(match.group(3)) * 1000.0

        # 速度行：V xxx xxxxx xxxxx xxxxx ...（dm/s → m/s）
        elif line.startswith('V'):
            match = re.search(
                r'^V\S*\s+(?:\d+\s+)?([-\d\.]+)\s+([-\d\.]+)\s+([-\d\.]+)',
                line
            )
            if match:
                row['vx'] = float(match.group(1)) * 0.1  # dm/s → m/s
                row['vy'] = float(match.group(2)) * 0.1
                row['vz'] = float(match.group(3)) * 0.1

    # 补全最后一行
    if row and 't_utc' in row:
        if 'vx' not in row:
            row.update({'vx': 0.0, 'vy': 0.0, 'vz': 0.0})
        if len(row) == 7:
            data.append(row)

    return pd.DataFrame(data, columns=['t_utc', 'px', 'py', 'pz', 'vx', 'vy', 'vz'])


# ============================================================================
# 第二步：ITRS → GCRF 坐标系变换
# ============================================================================

def _parse_utc_date(t_utc: str) -> AbsoluteDate:
    """解析 ISO 8601 UTC 时间字符串为 Orekit AbsoluteDate。"""
    utc = TimeScalesFactory.getUTC()
    return AbsoluteDate(
        int(t_utc[0:4]),   # 年
        int(t_utc[5:7]),   # 月
        int(t_utc[8:10]),  # 日
        int(t_utc[11:13]), # 时
        int(t_utc[14:16]), # 分
        float(t_utc[17:]), # 秒
        utc,
    )


def transform_itrs_to_gcrf(df_itrs: pd.DataFrame) -> pd.DataFrame:
    """将 ITRS 坐标系数据转换为 GCRF 坐标系。
    
    参数：
      df_itrs: ITRS 坐标系的 DataFrame（列：t_utc, px, py, pz, vx, vy, vz）
    
    返回：
      GCRF 坐标系的 DataFrame（列：t_utc, x, y, z, vx, vy, vz）
    """
    itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
    gcrf = FramesFactory.getGCRF()
    gcrf_data = []

    for _, row in df_itrs.iterrows():
        date = _parse_utc_date(row["t_utc"])
        
        # 构造 ITRS 中的位置和速度向量
        pos_itrs = Vector3D(float(row["px"]), float(row["py"]), float(row["pz"]))
        vel_itrs = Vector3D(float(row["vx"]), float(row["vy"]), float(row["vz"]))
        pv_itrs = PVCoordinates(pos_itrs, vel_itrs)

        # 执行坐标系变换：ITRS → GCRF
        transform = itrf.getTransformTo(gcrf, date)
        pv_gcrf = transform.transformPVCoordinates(pv_itrs)

        gcrf_data.append([
            row["t_utc"],
            pv_gcrf.getPosition().getX(),
            pv_gcrf.getPosition().getY(),
            pv_gcrf.getPosition().getZ(),
            pv_gcrf.getVelocity().getX(),
            pv_gcrf.getVelocity().getY(),
            pv_gcrf.getVelocity().getZ(),
        ])

    return pd.DataFrame(
        gcrf_data,
        columns=GCRS_COLUMNS,
    )


# ============================================================================
# 第三步：完整工作流：SP3 原始文件 → GCRF CSV
# ============================================================================

def process_sp3_to_gcrf_df(sp3_path: str) -> pd.DataFrame:
    """从 SP3 文件完整处理至 GCRF 坐标系并返回 DataFrame。"""
    df_itrs = read_sp3_file(sp3_path)
    if df_itrs.empty:
        raise ValueError(f"SP3 文件为空或格式错误: {sp3_path}")
    return transform_itrs_to_gcrf(df_itrs)


def process_sp3_to_gcrf_csv(sp3_path: str, output_csv_path: str = None) -> str:
    """从 SP3 文件完整处理至 GCRF 坐标系并保存为 CSV。
    
    工作流：
      1. 读取 SP3 文件（ITRS 坐标系）
      2. 使用 Orekit 变换至 GCRF 坐标系
      3. 保存为标准格式 CSV
    
    参数：
      sp3_path: 输入 SP3 文件路径
      output_csv_path: 输出 CSV 路径（默认：same_name.csv）
    
    返回：
      输出 CSV 文件的绝对路径
    """
    df_gcrf = process_sp3_to_gcrf_df(sp3_path)

    # 确定输出路径
    if output_csv_path is None:
        root, _ = os.path.splitext(sp3_path)
        output_csv_path = f"{root}.csv"

    os.makedirs(os.path.dirname(output_csv_path) or ".", exist_ok=True)
    df_gcrf.to_csv(output_csv_path, index=False)
    return os.path.abspath(output_csv_path)


# ============================================================================
# 第四步：加载已处理的 GCRF CSV 供各 method 使用
# ============================================================================

def _validate_gcrs_df(df: pd.DataFrame) -> pd.DataFrame:
    missing_cols = [c for c in GCRS_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"缺少必要列: {missing_cols}")
    out = df.copy()
    out["t_utc"] = out["t_utc"].astype(str)
    for c in GCRS_COLUMNS[1:]:
        out[c] = out[c].astype(float)
    return out


def _df_to_orekit_rows(df: pd.DataFrame, as_orekit_pv: bool = True):
    utc = TimeScalesFactory.getUTC()
    sp3_data = []
    for _, row in df.iterrows():
        t_str = row["t_utc"]
        date = AbsoluteDate(
            int(t_str[0:4]),
            int(t_str[5:7]),
            int(t_str[8:10]),
            int(t_str[11:13]),
            int(t_str[14:16]),
            float(t_str[17:]),
            utc,
        )
        pos = Vector3D(float(row["x"]), float(row["y"]), float(row["z"]))
        vel = Vector3D(float(row["vx"]), float(row["vy"]), float(row["vz"]))
        if as_orekit_pv:
            sp3_data.append((date, PVCoordinates(pos, vel)))
        else:
            sp3_data.append((date, [pos.getX(), pos.getY(), pos.getZ()], [vel.getX(), vel.getY(), vel.getZ()]))
    return sp3_data


def load_sp3_csv(csv_path: str, as_orekit_pv: bool = True):
    """读取已处理的 GCRF CSV 并解析为时间 + 状态序列。
    
    参数：
      csv_path: GCRF 坐标系 CSV 文件路径
      as_orekit_pv: 是否返回 Orekit PVCoordinates 对象，否则返回 list
    
    返回：
      [(AbsoluteDate, PVCoordinates), ...] 或 [(AbsoluteDate, [x,y,z], [vx,vy,vz]), ...]
    """
    df = pd.read_csv(csv_path)

    df = _validate_gcrs_df(df)
    return _df_to_orekit_rows(df, as_orekit_pv=as_orekit_pv)


def filter_sp3_by_hours(sp3_data, hours: float):
    """按起始历元裁剪为指定时长的 SP3 序列。"""
    if not sp3_data:
        return sp3_data

    start_date = sp3_data[0][0]
    max_sec = float(hours) * 3600.0
    return [
        (t, pv) for (t, pv) in sp3_data
        if t.durationFrom(start_date) <= max_sec
    ]


def load_sp3_csv_for_hours(csv_path: str, hours: float, as_orekit_pv: bool = True):
    """读取 GCRF CSV 并直接返回指定时长的数据。
    
    这是最常用的接口，用于 method 模块加载训练数据。
    """
    sp3_data = load_sp3_csv(csv_path, as_orekit_pv=as_orekit_pv)
    return filter_sp3_by_hours(sp3_data, hours)


def load_gcrs_data(gcrs_input, hours: float, as_orekit_pv: bool = True):
    """统一入口：输入 GCRS csv 路径或 DataFrame，输出指定时长的 orekit 观测序列。"""
    if isinstance(gcrs_input, pd.DataFrame):
        df = _validate_gcrs_df(gcrs_input)
        t = pd.to_datetime(df["t_utc"], errors="raise")
        t0 = t.iloc[0]
        mask = ((t - t0).dt.total_seconds() <= float(hours) * 3600.0).to_numpy()
        df = df.loc[mask].reset_index(drop=True)
        return _df_to_orekit_rows(df, as_orekit_pv=as_orekit_pv)

    if str(gcrs_input).lower().endswith(".sp3"):
        gcrs_input = process_sp3_to_gcrf_csv(str(gcrs_input))
    return load_sp3_csv_for_hours(str(gcrs_input), hours=hours, as_orekit_pv=as_orekit_pv)


# ============================================================================
# 测试/演示代码
# ============================================================================

if __name__ == "__main__":
    # 演示完整工作流
    
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    sp3_file = os.path.join(root, "examples", "GFZOP_RSO_L06_G_20090101_100000_20090102_000030_v01.sp3")
    
    if os.path.exists(sp3_file):
        print(f"📖 从 SP3 文件读取: {sp3_file}")
        output_csv = process_sp3_to_gcrf_csv(sp3_file)
        print(f"✓ GCRF 坐标系数据已保存: {output_csv}")
        
        # 加载并验证
        data = load_sp3_csv(output_csv)
        print(f"✓ 加载 {len(data)} 个观测点")
        
        # 时长裁剪演示
        data_2h = load_sp3_csv_for_hours(output_csv, hours=2)
        print(f"✓ 2 小时数据: {len(data_2h)} 个点")
    else:
        print(f"⚠ 示例 SP3 文件不存在: {sp3_file}")

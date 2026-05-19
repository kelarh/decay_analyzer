"""统一参数配置管理。

该模块集中管理所有分析方法的参数定义，包括：
  - 基础参数类：SatelliteParams, OrbitPhysicsParams, RunParams
  - 方法特定配置类：EnergyMethodConfig, GaussVariationalConfig,
    DecayExtractionConfig, DstKpF107Config
  - Orekit 数据路径解析
"""

from dataclasses import dataclass, field, InitVar
from pathlib import Path
from typing import Optional


@dataclass
class SatelliteParams:
    """卫星物理参数。
    
    属性:
      mass: 卫星质量 (kg)，默认 432 kg（GRACE）
      area: 参考迎风面积 (m^2)，默认 1.01 m²
      bc: 弹道系数 Cd*A/m，自动由 cd 计算或直接指定
    """

    mass: float = 432.0
    area: float = 1.01
    bc: float = 0.00697
    cd_input: InitVar[Optional[float]] = None

    def __post_init__(self, cd_input: Optional[float]) -> None:
        """参数转换与校验。"""
        self.mass = float(self.mass)
        self.area = float(self.area)
        
        # 若提供了 Cd，优先使用；否则直接使用 bc
        if cd_input is not None:
            self.bc = float(cd_input) * self.area / self.mass
        else:
            self.bc = float(self.bc)
        
        if self.mass <= 0.0 or self.area <= 0.0 or self.bc <= 0.0:
            raise ValueError("mass, area, bc 都必须大于 0")

    @property
    def cd(self) -> float:
        """根据 bc 计算阻力系数 Cd = bc * mass / area。"""
        return self.bc * self.mass / self.area

    @staticmethod
    def from_cli(args) -> "SatelliteParams":
        """从命令行参数创建卫星参数实例。"""
        defaults = SatelliteParams()
        mass = float(getattr(args, "mass", defaults.mass))
        area = float(getattr(args, "area", defaults.area))
        cd_value = getattr(args, "cd", None)
        bc_value = getattr(args, "bc", None)
        
        # 优先级：cd > bc > 默认值
        if cd_value is not None:
            bc_value = float(cd_value) * area / mass
        elif bc_value is not None:
            bc_value = float(bc_value)
        else:
            bc_value = defaults.bc
        
        return SatelliteParams(mass=mass, area=area, bc=bc_value)


@dataclass
class OrbitPhysicsParams:
    """DSST 轨道转换与力模型参数。"""

    # 地球物理常数（WGS84/IERS）
    earth_mu: float = 3.986004418e14         # 地心引力常数 (m³/s²)
    earth_angular_velocity: float = 7.292115146706979e-5  # 地球角速度 (rad/s)
    earth_flattening: float = 1.0 / 298.257223563  # 地球扁率

    # 重力场模型参数
    gravity_degree: int = 8                  # 重力场展开阶数
    gravity_order: int = 8                   # 重力场展开阶数
    cr: float = 1.5                          # 太阳辐射反射系数


@dataclass
class RunParams:
    """分析运行参数。"""

    csv: str = "gcrs_output_orekit.csv"      # 输入 GCRF 坐标系 CSV 文件名
    hours: float = 24.0                      # 分析时长 (小时)
    outdir: str = "results"                  # 输出目录
    orekit_data: str = "orekit-data.zip"     # Orekit 数据包文件名

    @staticmethod
    def from_cli(args) -> "RunParams":
        """从命令行参数创建运行参数实例。"""
        defaults = RunParams()
        return RunParams(
            csv=getattr(args, "csv", defaults.csv),
            hours=float(getattr(args, "hours", defaults.hours)),
            outdir=getattr(args, "outdir", defaults.outdir),
            orekit_data=getattr(args, "orekit_data", defaults.orekit_data),
        )


# ============================================================================
# 方法特定配置类（组合基础参数）
# ============================================================================

@dataclass
class EnergyMethodConfig:
    """能量法分析配置。

    属性:
      run: 运行参数（CSV 路径、时长等）
      sat: 卫星参数（质量、面积、阻力系数）
      orbit: 轨道物理参数（地球常数、重力场）
    """

    run: RunParams = field(default_factory=RunParams)
    sat: SatelliteParams = field(default_factory=SatelliteParams)
    orbit: OrbitPhysicsParams = field(default_factory=OrbitPhysicsParams)


@dataclass
class GaussVariationalConfig:
    """高斯变分法分析配置。

    路径 2 定义: 严谨的摄动正向模拟
      - 使用时间序列循环，每步调用 JB2008 获取瞬时密度 ρ
      - 计算导数：严格执行高斯变分方程
      - 考虑相对大气速度 v_rel
      - 输出：数值积分累计得到的 Δa 时间序列
    """

    run: RunParams = field(default_factory=RunParams)
    sat: SatelliteParams = field(default_factory=SatelliteParams)
    orbit: OrbitPhysicsParams = field(default_factory=OrbitPhysicsParams)


@dataclass
class DecayExtractionConfig:
    """DSST 平均轨道提取配置。
    
    注：此配置使用带后缀的字段名（run_params/sat_params/physics_params）
    以避免与其他配置类命名冲突，并提供便利的属性快速访问。
    """

    run_params: RunParams = field(default_factory=RunParams)
    sat_params: SatelliteParams = field(default_factory=SatelliteParams)
    physics_params: OrbitPhysicsParams = field(default_factory=OrbitPhysicsParams)

    # 便利属性（快速访问常用参数）
    @property
    def csv_path(self) -> str:
        return self.run_params.csv

    @property
    def outdir(self) -> str:
        return self.run_params.outdir

    @property
    def hours(self) -> float:
        return self.run_params.hours

    @property
    def mass(self) -> float:
        return self.sat_params.mass

    @property
    def area(self) -> float:
        return self.sat_params.area

    @property
    def cd(self) -> float:
        return self.sat_params.cd

    @property
    def cr(self) -> float:
        return self.physics_params.cr

    @property
    def earth_flattening(self) -> float:
        return self.physics_params.earth_flattening

    @property
    def earth_mu(self) -> float:
        return self.physics_params.earth_mu


@dataclass
class DstKpF107Config:
    """空间天气参数提取配置。
    
    仅包含运行参数，因为 Dst/Kp/F10.7 提取不依赖卫星或轨道物理参数。
    """

    run_params: RunParams = field(default_factory=RunParams)
    
    @property
    def outdir(self) -> str:
        return self.run_params.outdir


from pathlib import Path

def resolve_orekit_data_path() -> str:
    """自动向上查找 examples/orekit-data.zip 并返回其绝对路径。"""
    # 从当前文件所在目录开始
    current = Path(__file__).resolve().parent
    # 向上搜索最多 10 层，直到找到包含 examples/orekit-data.zip 的目录
    for _ in range(10):
        candidate = current / "examples" / "orekit-data.zip"
        if candidate.exists():
            return str(candidate)
        # 如果当前目录已经达到文件系统根目录，停止
        if current.parent == current:
            break
        current = current.parent
    # 没找到则抛出异常，便于调试
    raise FileNotFoundError(
        "Cannot find 'examples/orekit-data.zip' from the package location. "
        "Please ensure the zip file exists relative to the package."
    )
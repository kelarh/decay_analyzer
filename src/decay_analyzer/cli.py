"""Unified CLI entrypoint for decay_analyzer methods.

所有 method 的命令行能力集中到本文件，并统一为一致的子命令结构。
"""

import argparse

from .data.params_config import (
    DstKpF107Config,
    DecayExtractionConfig,
    EnergyMethodConfig,
    GaussVariationalConfig,
    OrbitPhysicsParams,
    RunParams,
    SatelliteParams,
)
from .methods.dsst import run_dsst_average_analysis
from .methods.dstkp import run_dst_kp_f107_analysis
from .methods.energy import run_energy_method_analysis
from .methods.gauss import run_gauss_variational_analysis
from .methods.sg_filter import run_sg_filter_analysis


def _add_run_args(parser: argparse.ArgumentParser) -> None:
    defaults = RunParams()
    parser.add_argument("--csv", default=defaults.csv, help="输入轨道 CSV 路径")
    parser.add_argument("--hours", type=float, default=defaults.hours, help="分析时长（小时）")
    parser.add_argument("--outdir", default=defaults.outdir, help="输出目录")
    parser.add_argument("--orekit-data", default=defaults.orekit_data, help="Orekit 数据路径")
    parser.add_argument("--no-plot", action="store_true", help="仅输出 CSV，不生成 PNG")


def _add_satellite_args(parser: argparse.ArgumentParser) -> None:
    defaults = SatelliteParams()
    parser.add_argument("--mass", type=float, default=defaults.mass, help="卫星质量（kg）")
    parser.add_argument("--area", type=float, default=defaults.area, help="参考面积（m^2）")
    parser.add_argument("--bc", type=float, default=None, help="弹道系数 Cd*A/m（优先于默认值）")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="decay-analyzer",
        description="Decay analyzer unified CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    energy = subparsers.add_parser("energy", help="运行能量法")
    _add_run_args(energy)
    _add_satellite_args(energy)

    gauss = subparsers.add_parser("gauss", help="运行高斯变分法")
    _add_run_args(gauss)
    _add_satellite_args(gauss)

    dsst = subparsers.add_parser("dsst", help="运行 DSST 平均轨道法")
    _add_run_args(dsst)
    _add_satellite_args(dsst)

    dstkp = subparsers.add_parser("dstkp", help="提取 Dst/Kp/F10.7")
    _add_run_args(dstkp)

    sg = subparsers.add_parser("sg", help="对 Δa 序列执行 SG 滤波")
    sg.add_argument("--input", required=True, help="输入 Δa CSV 路径（需包含 t_hour, delta_a_m）")
    sg.add_argument("--outdir", default=RunParams().outdir, help="输出目录")
    sg.add_argument("--window-length", type=int, default=31, help="SG 窗长（奇数）")
    sg.add_argument("--polyorder", type=int, default=3, help="SG 多项式阶数")
    sg.add_argument("--no-plot", action="store_true", help="仅输出 CSV，不生成 PNG")

    return parser


def _run_energy(args: argparse.Namespace) -> int:
    cfg = EnergyMethodConfig(
        run=RunParams.from_cli(args),
        sat=SatelliteParams.from_cli(args),
        orbit=OrbitPhysicsParams(),
    )
    result = run_energy_method_analysis(cfg, make_plot=not args.no_plot)
    print(f"[energy] points={result['points']} delta_a_end={result['delta_a_end']:.3f} m")
    print(f"[energy] csv={result['csv']}")
    if not args.no_plot:
        print(f"[energy] png={result['png']}")
    return 0


def _run_gauss(args: argparse.Namespace) -> int:
    sat = SatelliteParams.from_cli(args)
    cfg = GaussVariationalConfig(
        run=RunParams.from_cli(args),
        sat=sat,
        orbit=OrbitPhysicsParams(),
    )
    result = run_gauss_variational_analysis(cfg, make_plot=not args.no_plot)
    print(f"[gauss] points={result['points']} delta_a_end={result['delta_a_end']:.3f} m")
    print(f"[gauss] csv={result['csv']}")
    if not args.no_plot:
        print(f"[gauss] png={result['png']}")
    return 0


def _run_dsst(args: argparse.Namespace) -> int:
    cfg = DecayExtractionConfig(
        run_params=RunParams.from_cli(args),
        sat_params=SatelliteParams.from_cli(args),
        physics_params=OrbitPhysicsParams(),
    )
    result = run_dsst_average_analysis(cfg, make_plot=not args.no_plot)
    print(
        "[dsst] "
        f"points={result['points']} a0={result['a0_m']:.3f} "
        f"a_dot={result['a_dot_m_per_h']:.6e} r2={result['r_squared']:.6f}"
    )
    print(f"[dsst] csv={result['csv']}")
    if not args.no_plot:
        print(f"[dsst] png={result['png']}")
    return 0


def _run_dstkp(args: argparse.Namespace) -> int:
    cfg = DstKpF107Config(run_params=RunParams.from_cli(args))
    result = run_dst_kp_f107_analysis(cfg, make_plot=not args.no_plot)
    print(
        "[dstkp] "
        f"missing(Dst/Kp/F10.7)="
        f"{result['missing_dst']}/{result['missing_kp']}/{result['missing_f107']}"
    )
    print(f"[dstkp] csv={result['csv']}")
    if not args.no_plot:
        print(f"[dstkp] png={result['png']}")
    return 0


def _run_sg(args: argparse.Namespace) -> int:
    result = run_sg_filter_analysis(
        delta_input=args.input,
        outdir=args.outdir,
        window_length=args.window_length,
        polyorder=args.polyorder,
        make_plot=not args.no_plot,
    )
    print(
        "[sg] "
        f"points={result['points']} window={result['window_length']} polyorder={result['polyorder']}"
    )
    print(f"[sg] csv={result['csv']}")
    if not args.no_plot:
        print(f"[sg] png={result['png']}")
    return 0


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "energy":
        return _run_energy(args)
    if args.command == "gauss":
        return _run_gauss(args)
    if args.command == "dsst":
        return _run_dsst(args)
    if args.command == "dstkp":
        return _run_dstkp(args)
    if args.command == "sg":
        return _run_sg(args)

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

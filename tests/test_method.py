"""Method integration test: run 3 methods and export Δa CSV."""

from pathlib import Path

import pandas as pd

from decay_analyzer.data.params_config import (
    DecayExtractionConfig,
    EnergyMethodConfig,
    GaussVariationalConfig,
    OrbitPhysicsParams,
    RunParams,
    SatelliteParams,
)
from decay_analyzer.data.sp3_gcrf import process_sp3_to_gcrf_csv
from decay_analyzer.methods.dsst import run_dsst_average_analysis
from decay_analyzer.methods.energy import run_energy_method_analysis
from decay_analyzer.methods.gauss import run_gauss_variational_analysis
from decay_analyzer.methods.sg_filter import run_sg_filter_analysis


def test_three_methods_delta_a_export_csv() -> None:
    make_plot = True

    outdir = Path("tests") / "outputs"
    outdir.mkdir(parents=True, exist_ok=True)

    sp3_path = Path("examples") / "GRACE-A_2017_09_07.sp3"
    gcrs_csv = process_sp3_to_gcrf_csv(str(sp3_path), str(Path("examples") / "GRACE-A_2017_09_07.csv"))
    gcrs_df = pd.read_csv(gcrs_csv)

    run = RunParams(csv=gcrs_csv, hours=24.0, outdir=str(outdir))
    sat = SatelliteParams()
    orbit = OrbitPhysicsParams()

    results = {
        "energy": run_energy_method_analysis(
            EnergyMethodConfig(run=run, sat=sat, orbit=orbit),
            gcrs_input=gcrs_df,
            make_plot=make_plot,
        ),
        "gauss": run_gauss_variational_analysis(
            GaussVariationalConfig(run=run, sat=sat, orbit=orbit),
            gcrs_input=gcrs_df,
            make_plot=make_plot,
        ),
        "dsst": run_dsst_average_analysis(
            DecayExtractionConfig(run_params=run, sat_params=sat, physics_params=orbit),
            gcrs_input=gcrs_df,
            make_plot=make_plot,
        ),
    }

    dsst_sg_result = run_sg_filter_analysis(
        results["dsst"]["delta_a_df"][["t_hour", "delta_a_m"]],
        outdir=str(outdir),
        window_length=180,
        polyorder=1,
        make_plot=make_plot,
    )
    assert dsst_sg_result["csv"] is not None
    assert Path(dsst_sg_result["csv"]).exists()
    if make_plot:
        assert dsst_sg_result["png"] is not None
        assert Path(dsst_sg_result["png"]).exists()

    merged = None
    for method_name, result in results.items():
        delta_df = result["delta_a_df"]
        assert "t_hour" in delta_df.columns
        assert "delta_a_m" in delta_df.columns

        csv_path = result["csv"]
        assert csv_path is not None
        assert Path(csv_path).exists()

        if make_plot:
            png_path = result["png"]
            assert png_path is not None
            assert Path(png_path).exists()

        if method_name == "dsst":
            method_delta = dsst_sg_result["delta_a_df"][["t_hour", "delta_a_sg_m"]].rename(
                columns={"delta_a_sg_m": "delta_a_m_dsst"}
            )
        else:
            method_delta = delta_df[["t_hour", "delta_a_m"]].rename(columns={"delta_a_m": f"delta_a_m_{method_name}"})
        merged = method_delta if merged is None else merged.merge(method_delta, on="t_hour", how="outer")

    merged_csv = outdir / "delta_a_three_methods_with_dsst_sg.csv"
    merged.sort_values("t_hour").to_csv(merged_csv, index=False)
    assert merged_csv.exists()

if __name__ == "__main__":
    test_three_methods_delta_a_export_csv()
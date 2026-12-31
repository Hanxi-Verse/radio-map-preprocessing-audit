import csv
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ReleaseIntegrityTests(unittest.TestCase):
    def test_portable_result_metadata(self) -> None:
        result_files = list((ROOT / "paper_experiments" / "summary").glob("*"))
        result_files += list((ROOT / "paper_experiments" / "diagnostics").glob("*"))
        result_files += list((ROOT / "access_experiments" / "summary").rglob("*"))
        result_files += list((ROOT / "access_diagnostics" / "outputs").glob("*"))
        windows_absolute_path = re.compile(r"[A-Za-z]:\\")
        for path in result_files:
            if path.is_file() and path.suffix in {".csv", ".json", ".md"}:
                self.assertIsNone(
                    windows_absolute_path.search(path.read_text(encoding="utf-8")),
                    f"absolute Windows path found in {path}",
                )

    def test_committed_v1_run_table_matches_protocol(self) -> None:
        path = ROOT / "paper_experiments" / "summary" / "runs.csv"
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))

        self.assertEqual(len(rows), 24)
        self.assertEqual({int(row["seed"]) for row in rows}, {42, 123, 3407})
        self.assertEqual(sum(row["study"] == "factorial" for row in rows), 12)
        self.assertEqual(sum(row["study"] == "regularizer" for row in rows), 12)

    def test_committed_v2_phase4_to_phase6_tables_exist(self) -> None:
        p4 = ROOT / "access_experiments" / "summary" / "phase4_h100" / "h100_runs.csv"
        p5 = ROOT / "access_experiments" / "summary" / "phase5_planC" / "phase5_runs.csv"
        p6 = ROOT / "access_experiments" / "summary" / "phase6_noise" / "phase6_runs.csv"
        self.assertTrue(p4.is_file())
        self.assertTrue(p5.is_file())
        self.assertTrue(p6.is_file())
        with p4.open(newline="", encoding="utf-8") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 16)
        with p5.open(newline="", encoding="utf-8") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 40)
        with p6.open(newline="", encoding="utf-8") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 24)

    def test_versioned_vector_figures_and_generator_exist(self) -> None:
        self.assertTrue((ROOT / "figures" / "generate_figures.py").is_file())

        v1_dir = ROOT / "artifacts" / "figures"
        if v1_dir.is_dir():
            for name in (
                "fig1_distance_channel_corrected.pdf",
                "fig3_controlled_ablation.pdf",
            ):
                path = v1_dir / name
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 10_000)

        v2_dir = ROOT / "figures" / "figs"
        if v2_dir.is_dir() and any(v2_dir.glob("*.pdf")):
            expected = (
                "fig1_architecture_and_edt.pdf",
                "fig2_cross_backbone_factorial.pdf",
                "fig3_noise_robustness.pdf",
                "fig4_scale_mechanism_dynamics.pdf",
                "fig5_spatial_paired_strata.pdf",
                "fig6_qualitative_comparison.pdf",
                "fig7_cross_simulator_transfer.pdf",
                "fig8_radial_prior_physics.pdf",
            )
            actual = sorted(p.name for p in v2_dir.glob("*.pdf"))
            self.assertEqual(actual, sorted(expected))
            for name in expected:
                path = v2_dir / name
                self.assertTrue(path.is_file(), f"Missing publication figure: {name}")
                self.assertGreater(path.stat().st_size, 10_000)

    def test_diagnostic_outputs_exist(self) -> None:
        out_dir = ROOT / "access_diagnostics" / "outputs"
        for prefix in (
            "d1_scale_mechanism",
            "d2_prior_gt_physics",
            "d3_csv_and_bootstrap",
            "d3_d4_regional_and_xsim",
            "d5_audit_report",
            "d6_audit_mutation_benchmark",
            "d7_deep_review_diagnostics",
            "d8_phase5_master_eval",
            "d9_round2_minor_fixes",
            "d10_phase6_noise_eval",
            "d11_efficiency_benchmark",
            "d12_peer_review_remediation",
        ):
            self.assertTrue((out_dir / f"{prefix}.json").is_file(), f"Missing {prefix}.json")
            self.assertTrue((out_dir / f"{prefix}.md").is_file(), f"Missing {prefix}.md")


if __name__ == "__main__":
    unittest.main()

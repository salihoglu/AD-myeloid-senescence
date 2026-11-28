"""Check pipeline ordering without downloading data or executing analyses."""
from __future__ import annotations

from pathlib import Path
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]


class TestPipelinePhases(unittest.TestCase):
    def test_full_pipeline_defers_optional_atlas_until_after_core(self) -> None:
        dry_run = subprocess.run(
            ["make", "-n", "full-pipeline", "ATLAS_TIER=frozen",
             "ATLAS_SUBTYPE_COLUMN=subtype"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout
        core_gate = dry_run.index("scripts/validate_scientific.py --strict --core-only")
        atlas_analysis = dry_run.index(
            'geroscience.atlas_reference --tier frozen --subtype-column "subtype"')
        final_gate = dry_run.rindex("scripts/validate_scientific.py --strict")
        self.assertLess(core_gate, atlas_analysis)
        self.assertLess(atlas_analysis, final_gate)
        self.assertNotEqual(core_gate, final_gate)

    def test_refresh_regenerates_source_tables_before_final_gate(self) -> None:
        dry_run = subprocess.run(
            ["make", "-n", "atlas-refresh", "ATLAS_TIER=frozen"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout
        refresh = dry_run.index("geroscience.atlas_reference --tier frozen --diagnosis-only")
        final_gate = dry_run.index("scripts/validate_scientific.py --strict")
        self.assertLess(refresh, final_gate)


if __name__ == "__main__":
    unittest.main()

"""Offline navigation tests. No numerical solvers, datasets, or APIs are invoked."""
import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared import launcher


class LauncherTests(unittest.TestCase):
    def test_all_sources_and_targets_exist(self):
        for path in (launcher.ROOT / "experiments").glob("*/study.json"):
            study = launcher.load_study(path.parent)
            base = launcher.IMPLEMENTATIONS[study["implementation"]]
            self.assertEqual(study["id"], path.parent.name)
            for relative in study.get("source_files", []) + study.get("config_files", []):
                self.assertTrue((base / relative).is_file(), (path, relative))
            for spec in study["phases"].values():
                if spec["kind"] == "script":
                    target = base / spec["target"]
                else:
                    target = base / "src" / (spec["target"].replace(".", "/") + ".py")
                self.assertTrue(target.is_file(), (path, target))

    def test_numerical_wrapper_and_argument_preservation(self):
        study = launcher.load_study(launcher.ROOT / "experiments/history_ablation")
        forwarded = ["--plan", "/tmp/input with spaces.json", "--output", "/tmp/test-output"]
        command, cwd, env = launcher.build_command(study, "run", sys.executable, forwarded)
        self.assertEqual(command[0], "bash")
        self.assertTrue(command[1].endswith("scripts/with_native_cgroup.sh"))
        self.assertEqual(command[-len(forwarded):], forwarded)
        self.assertEqual(cwd, launcher.IMPLEMENTATIONS["extended"])
        self.assertEqual(env["PYTHONPATH"].split(":"), [str(cwd / "src"), str(cwd)])

    def test_help_never_invokes_cgroup(self):
        study = launcher.load_study(launcher.ROOT / "experiments/history_ablation")
        command, _, _ = launcher.build_command(study, "run", sys.executable, [], True)
        self.assertEqual(command[0], sys.executable)
        self.assertEqual(command[-1], "--help")
        self.assertNotIn("bash", command)

    def test_dry_run_does_not_execute(self):
        with mock.patch.object(launcher.subprocess, "call") as execute:
            with contextlib.redirect_stdout(io.StringIO()):
                status = launcher.main(["history_ablation", "run", "--dry-run", "--", "--output", "/tmp/unused"])
        self.assertEqual(status, 0)
        execute.assert_not_called()

    def test_list_is_offline(self):
        with mock.patch.object(launcher.subprocess, "call") as execute:
            with contextlib.redirect_stdout(io.StringIO()) as output:
                launcher.main(["list"])
        self.assertIn("history_ablation", output.getvalue())
        execute.assert_not_called()

    def test_new_source_subset_does_not_change_experience_transfer_panel(self):
        source = launcher.load_study(launcher.ROOT / "experiments/new_source")
        retrieval = launcher.load_study(launcher.ROOT / "experiments/experience_transfer")
        for phase in ("prepare", "prepare-inputs", "verify-inputs"):
            command, _, _ = launcher.build_command(source, phase, sys.executable, [])
            self.assertEqual(command[command.index("--target-panel") + 1], "subset6")
            other, _, _ = launcher.build_command(retrieval, phase, sys.executable, [])
            self.assertNotIn("--target-panel", other)


if __name__ == "__main__":
    unittest.main()

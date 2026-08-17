import subprocess
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS_INPUT = REPO_ROOT / "requirements" / "latest-stable.in"
INSTALL_SCRIPT = REPO_ROOT / "scripts" / "install_latest_stable.sh"
UPDATE_SCRIPT = REPO_ROOT / "scripts" / "update_latest_stable.sh"


class LatestStableInstallScriptTests(unittest.TestCase):
    def test_requirements_input_selects_cuda13_and_captionflow(self):
        self.assertTrue(REQUIREMENTS_INPUT.is_file())
        lines = [line.strip() for line in REQUIREMENTS_INPUT.read_text().splitlines() if line.strip()]

        self.assertEqual(
            [
                "--index-url https://download.pytorch.org/whl/cu130",
                "--extra-index-url https://pypi.org/simple",
                "-e .[cuda13,captioning-cuda13]",
                "vllm>=0.27.1",
                "torch>=2.13",
            ],
            lines,
        )

    def test_shell_scripts_have_valid_syntax(self):
        for script in (INSTALL_SCRIPT, UPDATE_SCRIPT):
            with self.subTest(script=script.name):
                self.assertTrue(script.is_file())
                result = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
                self.assertEqual("", result.stderr)
                self.assertEqual(0, result.returncode)

    def test_installer_enforces_modern_cuda_captionflow_and_bounded_cleanup(self):
        self.assertTrue(INSTALL_SCRIPT.is_file())
        script = INSTALL_SCRIPT.read_text()

        for required in (
            "set -euo pipefail",
            'export SIMPLETUNER_UNPIN_REQUIREMENTS="1"',
            "--index-strategy unsafe-best-match",
            "--emit-index-url",
            "--only-binary vllm",
            "--prerelease if-necessary",
            "caption_flow",
            "vllm",
            "torch.cuda.is_available()",
            "uv pip check",
            ".venv/bin/caption-flow --help",
            "uv cache clean",
            '-name "__pycache__"',
            '-path "$repo_root/.venv"',
        ):
            with self.subTest(required=required):
                self.assertIn(required, script)

        self.assertNotIn("--prerelease disallow", script)
        self.assertNotIn("--prerelease allow", script)
        self.assertIn(
            'uv pip sync "$lock_file" --python .venv/bin/python --index-strategy unsafe-best-match '
            "--reinstall-package simpletuner",
            script,
        )

    def test_updater_prepares_a_testable_upstream_sync_branch_without_committing(self):
        self.assertTrue(UPDATE_SCRIPT.is_file())
        script = UPDATE_SCRIPT.read_text()

        for required in (
            'expected_branch="main"',
            "git status --porcelain",
            "git fetch upstream main",
            'sync_branch="sync/upstream-',
            'git switch -c "$sync_branch" main',
            "git merge --no-commit --no-ff upstream/main",
            'scripts/install_latest_stable.sh --refresh',
        ):
            with self.subTest(required=required):
                self.assertIn(required, script)

        self.assertNotIn("git rebase", script)
        self.assertNotIn("git commit", script)
        self.assertNotIn("git fetch origin", script)
        self.assertNotIn("origin/main", script)


if __name__ == "__main__":
    unittest.main()

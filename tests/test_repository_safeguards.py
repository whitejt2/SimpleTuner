import subprocess
import tempfile
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SCANNER = REPOSITORY_ROOT / "scripts" / "check_public_tree.sh"
BLOCKED_MESSAGE = "Blocked: local machine identity was found in public text."


class PublicTreeScannerTests(unittest.TestCase):
    def run_scanner(self, *arguments: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(SCANNER), *arguments],
            cwd=cwd or REPOSITORY_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )

    def test_safe_public_file_passes(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            safe_file = Path(temporary_directory) / "safe.md"
            safe_file.write_text("Run the test command from the repository root.\n", encoding="utf-8")

            result = self.run_scanner("--paths", str(safe_file))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")

    def test_https_url_is_not_misclassified_as_a_windows_drive_path(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            safe_file = Path(temporary_directory) / "safe.md"
            safe_file.write_text("https://example.invalid/public/page\n", encoding="utf-8")

            result = self.run_scanner("--paths", str(safe_file))

        self.assertEqual(result.returncode, 0, result.stderr)

    def test_token_like_value_is_blocked_without_echoing_it(self):
        fake_token = "hf_abcdefghijklmnopqrstuvwxyz123456"
        with tempfile.TemporaryDirectory() as temporary_directory:
            unsafe_file = Path(temporary_directory) / "unsafe.md"
            unsafe_file.write_text(f"token={fake_token}\n", encoding="utf-8")

            result = self.run_scanner("--paths", str(unsafe_file))

        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stderr.strip(), BLOCKED_MESSAGE)
        self.assertNotIn(fake_token, result.stdout + result.stderr)

    def test_unix_home_and_windows_absolute_paths_are_blocked(self):
        examples = ("/home/example-user/private/file", "X:\\private\\file")
        for example in examples:
            with self.subTest(example=example), tempfile.TemporaryDirectory() as temporary_directory:
                unsafe_file = Path(temporary_directory) / "unsafe.md"
                unsafe_file.write_text(example, encoding="utf-8")

                result = self.run_scanner("--paths", str(unsafe_file))

            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stderr.strip(), BLOCKED_MESSAGE)
            self.assertNotIn(example, result.stdout + result.stderr)

    def test_allowlisted_file_is_not_scanned(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            fixture = root / "documented-fixture.txt"
            fixture.write_text("/home/example-user/private/file", encoding="utf-8")
            allowlist = root / "allowlist.txt"
            allowlist.write_text(f"{fixture}\n", encoding="utf-8")

            result = self.run_scanner("--allowlist", str(allowlist), "--paths", str(fixture))

        self.assertEqual(result.returncode, 0, result.stderr)

    def test_staged_mode_scans_only_added_or_modified_files(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            repository = Path(temporary_directory)
            subprocess.run(["git", "init", "--quiet"], cwd=repository, check=True)
            unsafe_file = repository / "notes.md"
            unsafe_file.write_text("X:\\private\\file", encoding="utf-8")
            subprocess.run(["git", "add", "notes.md"], cwd=repository, check=True)

            result = self.run_scanner("--staged", cwd=repository)

        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stderr.strip(), BLOCKED_MESSAGE)

    def test_staged_mode_uses_repository_allowlist_by_default(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            repository = Path(temporary_directory)
            subprocess.run(["git", "init", "--quiet"], cwd=repository, check=True)
            fixture = repository / "documented-fixture.txt"
            fixture.write_text("X:\\private\\file", encoding="utf-8")
            allowlist = repository / ".public-text-allowlist"
            allowlist.write_text("documented-fixture.txt\n", encoding="utf-8")
            subprocess.run(
                ["git", "add", "documented-fixture.txt", ".public-text-allowlist"],
                cwd=repository,
                check=True,
            )

            result = self.run_scanner("--staged", cwd=repository)

        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()

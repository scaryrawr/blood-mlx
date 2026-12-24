"""Release-pin validation, including partially staged Blood upgrades."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_blood_pin import CHECKSUMS, COMPILER, DOCS, FILES, WORKSPACES, check


class BloodPinTests(unittest.TestCase):
    def setUp(self):
        self.files = {path: (ROOT / path).read_text() for path in FILES}
        self.version = self.files[COMPILER].splitlines()[0].split("=")[1]

    def test_pins_match(self):
        check(self.files)

    def test_each_workspace_must_match_ci(self):
        for path in WORKSPACES:
            with self.subTest(path=path):
                files = dict(self.files)
                files[path] = files[path].replace(self.version, "999.999.999")
                with self.assertRaisesRegex(ValueError, "toolchain"):
                    check(files)

    def test_ci_version_cannot_change_alone(self):
        self.files[COMPILER] = self.files[COMPILER].replace(self.version, "999.999.999")
        with self.assertRaisesRegex(ValueError, "toolchain"):
            check(self.files)

    def test_missing_duplicate_commented_and_malformed_toolchains_are_rejected(self):
        for manifest in (
            'Workspace { members: ["."] }',
            f'Workspace {{ toolchain: "{self.version}", toolchain: "{self.version}" }}',
            f'// toolchain: "{self.version}"\nWorkspace {{ members: ["."] }}',
            f'Workspace {{ toolchain: "{self.version}", toolchain: 22 }}',
        ):
            with self.subTest(manifest=manifest):
                files = dict(self.files)
                files[WORKSPACES[0]] = manifest
                with self.assertRaisesRegex(ValueError, "toolchain"):
                    check(files)

    def test_docs_must_match_ci(self):
        for path in DOCS:
            for replacement in ("999.999.999", "latest"):
                with self.subTest(path=path, replacement=replacement):
                    files = dict(self.files)
                    files[path] = files[path].replace(f"Blood {self.version}", f"Blood {replacement}")
                    with self.assertRaisesRegex(ValueError, "requirement"):
                        check(files)

    def test_all_checksum_fields_are_required_and_valid(self):
        for name in sorted(CHECKSUMS):
            line = next(line for line in self.files[COMPILER].splitlines() if line.startswith(f"{name}="))
            for replacement in (None, f"{name}=bad", f"{name}={'g' * 64}"):
                with self.subTest(name=name, replacement=replacement):
                    files = dict(self.files)
                    lines = files[COMPILER].splitlines()
                    files[COMPILER] = "\n".join(
                        value if value != line else replacement for value in lines
                        if value != line or replacement is not None
                    ) + "\n"
                    with self.assertRaises(ValueError):
                        check(files)

    def test_duplicate_extra_and_invalid_compiler_pins_are_rejected(self):
        for compiler in (
            self.files[COMPILER] + f"BLOOD_VERSION={self.version}\n",
            self.files[COMPILER] + "BLOOD_EXTRA=bad\n",
            self.files[COMPILER].replace(self.version, "latest"),
            self.files[COMPILER] + "echo unsafe\n",
        ):
            with self.subTest(compiler=compiler):
                files = dict(self.files)
                files[COMPILER] = compiler
                with self.assertRaises(ValueError):
                    check(files)

    def test_hook_reads_index_not_unstaged_fixes(self):
        # Use an isolated index; never stage or modify the developer's files.
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ, GIT_INDEX_FILE=str(Path(directory) / "index"))

            def git(*args, **kwargs):
                return subprocess.run(
                    ["git", *args], cwd=ROOT, env=env, text=True,
                    capture_output=True, check=True, **kwargs
                ).stdout.strip()

            git("read-tree", "--empty")
            for path, content in self.files.items():
                oid = git("hash-object", "-w", "--stdin", input=content)
                git("update-index", "--add", "--cacheinfo", f"100644,{oid},{path}")

            def hook():
                return subprocess.run(
                    [sys.executable, str(ROOT / "scripts/check_blood_pin.py")],
                    cwd=ROOT, env=env, text=True, capture_output=True
                )

            result = hook()
            self.assertEqual(result.returncode, 0, result.stderr)
            path = WORKSPACES[1]
            stale = self.files[path].replace(self.version, "999.999.999")
            oid = git("hash-object", "-w", "--stdin", input=stale)
            git("update-index", "--cacheinfo", f"100644,{oid},{path}")
            result = hook()
            self.assertEqual(result.returncode, 1)
            self.assertIn(path, result.stderr)
            git("update-index", "--force-remove", COMPILER)
            result = hook()
            self.assertEqual(result.returncode, 1)
            self.assertIn("cannot read staged", result.stderr)


if __name__ == "__main__":
    unittest.main()

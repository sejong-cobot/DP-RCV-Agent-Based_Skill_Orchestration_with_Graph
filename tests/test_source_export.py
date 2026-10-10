"""CPU-only tests for portable source extraction and exact reconstruction."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


RELEASE = Path(__file__).resolve().parents[1]
EXPORTER = RELEASE / "tools/export_sources.py"


def digest(value):
    return hashlib.sha256(value).hexdigest()


class SourceExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.runtime = self.base / "runtime"
        self.audit = self.base / "audit"
        self.output = self.base / "release"
        self.runtime.mkdir()
        self.audit.mkdir()
        self.original = b'ROOT = "/srv/cell/data"\nMODEL = "/srv/cell/data/models/selected"\ndef answer():\n    return 42\n'
        (self.runtime / "worker.py").write_bytes(self.original)
        (self.runtime / "workflow.json").write_text('{"version": 3}\n')
        (self.runtime / "planes.npz").write_bytes(b"not-a-source-file")
        (self.runtime / "LICENSE").write_text("Example license text.\n")
        self.write_audit("module_group_manifest.json", {"files": [{
            "file": "worker.py", "source_group": "policy",
            "proposed_checked_in_path": "modules/policy/worker.py",
            "generated_runtime_path": "worker.py",
        }]})
        self.write_audit("portable_path_bindings.json", {"bindings": [
            {"token": "DATA_ROOT", "current_path": "/srv/cell/data", "aliases": [], "kind": "directory"},
            {"token": "SELECTED_MODEL", "current_path": "/srv/cell/data/models/selected", "aliases": [], "kind": "directory"},
        ]})
        self.write_audit("non_python_resource_manifest.json", {"files": [
            {"source": str(self.runtime / "workflow.json"), "generated_destination": "runtime/graph-as-policy/workflow.json", "role": "graph", "required_for_active_profile": True},
            {"source": str(self.runtime / "planes.npz"), "generated_destination": "runtime/graph-as-policy/planes.npz", "role": "collision planes", "required_for_active_profile": True},
        ]})

    def write_audit(self, name, value):
        (self.audit / name).write_text(json.dumps(value))

    def export(self):
        return subprocess.run([sys.executable, str(EXPORTER), "--runtime", str(self.runtime),
                               "--audit", str(self.audit), "--output", str(self.output)],
                              text=True, capture_output=True)

    def test_export_roundtrip_uses_specific_bindings_and_keeps_binary_external(self):
        result = self.export()
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest = json.loads((self.output / "manifests/source-map.json").read_text())
        rows = {row["destination"]: row for row in manifest["files"]}
        row = rows["worker.py"]
        template = (self.output / row["source"]).read_bytes()
        restored = template.replace(b"@@DATA_ROOT@@", b"/srv/cell/data").replace(
            b"@@SELECTED_MODEL@@", b"/srv/cell/data/models/selected")
        self.assertEqual(restored, self.original)
        self.assertEqual(row["original_sha256"], digest(self.original))
        self.assertEqual(row["template_sha256"], digest(template))
        namespace = {}
        exec(compile(restored, "restored.py", "exec"), namespace)
        self.assertEqual(namespace["answer"](), 42)
        self.assertEqual(namespace["MODEL"], "/srv/cell/data/models/selected")
        self.assertEqual(set(row["tokens"]), {"DATA_ROOT", "SELECTED_MODEL"})
        self.assertEqual((self.output / rows["workflow.json"]["source"]).read_bytes(),
                         (self.runtime / "workflow.json").read_bytes())
        self.assertEqual((self.output / rows["LICENSE"]["source"]).read_bytes(),
                         (self.runtime / "LICENSE").read_bytes())
        self.assertNotIn("planes.npz", rows)
        planes = next(row for row in manifest["external_resources"] if row["destination"] == "planes.npz")
        resolved = planes["source"].replace("@@RUNTIME_ROOT@@", str(self.output / "fresh-runtime"))
        resolved = resolved.replace("@@RUNTIME_ASSET_ROOT@@", str(self.runtime))
        self.assertEqual(Path(resolved).read_bytes(), b"not-a-source-file")
        self.assertEqual(planes["placement"], "runtime")

    def test_reexport_reads_changed_runtime_instead_of_trusting_old_hashes(self):
        first = self.export()
        self.assertEqual(first.returncode, 0, first.stderr)
        changed = self.original.replace(b"return 42", b"return 43")
        (self.runtime / "worker.py").write_bytes(changed)
        second = self.export()
        self.assertEqual(second.returncode, 0, second.stderr)
        manifest = json.loads((self.output / "manifests/source-map.json").read_text())
        row = next(row for row in manifest["files"] if row["destination"] == "worker.py")
        self.assertEqual(row["original_sha256"], digest(changed))

    def test_rejects_audit_paths_that_escape_the_release(self):
        self.write_audit("module_group_manifest.json", {"files": [{
            "file": "worker.py", "source_group": "policy",
            "proposed_checked_in_path": "../escaped.py", "generated_runtime_path": "worker.py",
        }]})
        result = self.export()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("relative", result.stderr.lower())
        self.assertFalse((self.base / "escaped.py").exists())


class AuditedRuntimeRoundtripTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("GAP_SOURCE_RUNTIME") and os.environ.get("GAP_SOURCE_AUDIT"),
                         "Set GAP_SOURCE_RUNTIME and GAP_SOURCE_AUDIT for the original-runtime audit")
    def test_every_audited_python_file_and_license_roundtrips(self):
        runtime = Path(os.environ["GAP_SOURCE_RUNTIME"]).resolve()
        audit = Path(os.environ["GAP_SOURCE_AUDIT"]).resolve()
        bindings = json.loads((audit / "portable_path_bindings.json").read_text())["bindings"]
        originals = {row["token"]: row["current_path"] for row in bindings}
        originals["RUNTIME_ROOT"] = str(runtime)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            result = subprocess.run([sys.executable, str(EXPORTER), "--runtime", str(runtime),
                                     "--audit", str(audit), "--output", str(output)],
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((output / "manifests/source-map.json").read_text())
            expected = json.loads((audit / "module_group_manifest.json").read_text())["files"]
            rows = {row["destination"]: row for row in manifest["files"]}
            self.assertGreaterEqual(len(expected), 100)
            for item in expected:
                row = rows[item["generated_runtime_path"]]
                restored = (output / row["source"]).read_text()
                for token in row["tokens"]:
                    self.assertIn(token, originals)
                    restored = restored.replace("@@" + token + "@@", originals[token])
                actual = (runtime / item["file"]).read_bytes()
                self.assertEqual(restored.encode(), actual, item["file"])
                compile(restored, item["file"], "exec")
                self.assertEqual(row["original_sha256"], digest(actual))
            for name in ("LICENSE", "NOTICE.md"):
                row = rows[name]
                self.assertEqual((output / row["source"]).read_bytes(), (runtime / name).read_bytes())


if __name__ == "__main__":
    unittest.main()

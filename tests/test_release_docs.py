"""Public documentation and source-package privacy boundaries; standard library only."""

import importlib.util
from pathlib import Path
import re
import unittest
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "release_package_docs", ROOT / "tools/release/make_source_package.py"
)
package = importlib.util.module_from_spec(spec)
spec.loader.exec_module(package)


class ReleaseDocumentationTests(unittest.TestCase):
    def setUp(self):
        self.documents = sorted(ROOT.glob("*.md")) + sorted((ROOT / "docs").rglob("*.md"))
        bc = ROOT / "applications/behavior_cloning"
        self.documents += [bc / "README.md"] + sorted((bc / "docs").glob("*.md"))

    def test_public_docs_have_no_private_artifact_paths(self):
        private_path = re.compile(r"/(?:media|home\d?)/[^\s`]+")
        for path in self.documents:
            with self.subTest(path=path.relative_to(ROOT)):
                text = path.read_text()
                self.assertIsNone(private_path.search(text))
                self.assertNotIn("Owner-Only Artifact Locations", text)

    def test_internal_planning_is_not_published_or_packaged(self):
        for name in ("docs/ROADMAP.md", "docs/OPEN_SOURCE_RELEASE_CHECKLIST.md",
                     "docs/RELEASE_ACCEPTANCE.md"):
            with self.subTest(name=name):
                self.assertFalse((ROOT / name).exists())
                self.assertFalse(package.should_copy(Path(name), False))
                self.assertFalse(package.should_copy(Path(name), True))
        self.assertTrue(package.should_copy(Path("tests/test_release_docs.py"), False))

    def test_public_docs_do_not_include_internal_acceptance_narrative(self):
        readme = (ROOT / "README.md").read_text()
        self.assertNotIn("Release preview:", readme)
        self.assertNotIn("docs/ROADMAP.md", readme)
        self.assertNotIn("docs/OPEN_SOURCE_RELEASE_CHECKLIST.md", readme)
        for path in self.documents:
            with self.subTest(path=path.relative_to(ROOT)):
                text = path.read_text()
                self.assertNotIn("RELEASE_ACCEPTANCE.md", text)
                self.assertNotIn("ThinkPad", text)
                self.assertNotIn("saved-image inspection", text)
                self.assertNotIn("one full-size RTX 3090", text)
                self.assertNotIn("Validation boundary:", text)
                self.assertNotIn("## Verified Workflows", text)

    def test_readme_method_figure_is_bundled(self):
        readme = (ROOT / "README.md").read_text()
        method = readme.split("## Method And Models\n", 1)[1].split("\n## ", 1)[0]
        figure = Path("docs/assets/nidar-pipeline.png")
        self.assertIn("![NIDAR pipeline:", method)
        self.assertIn("](" + figure.as_posix() + ")", method)
        self.assertNotIn("RGB -> STN pseudo-NIR", method)
        self.assertTrue(package.should_copy(figure, False))
        self.assertEqual((ROOT / figure).read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_third_party_stn_notice_is_shipped(self):
        for name in ("LICENSES/CS_STEREO_MIT.txt", "THIRD_PARTY_NOTICES.md"):
            self.assertTrue((ROOT / name).is_file())
            self.assertTrue(package.should_copy(Path(name), False))
        notice = (ROOT / "LICENSES/CS_STEREO_MIT.txt").read_text()
        self.assertIn("Copyright (c) 2019 Tiancheng Zhi", notice)
        self.assertIn("The above copyright notice and this permission notice", notice)

    def test_training_release_is_explicit_and_portable(self):
        for name in ("training/__init__.py", "training/data.py", "training/losses.py",
                     "training/prepare.py", "training/train.py", "training/config.yaml",
                     "training/sources.example.yaml", "tests/test_training.py", "docs/TRAINING.md",
                     "docs/TRAINING_DATA.md", "training/historical.py", "training/config_sparse.yaml",
                     "training/sources.legacy.example.yaml", "tests/test_historical_training.py"):
            self.assertTrue((ROOT / name).is_file())
            self.assertTrue(package.should_copy(Path(name), False))
            self.assertIsNone(re.search(r"/(?:media|home\d?)/", (ROOT / name).read_text()))
        self.assertFalse(package.should_copy(Path("training/private_experiment.yaml"), False))
        self.assertFalse(package.should_copy(Path("training/samples/frame.npz"), False))

    def test_local_document_links_and_anchors_resolve(self):
        for path in self.documents:
            text = path.read_text()
            links = re.findall(r"\[[^\]\n]*\]\(([^)\s]+)\)", text)
            links += re.findall(r'(?:href|src)="([^"]+)"', text)
            for link in links:
                url = urlsplit(link)
                if url.scheme or url.netloc:
                    continue
                target = path.parent / unquote(url.path) if url.path else path
                with self.subTest(path=path.relative_to(ROOT), link=link):
                    self.assertTrue(target.exists(), link)
                    if target.is_file() and target.suffix == ".md" and url.fragment:
                        headings = re.findall(r"^#{1,6}\s+(.+)$", target.read_text(), re.M)
                        anchors = {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-")
                                   for h in headings}
                        self.assertIn(unquote(url.fragment), anchors)

    def test_training_data_and_historical_scope_are_explicit(self):
        readme = (ROOT / "README.md").read_text()
        guide = (ROOT / "docs/TRAINING.md").read_text()
        data = (ROOT / "docs/TRAINING_DATA.md").read_text()
        self.assertIn("docs/TRAINING_DATA.md", readme)
        self.assertIn("Recovered Configuration Reference", guide)
        self.assertIn("lambda_intensity: 1.0", guide)
        self.assertIn("lambda_lidar: 0.5", guide)
        self.assertIn("valid_mask", data)
        self.assertIn("R*S", data)
        self.assertIn("I_hat", data)
        self.assertIn("historical-dense-v1", data)
        self.assertIn("sample-random-legacy", guide)
        self.assertIn("all-true", data)
        self.assertIn("last_inference.pth", guide)
        self.assertNotIn("does not implement this historical densification path", data)

    def test_frozen_release_and_progress_have_explicit_boundaries(self):
        readme = (ROOT / "README.md").read_text()
        release = (ROOT / "docs/RELEASE.md").read_text()
        self.assertTrue(package.should_copy(Path("docs/RELEASE.md"), False))
        self.assertIn("git clone https://github.com/Zjj587/NIDAR.git", readme)
        self.assertIn("git clone --branch v0.1.0", release)
        for label in ("Waymo:", "nuScenes:", "Public STN", "IRNet training:"):
            self.assertIn("- [x] " + label, readme)
        self.assertIn("- [x] Behavior Cloning (BC) research code:", readme)
        self.assertIn("- [x] BC reproduction workflow:", readme)
        self.assertIn("- [x] Simulator adapters:", readme)
        for label in ("IRNet improvements:", "Packaged UE5"):
            self.assertIn("- [ ] " + label, readme)
        self.assertNotIn("Frozen baseline:", readme)
        self.assertNotIn("Unchecked items are planned work", readme)
        self.assertIn("research demonstrations, not packaged workflows", release)
        self.assertIn("No improvement in R", release)
        self.assertIn("1390055c2c564d3276f29cc513b3ef3cdc355e40", release)

    def test_bc_preview_is_explicit_portable_and_packaged(self):
        root = ROOT / "applications/behavior_cloning"
        readme = (root / "README.md").read_text()
        self.assertIn("policy_downloads.json", readme)
        self.assertIn("Pretrained Robot Demo", readme)
        self.assertIn("not BC policy checkpoints", readme)
        self.assertIn("cd applications/behavior_cloning", readme)
        self.assertEqual(readme.count("--nidar-root ../.. --weights-root ../../weights"), 3)
        self.assertIn("first", readme)
        self.assertIn("--full-horizon", readme)
        sources = [root / name for name in (".gitignore", "LICENSE", "NOTICE", "README.md",
                   "requirements.txt", "requirements-simulator.txt", "SOURCE_PROVENANCE.json", "policy_weights.json", "policy_downloads.json",
                   "historical_protocol.json")]
        for folder, pattern in (("nidar_bc", "*.py"), ("tests", "test_*.py"),
                                ("docs", "*.md"), ("configs", "*.json")):
            sources += list((root / folder).glob(pattern))
        for path in sources:
            self.assertTrue(path.is_file())
            self.assertTrue(package.should_copy(path.relative_to(ROOT), False), str(path))
            self.assertIsNone(re.search(r"/(?:media|home\d?)/", path.read_text()))
        for name in ("private_config.json", "data/demo.npz", "weights/best.pt",
                     "runs/status.json", "logs/COMMAND_LOG.md", "vendor/mujoco.so"):
            self.assertFalse(package.should_copy(Path("applications/behavior_cloning") / name, False))
        environment = (root / "docs/ENVIRONMENT.md").read_text()
        self.assertIn("separate pinned setup guide", environment)
        self.assertIn("not assumed to support", environment)

    def test_simulator_preview_is_explicit_and_packaged(self):
        root = ROOT / "applications/simulators"
        readme = (root / "README.md").read_text()
        self.assertIn("source preview", readme)
        self.assertIn("not an RTX driver", readme)
        self.assertIn("not arbitrary Unreal projects", readme)
        self.assertIn("--signal r --remap waymo", readme)
        self.assertIn("not GT-error", readme)
        sources = [root / name for name in (".gitignore", "README.md", "NOTICE", "SOURCE_PROVENANCE.json")]
        for folder, pattern in (("nidar_sim", "*.py"), ("tests", "test_*.py"), ("docs", "*.md")):
            sources += list((root / folder).glob(pattern))
        for path in sources:
            self.assertTrue(path.is_file())
            self.assertTrue(package.should_copy(path.relative_to(ROOT), False), str(path))
            self.assertIsNone(re.search(r"/(?:media|home\d?)/", path.read_text()))
        for name in ("data/demo.ply", "data/capture.json", "outputs/summary.json", "scene.usd", "runtime/Unreal.so"):
            self.assertFalse(package.should_copy(Path("applications/simulators") / name, False))

    def test_training_example_matches_download_guide(self):
        guide = (ROOT / "docs/TRAINING.md").read_text()
        self.assertEqual(guide.count("--dataroot ./data/nuscenes_official"), 2)
        self.assertEqual(guide.count(".venv-nuscenes-export/bin/python"), 2)
        data = (ROOT / "docs/TRAINING_DATA.md").read_text()
        self.assertIn("uint8 conversion/resizing", data)
        self.assertIn("not a reliable measurement-validity mask", data)


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.campaign.content import ContentError, open_content


class ContentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "addons").mkdir()
        (self.root / "uqm.rmp").write_text(
            "# index\nslides.intro = STRTAB:base/intro.txt\nface = GFXRES:base/a.ani\n"
        )
        self.members = {
            "base.uqm": {"base/intro.txt": b"archive"},
            "hires2x.zip": {"hires2x/hires2x.rmp": b"face=GFXRES:addons/hires2x/a.ani"},
            "hires4x.zip": {
                "hires4x/hires4x.rmp": b"face=GFXRES:addons/hires4x/a.ani",
                "hires4x/a.ani": b"HD",
            },
            "3dovoice.zip": {"3dovoice/3dovoice.rmp": b"voice=CONVERSATION:base/a.txt:a/:a.ts"},
            "3dovideo.zip": {"3dovideo/3dovideo.rmp": b"slides.intro=3DOVID:missing.duk"},
        }
        for name in self.members:
            if name.endswith(".zip"):
                (self.root / "addons" / name).touch()
        archives = patch("src.campaign.content.ZipFile")
        self.addCleanup(archives.stop)
        self.opened = []

        def fixture(path):
            self.opened.append(path.name)
            archive = unittest.mock.MagicMock()
            archive.__enter__.return_value.read.side_effect = self.members[path.name].__getitem__
            return archive

        archives.start().side_effect = fixture

    def test_map_order_and_archive_mounts(self):
        with open_content(self.root) as content:
            self.assertEqual(content.scale, 4)
            self.assertEqual(content.lookup("voice", "CONVERSATION"), "base/a.txt:a/:a.ts")
            self.assertEqual(content.read(content.lookup("face", "GFXRES")), b"HD")
            self.assertEqual(self.opened, ["3dovoice.zip", "hires4x.zip"])
            self.assertEqual(content.text(content.lookup("slides.intro", "STRTAB")), "archive")

    def test_loose_overrides_and_two_times_fallback(self):
        (self.root / "addons/hires4x.zip").unlink()
        (self.root / "base").mkdir()
        (self.root / "base/intro.txt").write_bytes(b"loose")
        with open_content(self.root) as content:
            self.assertEqual(content.scale, 2)
            self.assertEqual(content.lookup("face", "GFXRES"), "addons/hires2x/a.ani")
            self.assertEqual(content.text("base/intro.txt"), "loose")
            self.assertNotIn("base.uqm", self.opened)

    def test_errors_stay_in_campaign(self):
        with open_content(self.root) as content:
            with self.assertRaises(ContentError):
                content.lookup("slides.intro", "3DOVID")
            for path in ("base/absent", "base/../../other", "base/C:/other", "base/..\\other"):
                with self.subTest(path=path), self.assertRaises(ContentError):
                    content.read(path)
        (self.root / "uqm.rmp").write_bytes(b"bad map")
        with self.assertRaises(ContentError):
            with open_content(self.root):
                self.fail("invalid map accepted")

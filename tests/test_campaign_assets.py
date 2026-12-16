import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from build_campaign_assets import campaign_datas
from src import const
from src.campaign.content import CONTENT_ROOT


class CampaignAssetTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.project = Path(temp.name)
        self.content = self.project / CONTENT_ROOT.relative_to(const.PROJECT_ROOT)

    def add(self, name, data=b""):
        path = self.content / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def test_campaign_packs_and_overrides_keep_the_loaders_paths(self):
        files = [
            self.add(name) for name in (
                "uqm.rmp", "base.uqm", "version", "addons/hires2x.zip", "addons/hires4x.zip",
                "addons/3domusic.zip", "addons/3dovoice.zip", "base/cutscene/ending/final.txt",
                "addons/3dovoice/spathi/spathi.ts",
            )
        ]
        for name in ("AUTHORS", "COPYING", "license.txt"):
            path = self.content.parent / name
            path.touch()
            files.append(path)
        files.append(self.add("base/cutscene/intro/intro.txt", b"loose"))
        self.add("base/nav/hyper.mod", b"same")
        self.add("addons/3dovoice/spathi/line.ogg", b"same")
        self.add("addons/3dovideo.zip")
        self.add("addons/unrelated.zip")
        self.add("base/desktop.ini")
        (self.content.parent / "uqm.exe").touch()

        with patch("build_campaign_assets.ZipFile") as archive:
            pack = archive.return_value.__enter__.return_value
            pack.namelist.return_value = [
                "base/cutscene/intro/intro.txt", "base/nav/hyper.mod", "3dovoice/spathi/line.ogg",
            ]
            pack.read.return_value = b"same"
            selected = campaign_datas(self.project)
        self.assertCountEqual(selected, [
            (str(path), str(path.parent.relative_to(self.project))) for path in files
        ])

    def test_loose_only_installation_keeps_two_times_fallback(self):
        files = [
            self.add("uqm.rmp"), self.add("base/cutscene/intro/intro.txt"),
            self.add("addons/hires2x/hires2x.rmp"), self.add("addons/hires2x/fonts/slides.fon/00041.png"),
        ]
        with patch("builtins.print"):
            selected = campaign_datas(self.project)
        self.assertCountEqual([Path(source) for source, _ in selected], files)

    def test_missing_optional_installation_warns_and_leaves_out_campaign(self):
        with patch("builtins.print") as warning:
            self.assertEqual(campaign_datas(self.project), [])
        self.assertIn("uqm.rmp", warning.call_args.args[0])

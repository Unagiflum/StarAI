"""The game's window carries StarAI's icon, the one its executables carry,
rather than pygame's."""

import ast
import inspect
import struct
import unittest
from pathlib import Path
from unittest import mock

import pygame

import src.const as const
from src import main

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPECS = ("StarAI.spec", "StarAI_CPUAI.spec", "StarAI_Train.spec")


def _ico_picture(path):
    """The one 24-bit picture in an .ico, as a surface."""
    data = path.read_bytes()
    _, _, count = struct.unpack("<HHH", data[:6])
    assert count == 1
    width, height, _, _, _, bits, _, offset = struct.unpack("<BBBBHHII", data[6:22])
    assert bits == 24
    row = ((width * 3 + 3) // 4) * 4
    pixels = data[offset + 40 : offset + 40 + row * height]
    surface = pygame.Surface((width, height))
    for y in range(height):
        for x in range(width):
            i = (height - 1 - y) * row + x * 3
            blue, green, red = pixels[i : i + 3]
            surface.set_at((x, y), (red, green, blue))
    return surface


class WindowIconTests(unittest.TestCase):
    def test_the_window_icon_is_the_executables_picture(self):
        icon = pygame.image.load(str(const.WINDOW_ICON_PATH))
        picture = _ico_picture(PROJECT_ROOT / "StarAI.ico")

        self.assertEqual(icon.get_size(), picture.get_size())
        for x in range(0, icon.get_width(), 7):
            for y in range(0, icon.get_height(), 7):
                self.assertEqual(icon.get_at((x, y))[:3], picture.get_at((x, y))[:3])

    def test_every_build_bundles_the_window_icon_and_carries_the_ico(self):
        relative = const.WINDOW_ICON_PATH.relative_to(PROJECT_ROOT)
        self.assertEqual(relative.parts[0], "src")
        for spec in SPECS:
            text = (PROJECT_ROOT / spec).read_text(encoding="utf-8")
            extensions = next(
                ast.literal_eval(node.value)
                for node in ast.walk(ast.parse(text))
                if isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id == "asset_extensions"
                    for target in node.targets
                )
            )
            self.assertIn(relative.suffix, extensions, spec)
            self.assertIn('icon=[str(project_root / "StarAI.ico")]', text, spec)

    def test_set_window_icon_gives_the_window_the_icon(self):
        with mock.patch("src.main.pygame.display.set_icon") as set_icon:
            main.set_window_icon()

        icon = set_icon.call_args.args[0]
        self.assertEqual(icon.get_size(), (120, 120))

    def test_a_missing_icon_leaves_pygames_and_the_game_running(self):
        with mock.patch("src.main.pygame.display.set_icon") as set_icon, mock.patch(
            "builtins.print"
        ):
            main.set_window_icon(PROJECT_ROOT / "no-such-icon.png")

        set_icon.assert_not_called()

    def test_the_icon_is_set_before_the_window_opens(self):
        # Some systems take a window's icon only before it opens.
        source = inspect.getsource(main.main)
        self.assertLess(
            source.index("set_window_icon()"),
            source.index("pygame.display.set_mode("),
        )


if __name__ == "__main__":
    unittest.main()

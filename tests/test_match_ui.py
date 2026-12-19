import os
import unittest
from types import SimpleNamespace
from unittest import mock


os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

pygame.init()
pygame.display.set_mode((1, 1))

import src.const as const
from src.Battle import battle
from src.Battle.battle_draw import (
    BAR_WIDTH,
    BattleDrawLayout,
    BattleDrawController,
    BattleDrawOptions,
    HUD_BADGE_GAP,
    HUD_BADGE_SIZE,
    HUD_COUNTDOWN_FIT_TEXT,
    HUD_COUNTDOWN_FONT_NAME,
    HudBadge,
    HUD_TOP_HEIGHT,
    RenderSnapshot,
    VIEWPORT_COLUMN_WIDTH,
    VIEWPORT_MARGIN,
    VIEWPORT_SIZE,
    _battle_timers,
    _timer_text,
    create_play_battle_layout,
    draw_battle,
    draw_battle_arena,
    hud_panel_rect,
)
from src.Menus.pick_ship import show_battle_countdown
from src.UI import battle_buttons, training_cue, ui
from src.UI.match_dialog import EndMatchDialog


def click(rect):
    return [
        pygame.event.Event(kind, button=1, pos=rect.center)
        for kind in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP)
    ]


class BattleButtonTests(unittest.TestCase):
    def test_labels_and_interaction_never_resize_or_move_either_button(self):
        buttons = battle_buttons.BattleButtons(const.SCREEN_WIDTH)
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT), pygame.SRCALPHA)
        pause, exit_rect = buttons.rects.values()
        original = (pause.copy(), exit_rect.copy())
        self.assertEqual(pause.size, exit_rect.size)
        arena = pygame.Rect(const.SCREEN_LEFT, 0, const.SCREEN_HEIGHT, const.SCREEN_HEIGHT)
        layout = create_play_battle_layout(arena)
        self.assertLess(pause.bottom, exit_rect.top)
        self.assertEqual(pause.left, exit_rect.left)
        for button in (pause, exit_rect):
            self.assertTrue(layout.player1_hud_rect.contains(button))
            self.assertLess(button.bottom, hud_panel_rect(layout.player1_hud_rect).top)
        font = battle_buttons.ui.uqm_font(27)
        with (
            mock.patch.object(battle_buttons.ui, "uqm_font", return_value=mock.Mock(wraps=font)) as get_font,
            mock.patch("pygame.mouse.get_pos", return_value=pause.center),
        ):
            for paused, held, label in (
                (False, False, "Pause (F1)"), (True, False, "Resume (F1)"), (True, True, "Resume (F1)")
            ):
                buttons.pressed = pygame.K_F1 if held else None
                screen.fill((0, 0, 0, 0))
                buttons.draw(screen, paused)
                self.assertEqual(get_font.return_value.render.call_args_list[-2:], [
                    mock.call(label, True, (0, 0, 0)), mock.call("Exit (F10)", True, (255, 255, 255))
                ])
                self.assertEqual(pygame.mask.from_surface(screen).get_bounding_rects(), list(original))
                self.assertGreater(screen.get_at((pause.left + 6, pause.top + 6)).g, battle_buttons.YELLOW[1])
                self.assertEqual(screen.get_at(pause.topleft).r < 200, held)

    def test_dragging_out_and_non_left_clicks_do_nothing(self):
        buttons = battle_buttons.BattleButtons(const.SCREEN_WIDTH)
        pause, exit_rect = buttons.rects.values()
        self.assertIsNone(buttons.handle_event(click(pause)[0]))
        self.assertIsNone(buttons.handle_event(click(exit_rect)[1]))
        self.assertIsNone(buttons.handle_event(click(pause)[1]))
        for event in click(exit_rect):
            event.button = 3
            self.assertIsNone(buttons.handle_event(event))


class BattleTimerTests(unittest.TestCase):
    def test_hour_padding_and_rollovers(self):
        self.assertEqual(_timer_text(0), " 00:00:00")
        self.assertEqual(_timer_text(3599), " 00:59:59")
        self.assertEqual(_timer_text(3600), " 01:00:00")
        self.assertEqual(_timer_text(100 * 3600), "100:00:00")

    def test_labels_and_digits_stay_aligned_at_both_sizes(self):
        for width in (1536, 800):
            pause = ui.top_corner_rect(width)
            room = round(width * const.SCREEN_LEFT / const.SCREEN_WIDTH) - pause.left - pause.right - 2
            block = _battle_timers(4, 100 * 3600 + 4, room)
            self.assertLessEqual(block.width, room)
            self.assertLessEqual(block.height, pause.height)
            self.assertEqual(block.size, _battle_timers(3, 3, room).size)
            height = block.height // 2
            rows = [block.subsurface(0, y, block.width, height) for y in (0, height)]
            self.assertEqual([row.get_bounding_rect().left for row in rows], [0, 0])
            # Skip the black outline extending from the hundreds digit.
            x = block.width // 2 + 2
            digits = [row.subsurface(x, 0, block.width - x, height) for row in rows]
            alpha = [pygame.image.tobytes(d, "RGBA")[3::4] for d in digits]
            self.assertTrue(any(alpha[0]))
            self.assertEqual(*alpha)
            self.assertNotEqual(*(pygame.image.tobytes(d, "RGB") for d in digits))

    def test_timers_downsample_outlined_text_once_per_clock_update(self):
        for room in (158, 81):
            _battle_timers.cache_clear()
            with mock.patch.object(
                pygame.transform, "smoothscale", wraps=pygame.transform.smoothscale
            ) as scale:
                block = _battle_timers(12, 34, room)
                self.assertIs(_battle_timers(12, 34, room), block)
            scale.assert_called_once()
            source, size = scale.call_args.args
            self.assertEqual(size, block.size)
            self.assertEqual(source.size, (4 * block.width, 4 * block.height))
            for top in (0, block.height // 2):
                row = block.subsurface(0, top, block.width, block.height // 2)
                pixels = [row.get_at((x, y)) for y in range(row.height) for x in range(row.width)]
                self.assertIn(pygame.Color("black"), pixels)
                self.assertTrue(any(0 < pixel.a < 255 for pixel in pixels))

    def test_only_fight_resets_at_ship_selection_and_both_freeze_on_pause(self):
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        sim = mock.Mock(world=[], key_states={}, frame_id=0)
        pilot = mock.Mock()
        pilot.is_ai_player.return_value = False
        pause, exit_rect = battle_buttons.button_rects(screen.width).values()

        def step(**kwargs):
            sim.frame_id += 1
            return {"needs_selection": sim.frame_id == 2}

        sim.step.side_effect = step
        with (
            mock.patch.object(battle, "BattleSimulation", return_value=sim),
            mock.patch.object(battle, "PresentationClock") as clock,
            mock.patch.object(battle, "draw_battle") as draw,
            mock.patch.object(battle, "confirm_end_match", return_value=True),
            mock.patch("src.Menus.pick_ship.run"),
            mock.patch("src.Menus.pick_ship.show_battle_countdown"),
            mock.patch("pygame.event.get", side_effect=([], [], [], click(pause), click(exit_rect))),
        ):
            clock.return_value.tick.side_effect = (0,) + (1 / const.FPS,) * 4
            battle.run(screen, mock.Mock(), mock.Mock(), ai_manager=pilot)

        self.assertEqual([
            (call.kwargs["frame_id"], call.kwargs["fight_start_frame"])
            for call in draw.call_args_list
        ], [(1, 0), (2, 2), (3, 2), (3, 2)])


class ResumeCountdownTests(unittest.TestCase):
    def test_countdown_refreshes_the_training_corner_over_a_frozen_battle(self):
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        buttons = battle_buttons.BattleButtons(screen.width)
        corner = ui.top_corner_rect(screen.width, right=True)
        background = screen.copy()
        background.fill("white", corner)
        session = mock.Mock()
        session.cue.side_effect = [("Training:", "Orz"), None]
        frames = []

        def capture():
            frames.append(pygame.image.tobytes(screen.subsurface(corner), "RGB"))

        with (
            mock.patch.object(training_cue.training_session, "current", return_value=session),
            mock.patch("pygame.display.flip", side_effect=capture),
            mock.patch("pygame.mouse.set_pos"),
        ):
            show_battle_countdown(screen, steps=2, step_time=0, background=background, buttons=buttons)
        self.assertTrue(any(frames[0]))
        self.assertFalse(any(frames[1]))

    def test_exit_and_pause_are_available_during_resume_countdown(self):
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        buttons = battle_buttons.BattleButtons(screen.get_width())
        pause, exit_rect = buttons.rects.values()
        ask = mock.Mock(side_effect=(False, True))
        with mock.patch("pygame.event.get", side_effect=[
            click(exit_rect), click(pause), [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_F10)]
        ]):
            for expected in (pygame.K_F1, pygame.K_F10):
                self.assertEqual(show_battle_countdown(
                    screen, steps=1, step_time=2, buttons=buttons, on_exit=ask), expected)
        self.assertEqual(ask.call_count, 2)

    def test_translucent_overlay_preserves_the_battle_frame(self):
        screen = pygame.Surface((320, 180))
        background = pygame.Surface(screen.get_size())
        background.fill((100, 120, 140))
        fake_clock = SimpleNamespace(
            tick=mock.Mock(return_value=1.0), reset=mock.Mock()
        )

        with (
            mock.patch(
                "src.Menus.pick_ship.PresentationClock", return_value=fake_clock
            ),
            mock.patch("src.Menus.pick_ship.pygame.mouse.set_pos") as set_pos,
            mock.patch("src.Menus.pick_ship.pygame.event.get", return_value=[]),
            mock.patch("src.Menus.pick_ship.pygame.display.flip"),
        ):
            show_battle_countdown(
                screen,
                steps=1,
                step_time=0.5,
                background=background,
                overlay_alpha=128,
            )

        pixel = screen.get_at((0, 0))[:3]
        self.assertTrue(48 <= pixel[0] <= 50)
        self.assertTrue(58 <= pixel[1] <= 60)
        self.assertTrue(68 <= pixel[2] <= 70)
        set_pos.assert_not_called()

    def test_zero_step_countdown_leaves_mouse_in_place(self):
        screen = pygame.Surface((320, 180))

        with (
            mock.patch("src.Menus.pick_ship.PresentationClock"),
            mock.patch("src.Menus.pick_ship.pygame.mouse.set_pos") as set_pos,
        ):
            show_battle_countdown(screen, steps=0, step_time=0.5)

        set_pos.assert_not_called()


class EndMatchDialogTests(unittest.TestCase):
    def setUp(self):
        self.screen = pygame.Surface((800, 600))
        self.dialog = EndMatchDialog(self.screen)

    def test_confirm_and_cancel_buttons_return_their_decisions(self):
        confirm = pygame.event.Event(
            pygame.MOUSEBUTTONDOWN,
            button=1,
            pos=self.dialog.confirm_button.rect.center,
        )
        cancel = pygame.event.Event(
            pygame.MOUSEBUTTONDOWN,
            button=1,
            pos=self.dialog.cancel_button.rect.center,
        )

        self.assertIsNone(self.dialog.handle_event(confirm))
        self.assertEqual(self.dialog.focus, "confirm")
        self.assertIs(self.dialog.handle_event(confirm), True)
        self.assertIsNone(self.dialog.handle_event(cancel))
        self.assertIs(self.dialog.handle_event(cancel), False)
        self.assertEqual(self.dialog.confirm_button.text, "Yes")
        self.assertEqual(self.dialog.cancel_button.text, "No")

    def test_panel_is_opaque_and_background_is_darkened(self):
        first_background = pygame.Surface(self.screen.get_size())
        first_background.fill((255, 0, 0))
        second_background = pygame.Surface(self.screen.get_size())
        second_background.fill((0, 0, 255))
        sample = (
            self.dialog.panel_rect.left + 12,
            self.dialog.panel_rect.top + 12,
        )

        self.dialog.draw(self.screen, first_background)
        first_panel_pixel = self.screen.get_at(sample)
        outside_pixel = self.screen.get_at((0, 0))[:3]
        self.dialog.draw(self.screen, second_background)
        second_panel_pixel = self.screen.get_at(sample)

        self.assertEqual(first_panel_pixel, second_panel_pixel)
        self.assertLess(outside_pixel[0], 255)


class BattleHudLayoutTests(unittest.TestCase):
    def _empty_snapshot(self, ships=(), live_ships=()):
        return RenderSnapshot(
            stars=(),
            planets=(),
            thrust_markers=(),
            asteroids=(),
            abilities=(),
            ships=tuple(ships),
            effects=(),
            live_ships=tuple(live_ships),
        )

    def _ship(self, player):
        return SimpleNamespace(
            player=player,
            name=f"Ship {player}",
            position=[500.0 + player * 100, 500.0],
            previous_position=[500.0 + player * 100, 500.0],
            current_hp=8,
            max_hp=10,
            current_energy=5,
            max_energy=10,
            boarded_marines=(),
            limpets_attached=0,
        )

    def test_shared_controller_does_not_flip_display(self):
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        arena_rect = pygame.Rect(
            const.SCREEN_LEFT,
            0,
            const.SCREEN_HEIGHT,
            const.SCREEN_HEIGHT,
        )

        with (
            mock.patch("src.Battle.battle_draw._render_world_to_surface"),
            mock.patch("src.Battle.battle_draw.pygame.display.flip") as flip,
        ):
            BattleDrawController().draw(
                screen,
                [],
                create_play_battle_layout(arena_rect),
                (255, 255, 255),
                mock.Mock(),
                options=BattleDrawOptions(draw_huds=False),
            )

        flip.assert_not_called()

    def test_shared_controller_draws_supplied_play_arena_and_huds(self):
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        screen.fill((20, 20, 20))
        arena_rect = pygame.Rect(
            const.SCREEN_LEFT,
            0,
            const.SCREEN_HEIGHT,
            const.SCREEN_HEIGHT,
        )

        with mock.patch("src.Battle.battle_draw._render_world_to_surface"):
            BattleDrawController().draw(
                screen,
                [],
                create_play_battle_layout(arena_rect),
                (255, 255, 255),
                mock.Mock(),
                options=BattleDrawOptions(draw_instructions=False),
            )

        self.assertEqual(screen.get_at(arena_rect.center)[:3], (0, 0, 0))
        self.assertNotEqual(screen.get_at((285, 300))[:3], (20, 20, 20))
        self.assertNotEqual(screen.get_at((1250, 300))[:3], (20, 20, 20))
        # Above the panels the sidebars are left as they were.
        self.assertEqual(screen.get_at((285, 100))[:3], (20, 20, 20))

    def test_shared_controller_draws_arena_into_non_play_rect(self):
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        unchanged = (20, 21, 22)
        marker = (1, 2, 3)
        screen.fill(unchanged)
        arena_rect = pygame.Rect(
            const.SCREEN_WIDTH - const.SCREEN_HEIGHT,
            0,
            const.SCREEN_HEIGHT,
            const.SCREEN_HEIGHT,
        )

        def fake_render(surface, *args, **kwargs):
            pygame.draw.rect(
                surface,
                marker,
                pygame.Rect(const.SCREEN_LEFT + 10, 10, 20, 20),
            )

        with mock.patch(
            "src.Battle.battle_draw._render_world_to_surface",
            side_effect=fake_render,
        ):
            BattleDrawController().draw(
                screen,
                [],
                BattleDrawLayout(
                    arena_rect=arena_rect,
                    player1_hud_rect=None,
                    player2_hud_rect=None,
                ),
                (255, 255, 255),
                mock.Mock(),
                options=BattleDrawOptions(draw_huds=False),
            )

        self.assertEqual(screen.get_at((arena_rect.left + 10, 10))[:3], marker)
        self.assertEqual(screen.get_at((const.SCREEN_LEFT + 10, 10))[:3], unchanged)

    def test_hud_panel_is_clipped_to_supplied_rect(self):
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        unchanged = (13, 14, 15)
        screen.fill(unchanged)
        hud_rect = pygame.Rect(40, 50, 320, 120)
        layout = BattleDrawLayout(
            arena_rect=pygame.Rect(0, 0, 1, 1),
            player1_hud_rect=hud_rect,
            player2_hud_rect=None,
        )

        BattleDrawController().draw(
            screen,
            self._empty_snapshot(),
            layout,
            (255, 255, 255),
            mock.Mock(),
            options=BattleDrawOptions(draw_arena=False),
        )

        self.assertNotEqual(
            screen.get_at((hud_rect.left + 1, hud_rect.top + 1))[:3],
            unchanged,
        )
        self.assertEqual(
            screen.get_at((hud_rect.centerx, hud_rect.bottom + 5))[:3],
            unchanged,
        )
        self.assertEqual(
            screen.get_at((hud_rect.right + 5, hud_rect.centery))[:3],
            unchanged,
        )

    def test_live_hud_features_render_into_arbitrary_supplied_rect(self):
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        unchanged = (11, 12, 13)
        screen.fill(unchanged)
        hud_rect = pygame.Rect(410, 300, 320, 640)
        ship = self._ship(1)
        layout = BattleDrawLayout(
            arena_rect=pygame.Rect(0, 0, 1, 1),
            player1_hud_rect=hud_rect,
            player2_hud_rect=None,
        )

        with mock.patch("src.Battle.battle_draw._render_world_to_surface"):
            BattleDrawController().draw(
                screen,
                self._empty_snapshot(ships=(ship,), live_ships=(ship,)),
                layout,
                (255, 255, 255),
                mock.Mock(),
                options=BattleDrawOptions(draw_arena=False),
            )

        hud_content_width = BAR_WIDTH * 2 + VIEWPORT_COLUMN_WIDTH
        draw_x_offset = (hud_rect.width - hud_content_width) // 2
        viewport_left = hud_rect.left + draw_x_offset + BAR_WIDTH + VIEWPORT_MARGIN
        viewport_top = hud_panel_rect(hud_rect).top + HUD_TOP_HEIGHT
        hp_x = hud_rect.left + draw_x_offset + 2
        hp_y = viewport_top + VIEWPORT_SIZE - 2

        self.assertEqual(
            screen.get_at((viewport_left, viewport_top))[:3],
            const.HUD_VIEWPORT_BORDER,
        )
        self.assertEqual(screen.get_at((hp_x, hp_y))[:3], const.HUD_BAR_BORDER)
        self.assertEqual(
            screen.get_at((hud_rect.left - 1, hud_rect.top + 1))[:3],
            unchanged,
        )

    def test_draw_battle_wrapper_flips_once(self):
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))

        with (
            mock.patch("src.Battle.battle_draw.BattleDrawController.draw"),
            mock.patch("src.Battle.battle_draw.pygame.display.flip") as flip,
        ):
            draw_battle(
                screen,
                [],
                pygame.Rect(
                    const.SCREEN_LEFT,
                    0,
                    const.SCREEN_HEIGHT,
                    const.SCREEN_HEIGHT,
                ),
                (255, 255, 255),
                mock.Mock(),
            )

        flip.assert_called_once_with()

    def test_draw_battle_arena_wrapper_delegates_without_flipping(self):
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        arena_rect = pygame.Rect(
            const.SCREEN_LEFT,
            0,
            const.SCREEN_HEIGHT,
            const.SCREEN_HEIGHT,
        )
        controller = mock.Mock()

        with (
            mock.patch(
                "src.Battle.battle_draw.BattleDrawController",
                return_value=controller,
            ),
            mock.patch("src.Battle.battle_draw.pygame.display.flip") as flip,
        ):
            draw_battle_arena(
                screen,
                [],
                arena_rect,
                (255, 255, 255),
                mock.Mock(),
                interp_t=0.25,
            )

        args, kwargs = controller.draw.call_args
        layout = args[2]
        options = kwargs["options"]
        self.assertEqual(layout.arena_rect, arena_rect)
        self.assertIsNone(layout.player1_hud_rect)
        self.assertIsNone(layout.player2_hud_rect)
        self.assertFalse(options.draw_huds)
        self.assertEqual(options.interp_t, 0.25)
        flip.assert_not_called()

    def test_panels_hang_from_the_middle_with_controls_top_left_and_training_top_right(self):
        from src.Battle.battle_draw import HUD_DIVIDER_WIDTH

        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        session = mock.Mock()
        session.cue.return_value = ("Training:", "Orz")
        with (
            mock.patch("src.Battle.battle_draw._render_world_to_surface"),
            mock.patch("src.Battle.battle_draw.pygame.display.flip"),
            mock.patch(
                "src.UI.training_cue.training_session.current", return_value=session
            ),
        ):
            draw_battle(
                screen,
                [],
                pygame.Rect(
                    const.SCREEN_LEFT,
                    0,
                    const.SCREEN_HEIGHT,
                    const.SCREEN_HEIGHT,
                ),
                (255, 255, 255),
                mock.Mock(),
            )

        panel = hud_panel_rect(pygame.Rect(0, 0, const.SCREEN_LEFT, const.SCREEN_HEIGHT))
        divider_y = const.SCREEN_HEIGHT // 2 - HUD_DIVIDER_WIDTH // 2
        self.assertEqual(screen.get_at((5, divider_y))[:3], const.HUD_VIEWPORT_BORDER)
        self.assertNotEqual(screen.get_at((285, 300))[:3], (0, 0, 0))
        self.assertEqual(screen.get_at((285, panel.top - 5))[:3], (0, 0, 0))

        def white_in(rect):
            return any(
                screen.get_at((x, y))[:3] == (255, 255, 255)
                for x in range(rect.left, rect.right)
                for y in range(rect.top, rect.bottom)
            )

        pause, exit_rect = battle_buttons.button_rects(screen.get_width()).values()
        self.assertEqual(screen.get_at((pause.left + 8, pause.top + 8))[:3], battle_buttons.YELLOW)
        self.assertFalse(white_in(pause))
        self.assertEqual(screen.get_at((exit_rect.left + 8, exit_rect.top + 8))[:3], battle_buttons.RED)
        self.assertTrue(white_in(exit_rect))
        self.assertFalse(white_in(pygame.Rect(15, const.SCREEN_HEIGHT - 45, 200, 30)))
        session.poll.assert_called_once()
        corner = ui.top_corner_rect(screen.width, right=True)
        self.assertEqual(corner.top, pause.top)
        self.assertLess(corner.bottom, panel.top)
        # Downsampling the outlined letters slightly darkens even their brightest pixels.
        label = screen.subsurface(corner.left, corner.top, corner.width // 2, corner.height)
        blue = pygame.mask.from_threshold(label, training_cue.CUE_COLOR, (8, 8, 8, 255))
        self.assertGreater(blue.count(), 0)

    def test_campaign_battle_fits_both_fleet_panels_on_the_small_surface(self):
        from src.Battle.fleet_hud import FleetDisplay

        screen = pygame.Surface((800, 500))
        fleets = {1: FleetDisplay(draw_formation=lambda surface, rect: surface.fill("green", rect)),
                  2: FleetDisplay(draw_formation=lambda surface, rect: surface.fill("blue", rect))}
        arena = pygame.Rect(const.SCREEN_LEFT, 0, const.SCREEN_HEIGHT, const.SCREEN_HEIGHT)
        with (
            mock.patch("src.Battle.battle_draw._render_world_to_surface"),
            mock.patch("src.Battle.battle_draw.pygame.display.flip"),
            mock.patch("src.Battle.battle_draw.draw_training_cue"),
        ):
            draw_battle(screen, [], arena, (255, 255, 255), mock.Mock(), fleets=fleets)
        # Smooth scaling can round a saturated component down a few levels.
        left, right = screen.get_at((75, 420)), screen.get_at((725, 420))
        self.assertGreater(left.g, 248)
        self.assertGreater(right.b, 248)
        self.assertEqual((left.r, left.b, right.r, right.g), (0, 0, 0, 0))

    def test_controller_badge_renders_at_the_right_of_the_heading(self):
        from src.Battle.battle_draw import controller_badge_rect

        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        hud_rect = pygame.Rect(40, 50, 320, 900)
        layout = BattleDrawLayout(
            arena_rect=pygame.Rect(0, 0, 1, 1),
            player1_hud_rect=hud_rect,
            player2_hud_rect=None,
        )

        with mock.patch("src.Battle.battle_draw.draw_controller_icon") as draw_icon:
            BattleDrawController().draw(
                screen,
                self._empty_snapshot(),
                layout,
                (255, 255, 255),
                mock.Mock(),
                options=BattleDrawOptions(
                    draw_arena=False,
                    hud_badges={1: HudBadge("coded")},
                ),
            )

        badge = controller_badge_rect(hud_panel_rect(hud_rect))
        content_right = hud_rect.left + (hud_rect.width + BAR_WIDTH * 2 + VIEWPORT_COLUMN_WIDTH) // 2
        self.assertEqual(badge.right, content_right)
        draw_icon.assert_called_once()
        _, icon_rect, controller, _ = draw_icon.call_args.args
        self.assertEqual(controller, "coded")
        self.assertTrue(badge.contains(icon_rect))
        self.assertEqual(screen.get_at((badge.right - 1, badge.centery))[:3], const.P1_COLOR)

    def test_every_player_type_gets_its_pictogram(self):
        from src.Battle.battle_draw import controller_badge_rect, draw_hud_badge

        for kind in ("default", "user", "coded", "original", "human"):
            with self.subTest(kind=kind):
                screen = pygame.Surface((300, 100))
                hud_rect = pygame.Rect(0, 0, 300, 100)
                with mock.patch(
                    "src.Battle.battle_draw.draw_controller_icon"
                ) as draw_icon, mock.patch(
                    "src.Battle.battle_draw._render_hud_badge_text"
                ) as render_text:
                    draw_hud_badge(screen, hud_rect, 2, HudBadge(kind))

                self.assertEqual(draw_icon.call_args.args[2], kind)
                render_text.assert_not_called()
                badge = controller_badge_rect(hud_rect)
                self.assertEqual(screen.get_at((badge.right - 1, badge.centery))[:3], const.P2_COLOR)

    def test_the_heading_and_controller_fit_inside_their_own_bevel(self):
        from src.Battle.battle_draw import (
            HUD_HEADING_HEIGHT,
            HUD_HEADING_PLATE_HEIGHT,
            HUD_HEADING_TOP,
            HUD_PANEL_BEVEL,
            controller_badge_rect,
        )

        hud_rect = pygame.Rect(0, 0, const.SCREEN_LEFT, const.SCREEN_HEIGHT)
        badge = controller_badge_rect(hud_rect)
        self.assertGreaterEqual(HUD_HEADING_TOP, HUD_PANEL_BEVEL)
        self.assertGreaterEqual(badge.top, HUD_HEADING_TOP)
        self.assertLessEqual(badge.bottom, HUD_HEADING_TOP + HUD_HEADING_HEIGHT)
        self.assertEqual(
            HUD_HEADING_TOP + HUD_HEADING_HEIGHT, HUD_HEADING_PLATE_HEIGHT - HUD_PANEL_BEVEL
        )

    def test_the_viewport_has_matching_space_above_and_below(self):
        from src.Battle.battle_draw import HUD_DIVIDER_WIDTH, HUD_HEADING_PLATE_HEIGHT

        screen, hud_rect = self._drawn_hud(self._ship(1))
        top = hud_panel_rect(hud_rect).top + HUD_HEADING_PLATE_HEIGHT
        bottom = hud_rect.centery - HUD_DIVIDER_WIDTH // 2
        border_rows = [
            y
            for y in range(top, bottom)
            if screen.get_at((hud_rect.centerx, y))[:3] == const.HUD_VIEWPORT_BORDER
        ]
        self.assertTrue(border_rows)
        self.assertEqual(border_rows[-1] + 1 - border_rows[0], VIEWPORT_SIZE)
        self.assertEqual(border_rows[0] - top, bottom - (border_rows[-1] + 1))

    def test_the_ship_name_is_centred_in_the_heading_between_its_badges(self):
        from src.Battle.battle_draw import HUD_HEADING_HEIGHT, controller_badge_rect

        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        hud_rect = pygame.Rect(0, 0, const.SCREEN_LEFT, const.SCREEN_HEIGHT)
        ship = self._ship(1)
        ship.name = "Androsynth"
        layout = BattleDrawLayout(
            arena_rect=pygame.Rect(0, 0, 1, 1),
            player1_hud_rect=hud_rect,
            player2_hud_rect=None,
        )
        with mock.patch("src.Battle.battle_draw._render_world_to_surface"):
            BattleDrawController().draw(
                screen,
                self._empty_snapshot(ships=(ship,), live_ships=(ship,)),
                layout,
                (255, 255, 255),
                mock.Mock(),
                options=BattleDrawOptions(draw_arena=False),
            )

        draw_x_offset = (hud_rect.width - BAR_WIDTH * 2 - VIEWPORT_COLUMN_WIDTH) // 2
        viewport_centre = draw_x_offset + BAR_WIDTH + VIEWPORT_MARGIN + VIEWPORT_SIZE // 2
        panel = hud_panel_rect(hud_rect)
        badge = controller_badge_rect(panel)
        white = [
            (x, y)
            for x in range(draw_x_offset + 35, badge.left)
            for y in range(panel.top, panel.top + HUD_HEADING_HEIGHT)
            if screen.get_at((x, y))[:3] == (255, 255, 255)
        ]
        self.assertTrue(white)
        xs = [x for x, _ in white]
        self.assertLessEqual(abs((min(xs) + max(xs)) / 2 - viewport_centre), 2)
        self.assertLess(max(xs), badge.left)

    def test_every_ship_name_fits_the_heading_at_one_scale(self):
        from src.Battle.battle_draw import (
            HUD_TEXT_OUTLINE,
            _heading_name_room,
            _name_scale,
        )
        from src.Objects.Ships.catalog import SHIP_DEFINITIONS
        from src.resources import STARCON_FONT, default_assets

        font = default_assets().bitmap_font(STARCON_FONT)
        width, height = _heading_name_room()
        scales = {_name_scale(name) for name in SHIP_DEFINITIONS}
        self.assertEqual(len(scales), 1)
        scale = scales.pop()
        sizes = [
            font.render(name, (255, 255, 255), scale, HUD_TEXT_OUTLINE).get_size()
            for name in SHIP_DEFINITIONS
        ]
        widest = max(w for w, _ in sizes)
        tallest = max(h for _, h in sizes)
        self.assertLessEqual(widest, width)
        self.assertLessEqual(tallest, height)
        # As large as fits: the widest name or the letters fill the room.
        self.assertTrue(widest >= width - 1 or tallest >= height - 1)
        # A name longer than any ship's is set smaller rather than overflow.
        long_name = "A Name Longer Than Any Ship's"
        long_scale = _name_scale(long_name)
        self.assertLess(long_scale, scale)
        self.assertLessEqual(
            font.render(long_name, (255, 255, 255), long_scale, HUD_TEXT_OUTLINE).get_width(),
            width,
        )

    def test_the_status_light_sits_in_the_heading_over_the_crew_bar(self):
        from src.Battle.battle_draw import (
            HUD_HEADING_HEIGHT,
            HUD_HEADING_TOP,
            _draw_heading_indicator,
        )

        panel = pygame.Surface((288, 300))
        ship = SimpleNamespace(hud_indicator_color=(0, 255, 0), hud_indicator_size=35, hud_indicator_gap=3)

        right = _draw_heading_indicator(panel, ship, 7)

        self.assertEqual(right, 7 + 35)
        middle = HUD_HEADING_TOP + HUD_HEADING_HEIGHT // 2
        self.assertEqual(panel.get_at((7 + 17, middle))[:3], (0, 255, 0))
        self.assertEqual(panel.get_at((7 + 17, HUD_HEADING_TOP + HUD_HEADING_HEIGHT + 2))[:3], (0, 0, 0))
        self.assertEqual(panel.get_at((7 + 17, HUD_HEADING_TOP - 2))[:3], (0, 0, 0))
        plain = SimpleNamespace()
        self.assertEqual(_draw_heading_indicator(panel, plain, 7), 7)

    def test_countdown_badge_uses_monospaced_three_digit_fit(self):
        from src.Battle.battle_draw import draw_hud_badge

        screen = pygame.Surface((100, 100))
        with mock.patch(
            "src.Battle.battle_draw._render_hud_badge_text",
            return_value=pygame.Surface((1, 1), pygame.SRCALPHA),
        ) as render_text:
            draw_hud_badge(
                screen,
                pygame.Rect(0, 0, 100, 100),
                1,
                HudBadge("countdown", 99),
            )

        render_text.assert_called_once_with(
            "99",
            (255, 255, 255),
            max_font_size=18,
            font_name=HUD_COUNTDOWN_FONT_NAME,
            fit_text=HUD_COUNTDOWN_FIT_TEXT,
        )

    def test_countdown_font_size_is_stable_and_fits_three_digits(self):
        from src.Battle.battle_draw import _render_hud_badge_text

        three_digits = _render_hud_badge_text(
            "150",
            (255, 255, 255),
            font_name=HUD_COUNTDOWN_FONT_NAME,
            fit_text=HUD_COUNTDOWN_FIT_TEXT,
        )
        two_digits = _render_hud_badge_text(
            "99",
            (255, 255, 255),
            font_name=HUD_COUNTDOWN_FONT_NAME,
            fit_text=HUD_COUNTDOWN_FIT_TEXT,
        )

        available_size = HUD_BADGE_SIZE - 2 * 4
        self.assertLessEqual(three_digits.get_width(), available_size)
        self.assertLessEqual(three_digits.get_height(), available_size)
        self.assertEqual(three_digits.get_height(), two_digits.get_height())

    def test_countdown_numerals_remain_vertically_centered(self):
        from src.Battle.battle_draw import draw_hud_badge

        radius = HUD_BADGE_SIZE // 2
        center_y = HUD_BADGE_GAP + radius
        painted_centers = []
        for value in (150, 99, 1, 0):
            screen = pygame.Surface((100, 100))
            draw_hud_badge(
                screen,
                pygame.Rect(0, 0, 100, 100),
                1,
                HudBadge("countdown", value),
            )
            text_rows = [
                y
                for y in range(screen.get_height())
                if any(
                    (
                        (pixel := screen.get_at((x, y))).r
                        == pixel.g
                        == pixel.b
                        and pixel.r > 0
                    )
                    for x in range(screen.get_width())
                )
            ]
            painted_centers.append((min(text_rows) + max(text_rows)) / 2)

        self.assertEqual(painted_centers, [center_y] * 4)

    def test_badge_centers_visible_text_vertically(self):
        from src.Battle.battle_draw import draw_hud_badge

        screen = pygame.Surface((100, 100))
        rendered = pygame.Surface((9, 13), pygame.SRCALPHA)
        rendered.fill((255, 255, 255, 255), pygame.Rect(2, 1, 5, 7))

        with mock.patch(
            "src.Battle.battle_draw._render_hud_badge_text",
            return_value=rendered,
        ):
            draw_hud_badge(
                screen,
                pygame.Rect(0, 0, 100, 100),
                1,
                HudBadge("countdown", 5),
            )

        radius = HUD_BADGE_SIZE // 2
        center_y = HUD_BADGE_GAP + radius
        text_rows = [
            y
            for y in range(screen.get_height())
            if any(
                screen.get_at((x, y))[:3] == (255, 255, 255)
                for x in range(screen.get_width())
            )
        ]
        self.assertEqual((min(text_rows) + max(text_rows)) / 2, center_y)

    def _drawn_hud(self, ship):
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        hud_rect = pygame.Rect(0, 0, const.SCREEN_LEFT, const.SCREEN_HEIGHT)
        layout = BattleDrawLayout(
            arena_rect=pygame.Rect(0, 0, 1, 1),
            player1_hud_rect=hud_rect,
            player2_hud_rect=None,
        )
        with mock.patch("src.Battle.battle_draw._render_world_to_surface"):
            BattleDrawController().draw(
                screen,
                self._empty_snapshot(ships=(ship,), live_ships=(ship,)),
                layout,
                (255, 255, 255),
                mock.Mock(),
                options=BattleDrawOptions(draw_arena=False),
            )
        return screen, hud_rect

    def test_the_heading_ship_view_and_captains_name_are_raised_plates(self):
        from src.Battle.battle_draw import (
            HUD_DIVIDER_WIDTH,
            HUD_HEADING_PLATE_HEIGHT,
            HUD_PANEL_BEVEL,
            hud_panel_fill,
        )
        from src.Battle.captain_window import window_height

        ship = self._ship(1)
        ship.captain_name = "Decker"
        screen, hud_rect = self._drawn_hud(ship)
        panel = hud_panel_rect(hud_rect)
        fill = hud_panel_fill(1)
        divider_top = hud_rect.centery - HUD_DIVIDER_WIDTH // 2
        heading = pygame.Rect(panel.left, panel.top, panel.width, HUD_HEADING_PLATE_HEIGHT)
        ship_view = pygame.Rect(panel.left, heading.bottom, panel.width, divider_top - heading.bottom)
        strip = pygame.Rect(
            panel.left,
            divider_top + HUD_DIVIDER_WIDTH + window_height(panel.width),
            panel.width,
            0,
        )
        strip.height = panel.bottom - strip.top
        brightness = lambda point: sum(screen.get_at(point)[:3])

        for plate in (heading, ship_view, strip):
            with self.subTest(plate=plate):
                middle_x, middle_y = plate.centerx, plate.top + HUD_PANEL_BEVEL
                inside_y = plate.bottom - HUD_PANEL_BEVEL - 1
                # Lit along the top and left, shaded along the bottom and
                # right, the plate's own colour within.
                self.assertGreater(brightness((middle_x, plate.top)), sum(fill))
                self.assertGreater(brightness((plate.left, plate.centery)), sum(fill))
                self.assertLess(brightness((middle_x, plate.bottom - 1)), sum(fill))
                self.assertLess(brightness((plate.right - 1, plate.centery)), sum(fill))
                self.assertEqual(screen.get_at((plate.left + HUD_PANEL_BEVEL, inside_y))[:3], fill)
                # Strongest at the outside.
                self.assertGreater(brightness((middle_x, plate.top)), brightness((middle_x, middle_y - 1)))
                self.assertLess(brightness((middle_x, plate.bottom - 1)), brightness((middle_x, inside_y + 1)))

        # The name lies within the strip's edges.
        white_rows = [
            y
            for y in range(strip.top, strip.bottom)
            if any(screen.get_at((x, y))[:3] == (255, 255, 255) for x in range(strip.left, strip.right))
        ]
        self.assertTrue(white_rows)
        self.assertGreaterEqual(min(white_rows), strip.top + HUD_PANEL_BEVEL)
        self.assertLess(max(white_rows), strip.bottom - HUD_PANEL_BEVEL)

    def test_the_plates_edges_leave_the_bars_clear_and_the_panel_fits_its_sidebar(self):
        from src.Battle.battle_draw import HUD_PANEL_BEVEL
        from src.Battle.status_bar import StatusBar
        from src.Objects.Ships.catalog import SHIP_DEFINITIONS

        hud_rect = pygame.Rect(0, 0, const.SCREEN_LEFT, const.SCREEN_HEIGHT)
        content_left = (hud_rect.width - BAR_WIDTH * 2 - VIEWPORT_COLUMN_WIDTH) // 2
        self.assertGreater(content_left, HUD_PANEL_BEVEL)
        highest = max(
            StatusBar.calculate_height(value)
            for definition in SHIP_DEFINITIONS.values()
            for value in (definition.max_hp, definition.max_energy)
        )
        panel = hud_panel_rect(hud_rect, max(highest, VIEWPORT_SIZE))
        self.assertTrue(hud_rect.contains(panel))

    def test_the_plates_are_the_players_colour_over_black(self):
        from src.Battle.battle_draw import hud_panel_fill

        for player, colour in ((1, const.P1_COLOR), (2, const.P2_COLOR)):
            backing = pygame.Surface((1, 1))
            tint = pygame.Surface((1, 1))
            tint.fill(colour)
            tint.set_alpha(const.HUD_PANEL_ALPHA)
            backing.blit(tint, (0, 0))
            for got, want in zip(hud_panel_fill(player), backing.get_at((0, 0))[:3]):
                self.assertLessEqual(abs(got - want), 1)


class EmbossedPlateTests(unittest.TestCase):
    def test_a_plate_is_lit_above_and_left_and_shaded_below_and_right(self):
        from src.UI import ui

        surface = pygame.Surface((40, 30))
        colour = (40, 100, 120)
        ui.draw_embossed(surface, (5, 5, 30, 20), colour, 3)
        brightness = lambda point: sum(surface.get_at(point)[:3])

        self.assertEqual(surface.get_at((0, 0))[:3], (0, 0, 0))
        self.assertEqual(surface.get_at((20, 15))[:3], colour)
        for ring in range(3):
            with self.subTest(ring=ring):
                self.assertGreater(brightness((20, 5 + ring)), sum(colour))
                self.assertGreater(brightness((5 + ring, 15)), sum(colour))
                self.assertLess(brightness((20, 24 - ring)), sum(colour))
                self.assertLess(brightness((34 - ring, 15)), sum(colour))
        self.assertGreater(brightness((20, 5)), brightness((20, 7)))
        self.assertLess(brightness((20, 24)), brightness((20, 22)))
        # The corners where lit meets shaded split on the diagonal.
        self.assertEqual(surface.get_at((34, 5)), surface.get_at((20, 5)))
        self.assertEqual(surface.get_at((34, 6)), surface.get_at((34, 15)))
        self.assertEqual(surface.get_at((5, 24)), surface.get_at((5, 15)))
        self.assertEqual(surface.get_at((6, 24)), surface.get_at((20, 24)))

    def test_a_plate_too_small_for_its_edges_is_still_drawn(self):
        from src.UI import ui

        surface = pygame.Surface((10, 10))
        ui.draw_embossed(surface, (2, 2, 3, 3), (90, 90, 90), 4)
        ui.draw_embossed(surface, (0, 0, 0, 0), (90, 90, 90), 4)
        self.assertNotEqual(surface.get_at((3, 3))[:3], (0, 0, 0))


class BattlePopupFontTests(unittest.TestCase):
    """The countdown, the pause and the end-match prompt are set in UQM's
    StarCon font, not pygame's."""

    def _no_pygame_font(self):
        return mock.patch(
            "pygame.font.SysFont", side_effect=AssertionError("pygame's font")
        )

    def _white(self, screen):
        return any(
            screen.get_at((x, y))[:3] == (255, 255, 255)
            for x in range(0, screen.get_width(), 2)
            for y in range(0, screen.get_height(), 2)
        )

    def test_the_countdown_is_in_starcon(self):
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        with (
            self._no_pygame_font(),
            mock.patch("src.Menus.pick_ship.PresentationClock"),
            mock.patch("src.Menus.pick_ship.pygame.mouse.set_pos"),
            mock.patch("src.Menus.pick_ship.pygame.event.get", return_value=[]),
            mock.patch("src.Menus.pick_ship.pygame.display.flip"),
        ):
            show_battle_countdown(screen, steps=1, step_time=0)
        self.assertTrue(self._white(screen))

    def test_the_pause_is_in_starcon(self):
        from src.Battle.battle_draw import _draw_pause_overlay

        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        with self._no_pygame_font():
            _draw_pause_overlay(screen)
        self.assertTrue(self._white(screen))

    def test_the_end_match_prompt_is_in_starcon(self):
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        with self._no_pygame_font():
            dialog = EndMatchDialog(screen)
            dialog.draw(screen, pygame.Surface(screen.get_size()))
        self.assertTrue(self._white(screen))
        for button in (dialog.confirm_button, dialog.cancel_button):
            with self.subTest(button=button.text):
                self.assertLessEqual(
                    dialog.button_font.size(button.text)[0], button.rect.width
                )


class BattleResumeFlowTests(unittest.TestCase):
    def test_controller_badges_are_passed_to_battle_draw(self):
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        simulation = mock.Mock()
        simulation.world = []
        simulation.border_rect = pygame.Rect(0, 0, 10, 10)
        simulation.border_color = (255, 255, 255)
        simulation.player1 = mock.Mock()
        simulation.player2 = mock.Mock()
        simulation.entry = None
        simulation.aftermath = None
        simulation.frame_id = 0
        simulation.key_states = {}
        simulation.running = True
        simulation.state.return_value = {"needs_selection": False}
        simulation.step.return_value = {"needs_selection": False}
        fake_clock = SimpleNamespace(
            tick=mock.Mock(side_effect=(1 / const.FPS, 1 / const.FPS)),
            reset=mock.Mock(),
        )
        manager = mock.Mock()
        manager.actions_for_frame.return_value = {}
        manager.status_for_player.side_effect = lambda player: {
            1: SimpleNamespace(kind="user"),
            2: SimpleNamespace(kind="coded"),
        }[player]
        repository = mock.Mock()
        model_cache = mock.Mock()
        exit_key = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_F10)

        with (
            mock.patch("src.Battle.battle.BattleSimulation", return_value=simulation),
            mock.patch(
                "src.Battle.battle.PilotRepository",
                return_value=repository,
            ),
            mock.patch("src.Battle.battle.game_pilot_cache", return_value=model_cache),
            mock.patch(
                "src.Battle.battle.BattleAIManager",
                return_value=manager,
            ) as manager_cls,
            mock.patch("src.Battle.battle.reset_ai_player_inputs"),
            mock.patch("src.Battle.battle.PresentationClock", return_value=fake_clock),
            mock.patch("src.Battle.battle.confirm_end_match", return_value=True),
            mock.patch(
                "src.Battle.battle.pygame.event.get",
                side_effect=([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)], [exit_key]),
            ),
            mock.patch("src.Battle.battle.pygame.event.clear"),
            mock.patch("src.Battle.battle.draw_battle") as draw,
        ):
            fleet1, fleet2 = [mock.Mock()], [mock.Mock(), mock.Mock()]
            battle.run(
                screen,
                mock.Mock(),
                mock.Mock(),
                fleet1,
                fleet2,
                player1_ai=True,
                player2_ai=True,
            )

        self.assertEqual(draw.call_args.kwargs["fleets"], {1: fleet1, 2: fleet2})
        self.assertEqual(draw.call_args.kwargs["hud_badges"], {
            1: HudBadge("user"),
            2: HudBadge("coded"),
        })
        model_cache.refresh.assert_called_once_with(
            repository,
            sources=manager.pilot_sources.return_value,
        )
        self.assertIs(
            manager_cls.call_args.kwargs["model_cache"],
            model_cache,
        )

    def test_pausing_and_resuming_sound_after_the_battle_falls_silent(self):
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        simulation = mock.Mock()
        simulation.world = []
        simulation.key_states = {}
        simulation.running = True
        simulation.state.return_value = {}
        fake_clock = SimpleNamespace(
            tick=mock.Mock(return_value=1 / const.FPS),
            reset=mock.Mock(),
        )
        f1 = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_F1)
        exit_key = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_F10)
        order = mock.Mock()
        simulation.audio = order.audio
        sounds = order.sounds

        with (
            mock.patch("src.Battle.battle.BattleSimulation", return_value=simulation),
            mock.patch("src.Battle.battle.PresentationClock", return_value=fake_clock),
            # The prompt F10 opens sounds for itself.
            mock.patch("src.Battle.battle.confirm_end_match", return_value=True),
            mock.patch(
                "src.Battle.battle.pygame.event.get",
                side_effect=([f1], [f1], [exit_key]),
            ),
            mock.patch("src.Battle.battle.pygame.event.clear"),
            mock.patch("src.Battle.battle.draw_battle"),
            mock.patch("src.Menus.pick_ship.show_battle_countdown"),
        ):
            battle.run(screen, mock.Mock(), mock.Mock(), menu_sound_manager=sounds)

        calls = [call for call in order.mock_calls if call[0] in ("audio.pause", "sounds.play_sound")]
        self.assertEqual(
            calls,
            [
                mock.call.audio.pause(),
                mock.call.sounds.play_sound("move"),
                mock.call.sounds.play_sound("move"),
                mock.call.audio.pause(),
            ],
        )

    def test_canceling_exit_while_paused_stays_paused_until_resume_is_clicked(self):
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        simulation = mock.Mock(world=[], key_states={})
        pause, exit_rect = battle_buttons.button_rects(screen.get_width()).values()
        with (
            mock.patch.object(battle, "BattleSimulation", return_value=simulation),
            mock.patch.object(battle, "confirm_end_match", side_effect=(False, True)) as confirm,
            mock.patch("pygame.event.get", side_effect=(
                click(pause), click(exit_rect), click(pause), click(exit_rect),
            )),
            mock.patch.object(battle, "draw_battle") as draw,
            mock.patch("src.Menus.pick_ship.show_battle_countdown") as countdown,
        ):
            battle.run(screen, mock.Mock(), mock.Mock())

        self.assertEqual([c.kwargs["is_paused"] for c in draw.call_args_list], [True, True, False])
        self.assertEqual(confirm.call_count, 2)
        simulation.step.assert_not_called()
        countdown.assert_called_once()
        simulation.audio.unpause.assert_called_once()
        simulation.audio.stop_music.assert_called_once()

    def test_interrupted_warp_is_not_advanced_twice_in_one_display_frame(self):
        from src.campaign.controls import CampaignExit

        sim = mock.Mock(world=[], key_states={})
        sim.step.return_value = {"needs_selection": False}
        pilot = mock.Mock()
        pilot.is_ai_player.return_value = False
        pilot.actions_for_frame.side_effect = [{}, {}]
        encounter = mock.Mock(warp_frame=100)
        encounter.request_exit.side_effect = CampaignExit

        def interrupt(simulation):
            encounter.warp_frame = None
            return False

        encounter.advance_warp.side_effect = interrupt
        with (
            mock.patch.object(battle, "BattleSimulation", return_value=sim),
            mock.patch.object(battle, "PresentationClock") as clock,
            mock.patch.object(battle, "draw_battle"),
            mock.patch("pygame.event.get", side_effect=[[], [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_F10)]]),
            self.assertRaises(CampaignExit),
        ):
            clock.return_value.tick.return_value = 1 / const.FPS
            battle.run(pygame.Surface((800, 500)), mock.Mock(), mock.Mock(),
                       ai_manager=pilot, encounter=encounter)
        self.assertEqual(sim.step.call_count, 2)
        encounter.advance_warp.assert_called_once_with(sim)

    def test_warp_suppresses_both_ai_actions_and_human_taps_without_stopping_opponent(self):
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        sim = mock.Mock(world=[], key_states={pygame.K_TAB: False})
        sim._binding_for_key.return_value = (1, "action1")
        sim.step.return_value = {"needs_selection": False}
        pilot = mock.Mock()
        pilot.is_ai_player.return_value = False
        pilot.actions_for_frame.return_value = {1: {"action1": True}, 2: {"thrust": True}}
        encounter = mock.Mock(warp_frame=0)
        encounter.advance_warp.return_value = True
        encounter.next_round.return_value = None
        tap = [pygame.event.Event(kind, key=pygame.K_TAB) for kind in (pygame.KEYDOWN, pygame.KEYUP)]
        with (
            mock.patch.object(battle, "BattleSimulation", return_value=sim),
            mock.patch("pygame.event.get", side_effect=[tap]),
        ):
            battle.run(screen, mock.Mock(), mock.Mock(), ai_manager=pilot, encounter=encounter)
        sim.step.assert_called_once_with(actions={1: {}, 2: {"thrust": True}}, key_changes=[])
        encounter.next_round.assert_called_once()

    def test_declined_campaign_exit_preserves_the_fight_and_escape_reaches_the_pilot(self):
        from src.campaign.controls import CampaignExit

        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        sim = mock.Mock(world=[], key_states={})
        sim.step.return_value = {"needs_selection": False}
        encounter = mock.Mock(warp_frame=None)
        encounter.request_exit.side_effect = (None, CampaignExit)
        exit_key = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_F10)
        escape = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)
        with (
            mock.patch.object(battle, "BattleSimulation", return_value=sim),
            mock.patch.object(battle, "confirm_end_match") as melee_exit,
            mock.patch.object(battle, "draw_battle"),
            mock.patch("pygame.event.get", side_effect=([exit_key], [escape], [exit_key])),
            mock.patch("src.Menus.pick_ship.show_battle_countdown") as countdown,
            self.assertRaises(CampaignExit),
        ):
            battle.run(screen, mock.Mock(), mock.Mock(), encounter=encounter)
        melee_exit.assert_not_called()
        encounter.start_warp.assert_called_once_with(sim)
        self.assertEqual(encounter.request_exit.call_count, 2)
        countdown.assert_called_once()
        sim.audio.unpause.assert_called_once()
        encounter.next_round.assert_not_called()
        sim.select_next_round.assert_not_called()

    def test_canceling_exit_does_not_step_or_redraw_before_countdown(self):
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        simulation = mock.Mock()
        simulation.world = []
        simulation.border_rect = pygame.Rect(0, 0, 10, 10)
        simulation.border_color = (255, 255, 255)
        simulation.player1 = mock.Mock()
        simulation.player2 = mock.Mock()
        simulation.entry = None
        simulation.aftermath = None
        simulation.frame_id = 0
        simulation.key_states = {}
        simulation.running = True
        simulation.state.return_value = {}
        fake_clock = SimpleNamespace(
            tick=mock.Mock(return_value=1 / const.FPS),
            reset=mock.Mock(),
        )
        exit_key = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_F10)

        with (
            mock.patch("src.Battle.battle.BattleSimulation", return_value=simulation),
            mock.patch("src.Battle.battle.PresentationClock", return_value=fake_clock),
            mock.patch(
                "src.Battle.battle.confirm_end_match", side_effect=(False, True)
            ),
            mock.patch(
                "src.Battle.battle.pygame.event.get",
                side_effect=([exit_key], [exit_key]),
            ),
            mock.patch("src.Battle.battle.pygame.event.clear"),
            mock.patch("src.Battle.battle.draw_battle") as draw,
            mock.patch("src.Menus.pick_ship.show_battle_countdown") as countdown,
        ):
            battle.run(screen, mock.Mock(), mock.Mock())

        simulation.step.assert_not_called()
        draw.assert_not_called()
        countdown.assert_called_once()

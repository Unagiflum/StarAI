import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pygame
from src.Menus import display_settings, game_settings, pick_fleet
from src.UI import menu_keys, ui, ui_button
from src.UI.loading_screen import (
    preload_assets,
    show_loading_progress,
    wait_with_progress,
)
from src.UI.training_cue import draw_training_cue, quit_game
from src.audio import initialize_pygame_audio
from src.configuration import DisplaySettingsRepository, GameSettingsRepository
from src.frame_timing import PresentationClock
from src.resources import default_assets
from src.training.torch_backend import TORCH_AVAILABLE
import src.const as const

_WARNING_VISIBLE_SECONDS = 5.0
_WARNING_FADE_SECONDS = 2.0
_WARNING_TOTAL_SECONDS = _WARNING_VISIBLE_SECONDS + _WARNING_FADE_SECONDS
# The startup loading bar's shares, roughly as the time each takes: the
# assets up to the first mark, importing PyTorch up to the second, then
# the pilots. Importing PyTorch takes a few seconds, far longer the first
# time after a restart.
_ASSETS_UNTIL = 0.65
_TORCH_UNTIL = 0.95
_TORCH_EXPECTED_SECONDS = 4.0


def apply_saved_display_settings():
    settings = DisplaySettingsRepository(
        const.DISPLAY_JSON_PATH, const.DEFAULT_DISPLAY
    ).load()
    const.apply_display_settings(settings)
    return settings


def apply_saved_game_settings():
    settings = GameSettingsRepository(
        const.GAME_JSON_PATH, const.DEFAULT_KEYS, const.DEFAULT_GAMEPLAY
    ).load()
    const.apply_game_settings(settings)
    return settings


def check_default_pilots():
    """Load every Default pilot the game carries (spec D12); raise naming
    the first that fails, so a broken release fails the smoke test."""
    from src.training.contracts import SHIP_TYPE_CATALOG_ORDER
    from src.training.model_loader import load_inference_model
    from src.training.model_registry import PilotRepository, has_weights

    repository = PilotRepository(const.DEFAULT_PILOTS_PATH, const.MODELS_PATH)
    for ship in SHIP_TYPE_CATALOG_ORDER:
        pilot = repository.default_pilot(ship)
        if not pilot.exists:
            continue
        if not has_weights(pilot):
            raise RuntimeError(f"{ship}'s Default pilot has no weights")
        try:
            load_inference_model(pilot, device_choice="cpu")
        except Exception as exc:
            raise RuntimeError(f"{ship}'s Default pilot failed to load: {exc}") from exc


def preload_pilots(screen):
    """Import PyTorch and load every stored pilot behind the loading bar, so
    no battle pauses for them; battles reload only what training saves
    later. A failure here leaves the battles to try, and fly the coded AI
    for pilots that won't load."""
    if not TORCH_AVAILABLE:
        return
    try:
        from src.training import torch_backend

        torch = wait_with_progress(
            screen,
            torch_backend.get_torch,
            _ASSETS_UNTIL,
            _TORCH_UNTIL,
            _TORCH_EXPECTED_SECONDS,
        )
        if torch is None:
            return
        from src.training.model_loader import game_pilot_cache
        from src.training.model_registry import PilotRepository

        game_pilot_cache().refresh(
            PilotRepository(const.DEFAULT_PILOTS_PATH, const.MODELS_PATH),
            progress_callback=lambda loaded, total: show_loading_progress(
                screen,
                _TORCH_UNTIL + (1.0 - _TORCH_UNTIL) * loaded / total,
            ),
        )
    except Exception:
        traceback.print_exc()


def check_release_build(name):
    """Fail the Windows build if its own checks would be ineligible at release."""
    from importlib.util import find_spec

    if name == "StarAI":
        if TORCH_AVAILABLE or find_spec("numpy") is not None:
            raise RuntimeError("The plain release must exclude Torch and NumPy")
        return
    if name not in ("StarAI_CPUAI", "StarAI_Train") or not TORCH_AVAILABLE:
        raise RuntimeError(f"Expected an AI release with Torch, got {name}")
    from src.training import torch_backend
    from src.training.ppo import trainer

    if bool(torch_backend.require_torch().version.cuda) != (name == "StarAI_Train"):
        raise RuntimeError(f"Wrong Torch build for {name}")
    if trainer._bundled_source_fingerprint() == trainer.game_fingerprint():
        raise RuntimeError(
            "Packaged checks would stay local. Check the release manifest, embedded "
            "source identity, packaged assets and simulation dependencies."
        )


def package_smoke_test(release=None):
    """Exercise packaged resources and dynamic imports without opening a window."""
    const.initialize_user_data()
    apply_saved_game_settings()
    apply_saved_display_settings()
    log_path = const.USER_DATA_ROOT / "smoke-test-error.log"
    try:
        if release is not None:
            check_release_build(release)
        pygame.init()
        pygame.display.set_mode((1, 1))
        initialize_pygame_audio()

        asset_errors = default_assets().preload_all()
        if asset_errors:
            failures = "\n".join(
                f"[{error.category}] {error.name}: {error.message} ({error.path})"
                for error in asset_errors
            )
            raise RuntimeError(f"Packaged assets failed to load:\n{failures}")
        pygame.image.load(str(const.WINDOW_ICON_PATH))

        from src.Objects.Ships.catalog import ABILITY_DEFINITIONS, SHIP_DEFINITIONS
        from src.Objects.Ships.registry import get_ability_class, get_ship_class
        if TORCH_AVAILABLE:
            from src.training.ppo import service, trainer

            if not callable(service.run_schedule) or not callable(trainer.open_pool):
                raise RuntimeError("pilot training entry points are unavailable")
            check_default_pilots()

        for ship_name in SHIP_DEFINITIONS:
            get_ship_class(ship_name)
        for ability_name in ABILITY_DEFINITIONS:
            get_ability_class(ability_name)
    except Exception:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(traceback.format_exc(), encoding="utf-8")
        return 1
    finally:
        pygame.quit()

    if log_path.exists():
        log_path.unlink()
    return 0


def _build_warning_surface(asset_errors):
    """Build a transparent surface summarising preload failures."""
    font = ui.uqm_font(int(const.SCREEN_HEIGHT * 0.03))
    title_font = ui.uqm_font(int(const.SCREEN_HEIGHT * 0.04))

    count = len(asset_errors)
    categories = sorted({error.category for error in asset_errors})
    lines = [
        f"Warning: {count} asset{'s' if count != 1 else ''} failed to load.",
        f"Categories: {', '.join(categories)}",
        "Some objects may appear as colored shapes.",
    ]

    padding = 16
    rendered = [title_font.render(lines[0], True, (255, 200, 100))]
    rendered.extend(font.render(line, True, (220, 220, 220)) for line in lines[1:])

    width = max(r.get_width() for r in rendered) + padding * 2
    height = sum(r.get_height() + 4 for r in rendered) + padding * 2
    surface = pygame.Surface((width, height), pygame.SRCALPHA)
    pygame.draw.rect(
        surface,
        (20, 0, 0, 200),
        surface.get_rect(),
        border_radius=8,
    )
    pygame.draw.rect(
        surface,
        (255, 80, 80, 180),
        surface.get_rect(),
        2,
        border_radius=8,
    )
    y = padding
    for r in rendered:
        surface.blit(r, (padding, y))
        y += r.get_height() + 4
    return surface


def handle_menu_selection(
    menu_callable,
    screen,
    menu_sound_manager=None,
    audio_service=None,
    presentation_clock=None,
):
    """Handle the selected menu item."""
    if menu_callable is None:
        quit_game(screen, menu_sound_manager)
        return
    try:
        menu_callable(
            screen=screen,
            menu_sound_manager=menu_sound_manager,
            audio_service=audio_service,
        )
    finally:
        if presentation_clock is not None:
            presentation_clock.set_multiplier(const.VIDEO_FPS_MULTIPLIER)


def main_menu_items(training_available=TORCH_AVAILABLE):
    items = [("Play Game", pick_fleet.run)]
    if training_available:
        from src.Menus import train_pilots

        items.append(("Train AI", train_pilots.run))
    items.extend(
        (
            ("Game Settings", game_settings.run),
            ("Display Settings", display_settings.run),
            ("Quit", None),
        )
    )
    return items


def set_window_icon(path=None):
    """Give the game's window StarAI's icon in place of pygame's, before
    the window opens: some systems take an icon only then."""
    try:
        pygame.display.set_icon(pygame.image.load(str(path or const.WINDOW_ICON_PATH)))
    except (pygame.error, OSError) as error:
        print(f"Could not load the window icon: {error}")


def main():
    # Create writable per-user copies of the bundled configuration defaults.
    const.initialize_user_data()
    apply_saved_game_settings()
    apply_saved_display_settings()

    # Initialize Pygame
    pygame.init()
    audio_service = initialize_pygame_audio()

    set_window_icon()
    screen = pygame.display.set_mode((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
    pygame.display.set_caption("StarAI")
    clock = PresentationClock(const.FPS, const.VIDEO_FPS_MULTIPLIER)

    # Preload all assets, then the pilots, before anything else renders.
    asset_errors = preload_assets(screen, default_assets(), until=_ASSETS_UNTIL)
    preload_pilots(screen)
    if asset_errors:
        for error in asset_errors:
            print(
                f"Asset load failed [{error.category}] {error.name}: "
                f"{error.message}  ({error.path})"
            )

    warning_surface = _build_warning_surface(asset_errors) if asset_errors else None
    warning_elapsed_seconds = 0.0

    menu_sound_manager = ui.SoundManager(audio_service=audio_service)
    menu_sound_manager.load_sounds()
    menu_sound_manager.set_volume(0.30)

    background = ui.load_background(
        const.MAIN_BG_PATH,
        const.SCREEN_WIDTH,
        const.SCREEN_HEIGHT,
    )

    # Create menu buttons
    button_width = int(0.3 * const.SCREEN_WIDTH)
    button_height = int(0.0625 * const.SCREEN_HEIGHT)
    start_y = int(const.SCREEN_HEIGHT * 0.35)
    y_spacing = int(0.075 * const.SCREEN_HEIGHT)

    menu_items = main_menu_items()
    # The menu's text is in UQM's StarCon font, but the training cue's.
    title_font = ui.uqm_font(int(const.SCREEN_HEIGHT * 0.15))
    button_font = ui.uqm_font(int(const.SCREEN_HEIGHT * 0.05))

    buttons = []
    for i, (text, menu_callable) in enumerate(menu_items):
        button = ui_button.Button(
            x=int(const.SCREEN_WIDTH // 2 - button_width // 2),
            y=start_y + i * y_spacing,
            width=button_width,
            height=button_height,
            text=text,
            callback=lambda selected=menu_callable: handle_menu_selection(
                selected,
                screen,
                menu_sound_manager=menu_sound_manager,
                audio_service=audio_service,
                presentation_clock=clock,
            ),
            bg_color=ui.MAIN_BUTTON_COLOR,
            hover_color=ui.MAIN_BUTTON_COLOR_HI,
        )
        buttons.append(button)
    # Either player's keys move one focus up and down the buttons; Action 1
    # uses the one it is on.
    focus = menu_keys.MenuFocus(
        {button.text: button.rect for button in buttons}, buttons[0].text
    )
    buttons_by_text = {button.text: button for button in buttons}

    while True:
        elapsed_seconds = clock.tick()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                quit_game(screen, menu_sound_manager)
                continue
            command = focus.handle(event, menu_sound_manager)
            if command is not None:
                if command[0] == menu_keys.SELECT:
                    menu_sound_manager.play_sound(ui.SUCCESS_SOUND)
                    buttons_by_text[command[1]].callback()
                    # Input Keys may have changed them.
                    focus.reload_keys()
                continue
            # Handle button events
            for button in buttons:
                button.handle_event(event, menu_sound_manager)
            if event.type == pygame.MOUSEBUTTONDOWN:
                focus.reload_keys()

        # Draw everything
        if background:
            screen.blit(background, (0, 0))
        else:
            screen.fill(ui.BG_COLOR)

        # Draw title
        ui.draw_title(
            screen,
            "StarAI",
            y_pos=const.SCREEN_HEIGHT // 6,
            font=title_font,
        )

        # Draw buttons
        for button in buttons:
            button.draw(screen, button_font)
        focus.draw(screen)

        # Draw fading warning overlay if assets failed to load.
        if (
            warning_surface is not None
            and warning_elapsed_seconds < _WARNING_TOTAL_SECONDS
        ):
            if warning_elapsed_seconds < _WARNING_VISIBLE_SECONDS:
                alpha = 255
            else:
                fade_progress = (
                    warning_elapsed_seconds - _WARNING_VISIBLE_SECONDS
                ) / _WARNING_FADE_SECONDS
                alpha = max(0, int(255 * (1.0 - fade_progress)))
            overlay = warning_surface.copy()
            overlay.set_alpha(alpha)
            x = (const.SCREEN_WIDTH - overlay.get_width()) // 2
            y = const.SCREEN_HEIGHT - overlay.get_height() - 20
            screen.blit(overlay, (x, y))
            warning_elapsed_seconds += elapsed_seconds

        draw_training_cue(screen)
        pygame.display.flip()


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    if "--smoke-test" in sys.argv:
        release = next((arg.split("=", 1)[1] for arg in sys.argv if arg.startswith("--release=")), None)
        sys.exit(package_smoke_test(release))
    main()

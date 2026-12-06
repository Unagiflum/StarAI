"""Guarded PyTorch access for optional training builds.

Future training code should import PyTorch through this module. The lightweight
StarAI build intentionally excludes torch, so direct ``import torch`` statements
elsewhere can break startup.
"""

from __future__ import annotations

from importlib.util import find_spec


_TORCH_NOT_LOADED = object()
_torch = _TORCH_NOT_LOADED
# Preserve the inexpensive startup/menu capability flag without importing the
# very large runtime package. The actual import happens in ``get_torch``.
try:
    TORCH_AVAILABLE = find_spec("torch") is not None
except (ImportError, OSError, ValueError):
    TORCH_AVAILABLE = False
DEVICE_AUTO = "auto"
DEVICE_CPU = "cpu"
DEVICE_GPU = "gpu"
DEVICE_CHOICES = (DEVICE_AUTO, DEVICE_CPU, DEVICE_GPU)


class TorchUnavailableError(RuntimeError):
    """Raised when training functionality is used without PyTorch installed."""


def get_torch():
    """Load and return torch on first model-side use, or None if unavailable."""
    global _torch
    if _torch is _TORCH_NOT_LOADED:
        try:
            import torch
        except (ImportError, OSError):
            _torch = None
        else:
            _torch = torch
    return _torch


_game_threads: int | None = None


def share_cpu_with_training(training: bool) -> None:
    """Run the game's pilots on one thread while training runs in the
    background, leaving it the rest of the CPU; otherwise on as many as
    torch chose. For the game's process only: training sets its own."""
    global _game_threads
    torch = get_torch()
    if torch is None:
        return
    if _game_threads is None:
        _game_threads = torch.get_num_threads()
    torch.set_num_threads(1 if training else _game_threads)


def require_torch():
    """Return torch or raise a clear error for optional-training boundaries."""
    torch = get_torch()
    if torch is None:
        raise TorchUnavailableError("PyTorch is required for AI training")
    return torch


def preferred_device():
    """Return the best PyTorch device, preferring CUDA when available."""
    torch = get_torch()
    if torch is None:
        return None
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cuda_available() -> bool:
    """Return whether the active PyTorch install can use CUDA."""
    torch = get_torch()
    return bool(torch is not None and torch.cuda.is_available())


def training_device(choice: str | None = DEVICE_AUTO):
    """Resolve a user-facing training device choice to a torch device."""
    torch = get_torch()
    if torch is None:
        return None
    choice = (choice or DEVICE_AUTO).lower()
    if choice == DEVICE_AUTO:
        return preferred_device()
    if choice == DEVICE_CPU:
        return torch.device("cpu")
    if choice == DEVICE_GPU:
        if not torch.cuda.is_available():
            raise RuntimeError("GPU PyTorch is not available")
        return torch.device("cuda")
    raise ValueError(f"Unsupported training device: {choice}")


def training_device_key(choice: str | None = DEVICE_AUTO) -> str:
    """Return a stable cache key for a resolved training device."""
    device = training_device(choice)
    if device is None:
        return DEVICE_CPU
    return DEVICE_GPU if str(device).startswith("cuda") else DEVICE_CPU

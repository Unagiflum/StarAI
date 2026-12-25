"""Release-only checks. Run in a fresh interpreter so a stale DLL can be replaced."""
import argparse
import os
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
REQUIRED = {
    "test_complete_fight",
    "test_deployments_stop_independently_and_match_all_fields",
    "test_copy_observations_and_expert_labels_are_byte_exact",
    "test_unconfirmed_vector_reductions_use_the_regular_opponent",
}
GROUPED = {
    "test_group_matches_single_decisions_and_cancellation",
    "test_grouped_opponent_preserves_each_sampling_mode_and_rng",
    "test_vector_groups_match_blas_for_both_network_modes_and_short_tail",
}


def require_parity(suite):
    """The general suite allows an absent accelerator. Releases cannot."""
    names = {test.id().rsplit(".", 1)[-1] for test in suite}
    missing = (REQUIRED | GROUPED) - names
    if missing:
        raise RuntimeError(f"Missing native parity checks: {sorted(missing)}")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.expectedFailures or result.testsRun != len(names):
        raise RuntimeError("Native fight parity checks failed or did not run")
    for test, reason in result.skipped:
        if (test.id().rsplit(".", 1)[-1] not in GROUPED
                or reason != "Installed CPU or BLAS uses a different reduction order"):
            raise RuntimeError(f"Required native parity check skipped: {test.id()} ({reason})")


def check(probe):
    from src.training.ppo import identity, native_manifest

    if identity.rollout_library() is None:
        raise RuntimeError(identity.loaded().fallback or "accelerator unavailable")
    native_manifest.bundle(ROOT)
    if not probe:
        sys.path.insert(0, str(ROOT / "tests"))
        from test_ppo_native import ParityTests

        require_parity(unittest.defaultTestLoader.loadTestsFromTestCase(ParityTests))
    identity.require_current()
    print(f"Verified C++ PPO accelerator ABI {native_manifest.ABI} using {sys.executable}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true", help="Check compatibility only, before deciding to rebuild")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as data:
        os.environ.update(STARAI_DATA_DIR=data, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
        try:
            check(args.probe)
        except (RuntimeError, OSError) as error:
            raise SystemExit(f"Native PPO verification failed: {error}") from error

import ast
from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _literal_keyword_from_call(tree, call_name, keyword_name):
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        if not isinstance(function, ast.Name) or function.id != call_name:
            continue
        for keyword in node.keywords:
            if keyword.arg == keyword_name:
                return ast.literal_eval(keyword.value)
    raise AssertionError(f"{call_name}(..., {keyword_name}=...) was not found")


def _spec_tree(filename):
    return ast.parse((PROJECT_ROOT / filename).read_text(encoding="utf-8"))


def _requirements(filename):
    lines = (PROJECT_ROOT / filename).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


class CpuAIBuildConfigurationTests(unittest.TestCase):
    def test_ai_releases_require_native_checks_even_with_skip_tests(self):
        script = (PROJECT_ROOT / "build.ps1").read_text(encoding="utf-8")
        probe = script.index("& $Python -B -m native.ppo.release --probe")
        compile_dll = script.index("& $Python -B -m native.ppo.build")
        parity = script.index("& $Python -B -m native.ppo.release\n", probe)
        select = script.index("-m src.training.release_pilots")
        self.assertLess(script.index('if ($BuildName -ne "StarAI")'), probe)
        self.assertLess(script.index("if (-not $SkipTests)"), probe)
        self.assertIn("if ($LASTEXITCODE -ne 0)", script[probe:compile_dll])
        for start, end in ((compile_dll, parity), (parity, select)):
            self.assertIn("if ($LASTEXITCODE -ne 0)", script[start:end])
            self.assertIn("throw", script[start:end])
        self.assertIn("$env:STARAI_PPO_NATIVE = $PreviousNative", script)
        main = (PROJECT_ROOT / "src/main.py").read_text(encoding="utf-8")
        self.assertIn('if release in ("StarAI_CPUAI", "StarAI_Train"):', main)
        self.assertIn("check_release(release)", main)

    def test_windows_smoke_checks_the_selected_flavor_before_archiving(self):
        script = (PROJECT_ROOT / "build.ps1").read_text(encoding="utf-8")
        check = script.index('-ArgumentList "--smoke-test", "--release=$BuildName"')
        self.assertLess(check, script.index("$SmokeProcess.ExitCode"))
        self.assertLess(script.index("$SmokeProcess.ExitCode"), script.rindex("Write-DistributionArchive"))

    def test_archive_only_reuses_the_final_step_without_building_or_selecting_pilots(self):
        script = (PROJECT_ROOT / "build.ps1").read_text(encoding="utf-8")
        self.assertIn("[switch]$ArchiveOnly", script)
        self.assertNotIn("Compress-Archive", script)
        self.assertIn('& $Python -B (Join-Path $ProjectRoot "archive_distribution.py") $BuildName', script)
        self.assertRegex(script, r"if \(\$ArchiveOnly\)\s*\{\s*Write-DistributionArchive\s+return\s*\}")
        early = script.index("if ($ArchiveOnly)")
        for stage in ("find_spec('PyInstaller')", "-m unittest", "-m src.training.release_pilots",
                      "-m PyInstaller", "--smoke-test"):
            self.assertLess(early, script.index(stage))
        self.assertGreater(script.rindex("Write-DistributionArchive"), script.index("$SmokeProcess.ExitCode"))
        for name in ("build.cmd", "buildcpu.cmd", "buildgpu.cmd"):
            self.assertIn("%*", (PROJECT_ROOT / name).read_text(encoding="utf-8"))

    def test_python_simulation_builds_leave_out_private_experiments_and_tooling(self):
        private = {"work.ppo", "Cython", "pyximport", "numba"}
        for name in ("StarAI", "StarAI_CPUAI", "StarAI_Train"):
            with self.subTest(name=name):
                tree = _spec_tree(name + ".spec")
                self.assertTrue(private.issubset(_literal_keyword_from_call(tree, "Analysis", "excludes")))
                self.assertEqual(_literal_keyword_from_call(tree, "Analysis", "binaries"), [])
                for call in ("EXE", "COLLECT"):
                    self.assertEqual(_literal_keyword_from_call(tree, call, "name"), name)
                strings = [node.value for node in ast.walk(tree)
                           if isinstance(node, ast.Constant) and isinstance(node.value, str)]
                self.assertFalse(any(s.endswith((".pyd", ".pyx")) or s.startswith("work.ppo.") for s in strings))

    def test_python_source_and_torch_flavor_are_checked_before_replacing_defaults(self):
        script = (PROJECT_ROOT / "build.ps1").read_text(encoding="utf-8")
        shadow = script.index('-Filter "*.pyd"')
        tests = script.index("-m unittest")
        ai = script.index('if ($BuildName -ne "StarAI")')
        wheel = script.index("torch.version.cuda")
        select = script.index("-m src.training.release_pilots")
        analysis = script.index("-m PyInstaller")
        self.assertEqual([shadow, tests, ai, wheel, select, analysis],
                         sorted([shadow, tests, ai, wheel, select, analysis]))
        self.assertIn("if ($Shadow)", script[shadow:tests])
        self.assertIn('if ($BuildName -eq "StarAI_CPUAI") { "CPU" } else { "CUDA" }', script[ai:wheel])
        self.assertIn("$TorchBuild -ne $ExpectedTorch", script[wheel:select])
        self.assertIn("& $Python -m src.training.release_pilots", script)
        self.assertIn("& $Python -m PyInstaller", script)
        for command in ("requirements-native", "cythonize", "build_ext", "work.ppo"):
            self.assertNotIn(command, script)

    def test_lightweight_spec_excludes_numpy_and_torch_packages(self):
        excludes = _literal_keyword_from_call(
            _spec_tree("StarAI.spec"),
            "Analysis",
            "excludes",
        )

        self.assertIn("numpy", excludes)
        self.assertIn("torch", excludes)
        self.assertIn("torchvision", excludes)
        self.assertIn("torchaudio", excludes)

    def test_lightweight_spec_does_not_bundle_pilot_training(self):
        spec = (PROJECT_ROOT / "StarAI.spec").read_text(encoding="utf-8")

        self.assertNotIn('"src.training.ppo', spec)

    def test_training_specs_bundle_pilot_training_and_numpy(self):
        for name in ("StarAI_CPUAI.spec", "StarAI_Train.spec"):
            with self.subTest(spec=name):
                tree = _spec_tree(name)
                spec = (PROJECT_ROOT / name).read_text(encoding="utf-8")
                self.assertIn('"src.training.ppo.service"', spec)
                excludes = _literal_keyword_from_call(tree, "Analysis", "excludes")
                self.assertNotIn("numpy", excludes)
                self.assertNotIn("torch", excludes)

    def test_builds_need_no_pilot_identity_hook(self):
        for name in ("StarAI.spec", "StarAI_CPUAI.spec", "StarAI_Train.spec"):
            with self.subTest(spec=name):
                self.assertEqual(_literal_keyword_from_call(_spec_tree(name), "Analysis", "runtime_hooks"), [])

    def test_cpuai_spec_bundles_torch_but_excludes_companion_packages(self):
        excludes = _literal_keyword_from_call(
            _spec_tree("StarAI_CPUAI.spec"),
            "Analysis",
            "excludes",
        )

        self.assertNotIn("torch", excludes)
        self.assertIn("torchvision", excludes)
        self.assertIn("torchaudio", excludes)

    def test_cpuai_command_targets_cpuai_build_name(self):
        command = (PROJECT_ROOT / "buildcpu.cmd").read_text(encoding="utf-8")

        self.assertIn('-BuildName "StarAI_CPUAI"', command)
        self.assertIn(".venv-cpuai\\Scripts\\python.exe", command)
        self.assertIn("-PythonPath", command)
        self.assertIn("build.ps1", command)

    def test_gpu_command_targets_train_build_with_main_venv(self):
        command = (PROJECT_ROOT / "buildgpu.cmd").read_text(encoding="utf-8")

        self.assertIn('-BuildName "StarAI_Train"', command)
        self.assertIn(".venv\\Scripts\\python.exe", command)
        self.assertIn("-PythonPath", command)
        self.assertIn("build.ps1", command)

    def test_source_launchers_use_the_main_interpreter(self):
        for name, entry in (("runGPU.cmd", r"src\main.py"),
                            ("runalltests.cmd", "-m unittest discover -s tests")):
            with self.subTest(command=name):
                command = (PROJECT_ROOT / name).read_text(encoding="utf-8")
                self.assertIn(r'"%~dp0.venv\Scripts\python.exe"', command)
                self.assertIn(entry, command)

    def test_only_canonical_build_commands_are_exposed(self):
        commands = {path.name for path in PROJECT_ROOT.glob("build*.cmd")}

        self.assertEqual(commands, {"build.cmd", "buildcpu.cmd", "buildgpu.cmd"})

    def test_build_script_keeps_default_venv_and_allows_python_path(self):
        script = (PROJECT_ROOT / "build.ps1").read_text(encoding="utf-8")

        self.assertIn('[string]$PythonPath', script)
        self.assertIn('".venv\\Scripts\\python.exe"', script)
        self.assertIn("if ($PythonPath)", script)
        self.assertIn("Resolve-Path -LiteralPath $PythonPath", script)
        self.assertIn("requirements-build-tools.txt", script)

    def test_ai_specs_package_the_default_pilots(self):
        for name in ("StarAI_CPUAI.spec", "StarAI_Train.spec"):
            with self.subTest(spec=name):
                spec = (PROJECT_ROOT / name).read_text(encoding="utf-8")
                self.assertIn('project_root / "pilots" / "release"', spec)
                self.assertIn('"pilots/release"', spec)

    def test_ai_specs_include_the_shared_campaign_assets(self):
        for name in ("StarAI_CPUAI.spec", "StarAI_Train.spec"):
            with self.subTest(spec=name):
                spec = (PROJECT_ROOT / name).read_text(encoding="utf-8")
                self.assertIn("from build_campaign_assets import campaign_datas", spec)
                self.assertIn("datas += campaign_datas(project_root)", spec)
        self.assertNotIn("campaign_datas", (PROJECT_ROOT / "StarAI.spec").read_text(encoding="utf-8"))

    def test_every_spec_packages_the_licences(self):
        for name in ("StarAI.spec", "StarAI_CPUAI.spec", "StarAI_Train.spec"):
            with self.subTest(spec=name):
                spec = (PROJECT_ROOT / name).read_text(encoding="utf-8")
                self.assertIn('(str(project_root / "LICENSE"), ".")', spec)
                self.assertIn('(str(project_root / "NOTICE.md"), ".")', spec)
                self.assertIn('(str(project_root / "LICENSES"), "LICENSES")', spec)
        self.assertTrue((PROJECT_ROOT / "LICENSE").is_file())
        self.assertTrue((PROJECT_ROOT / "NOTICE.md").is_file())
        self.assertTrue((PROJECT_ROOT / "LICENSES" / "CC-BY-NC-SA-2.5.txt").is_file())

    def test_lightweight_spec_packages_no_pilots(self):
        spec = (PROJECT_ROOT / "StarAI.spec").read_text(encoding="utf-8")

        self.assertNotIn("pilots", spec)
        self.assertNotIn('".pth"', spec)

    def test_build_script_chooses_the_default_pilots_for_ai_builds(self):
        script = (PROJECT_ROOT / "build.ps1").read_text(encoding="utf-8")

        self.assertIn('if ($BuildName -ne "StarAI")', script)
        self.assertIn("-m src.training.release_pilots\n", script.replace("\r\n", "\n"))
        self.assertLess(
            script.index("src.training.release_pilots"),
            script.index("-m PyInstaller"),
        )

    def test_builds_share_one_pyinstaller_pin_without_runtime_dependencies(self):
        self.assertEqual(_requirements("requirements-build-tools.txt"), ["pyinstaller==6.22.3"])
        self.assertCountEqual(
            _requirements("requirements-build.txt"),
            ["-r requirements.txt", "-r requirements-build-tools.txt"],
        )

    def test_runtime_pins_agree_and_select_the_matching_torch_wheels(self):
        for name, backend in (("requirements-cpuai.txt", "cpu"), ("requirements.txt", "cu132")):
            with self.subTest(requirements=name):
                self.assertCountEqual(
                    _requirements(name),
                    [f"--extra-index-url https://download.pytorch.org/whl/{backend}",
                     "pygame-ce==2.5.8", "numpy==2.5.5", f"torch==2.15.0+{backend}"],
                )


if __name__ == "__main__":
    unittest.main()

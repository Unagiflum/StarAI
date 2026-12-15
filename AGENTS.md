# Repository workflow

## Specifications

- Consult the relevant active spec in `spec\` before changing behavior it
  covers. Resolve any conflict with the spec before implementing the change.
- If a change intentionally revises a requirement, update the spec in the
  same change and explain why.
- Track implementation updates in the corresponding `*_PROGRESS.md` file
  under `spec\`, or in the spec itself if there is no separate progress file.

## Player-facing text

- Add tips, instructions, control hints or quest reminders only when the
  user specifically requests them. Keep action labels, costs, warnings,
  errors and original story dialogue.

## Verification

- Do not run PyInstaller, full application builds, archive creation, or packaged
  smoke tests during routine implementation and test iteration.
- Do not add tests that invoke `build.cmd`, `buildcpu.cmd`, `buildgpu.cmd`,
  `build.ps1`, or PyInstaller. The normal suite must remain source-level and
  avoid packaging read/write churn.
- Full builds and packaged smoke tests run on a separate packaging schedule.
  Run them only when the user explicitly requests packaging verification.
- Static tests that inspect build configuration without producing build
  artifacts are permitted.

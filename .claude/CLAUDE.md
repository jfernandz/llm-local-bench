# llm-local-bench

Benchmark for local models (Ollama + opencode) on one laptop, to decide which model to use for what and to compare the same machine under Windows and Linux. `README.adoc` is the full documentation: models, setup, scenarios, levels, options and results. Read it before changing anything.

## Context that is not in the README

- The user checks scenario realism against how they actually work: VS Code and WSL on Windows; Chromium, Discord, WhatsApp and Telegram on Linux.

## Files

- `bench.py`: the only script. Run `python bench.py --selftest` after editing it. It must keep working with the standard library alone; `rich` (in `.venv`, pinned in `requirements.txt`) is optional and only draws the progress panel (`RichProgress`), with `Progress` as the plain ANSI fallback.
- `opencode.jsonc`: copy of `~/.config/opencode/opencode.jsonc`. The script reads the model list and the no-thinking variants from it.

## Working rules

- Everything in the project is in English: code, comments, prompts sent to the models, result keys and documentation.
- The repository is public. Never write personal details into tracked files: no names, e-mail addresses, home-folder paths, employer or workplace details. Results and logs must only describe the hardware and the measurements. Private context lives in `CLAUDE.local.md`, which git ignores.
- Commit each coherent change.
- Write every duration as `hh:mm:ss` (`00:01:13`), in the script's output, the documents and the replies: shorter forms do not show whether they are hours or minutes.
- Tell the user before launching anything that loads a model in Ollama: they may be using another one and it would be unloaded.
- After every change to the script and every measurement, update `README.adoc` in the same turn, then run `python bench.py --summary` to regenerate `report.adoc`. The documents are AsciiDoc, read on GitHub; no PDFs are kept in the repository (`CLAUDE.md` stays Markdown).

## Design decisions (18 Dec 2026)

- Nothing written by a model may run on the user's laptops, Linux or Windows, outside a sandbox (user, 18 Dec 2026). All such execution goes through `execute()` in `bench.py` (bubblewrap). Never add a code path that runs model output any other way, and never enable `--unsafe-exec` or the `opencode` section on your own.

- The user's goal is good technical support when there is no internet access. Technical accuracy must weigh heavily in the benchmark and in the grade (`technical` section, `GRADE_WEIGHTS`). Accuracy matters far more than time ("speed is no use if it is not accurate"): in the grade, speed never adds points, it only lowers a quality-based mark by up to `GRADE_SPEED_COST`.

- Scenario and level are independent. Both levels are identical in every scenario; a loaded scenario taking longer is a result, which is why `total_s` is saved per model.
- `quick` targets about 20 minutes for the three models in `ideal`.
- The benchmark is expected to evolve: do not hold back a change to keep old runs comparable (user, 18 Dec 2026). Instead bump `VERSION` in `bench.py` (major when results stop being comparable, minor otherwise), add a row to the version table in the README and tag the commit `vX.Y`.
- Windows is handled in a separate session on Windows; do not block on it here.

## Pending

- `quick` in `ideal` takes about 17 minutes on Linux (version 5.1), close to the 20-minute target.
- `full` in `ideal` takes 5 hours 36 minutes on Linux (run of 19 Dec 2026, version 5.4); it worked at the first attempt.
- Not run yet on Linux: the `browser` and `browser+messaging` scenarios.
- The time estimate before a run is far too high (it says 50 minutes for a 17-minute run); it could use the `total_s` of saved runs.
- Windows has no sandbox yet, so `scripting`, `simple`, `medium` and `agent` are skipped there. The user wants PowerShell scripts graded natively on Windows with Windows PowerShell 5.1, not PowerShell 7 on Linux, and WSL or a VM running during the measurement would spoil the `ideal` scenario. Proposed direction, to try in the Windows session before deciding anything (the user wants to test `wsb.exe` first): Windows Sandbox (`wsb` CLI, networking disabled, one mapped folder) in a second phase after the models are unloaded; see "Plan for Windows" in the README. The user has used `wsb.exe` on that Windows before, so availability should not be a problem. Order agreed with the user (18 Dec 2026), per model: the model finishes and is unloaded, the sandbox starts and grades its work, the sandbox is closed, then the cool-down, then the next model. The cool-down must come after grading, and the grading time is recorded apart from the model's `total_s`. Keep the retry of the medium tasks on Windows so that grades stay comparable with Linux: two rounds (first attempts, unload, grade in the sandbox, reload the model, retry only the failed ones with their test error, grade again). Agent jobs need test output inside one conversation: proposed (not yet confirmed by the user) to keep the sandbox open only during that section and record its time apart; otherwise skip the section there. The summary should be able to show a grade computed only from the sections present on both systems. PowerShell scripting tasks are not written yet: write them there, where their reference scripts can be run.
- Run on Windows (`Windows/` is empty); the process names of the Windows scenarios are untested with this version, and so is the progress panel in a Windows console.
- Calibrate the "GPU possibly throttled" warning on Windows.

# Review changes: before and after

This document goes with the `ankits-reading-repo` branch. It explains each change, what the code did before, what it does now, and why it matters for System One Studio. It started from a review of the whole codebase. Graphify's report and graph from that review are in `graphify-out/`.

## At a glance

| | Before | After |
|---|---|---|
| Who can use the local API | Anything on the machine that reaches the port | A browser opened from this launch's start link, or a script holding the key |
| Copies of the training loop | 2 (MLX and PyTorch, kept in step by hand) | 1 (`trainer.fine_tune()`) |
| `engine.py` | 1,725 lines | A 216-line entry point over nine modules (largest: `mlx_engine.py`, 444 lines) |
| Where the UI lives | A Python string inside `server.py` (3,098 lines) | `layastudio/static/`; `server.py` is 1,408 lines |
| Inline scripts allowed by the page's security policy | Yes | No |
| One poll of a job with 5,000 events | 5.55 ms | 0.02 ms |
| Overview listing 12 such jobs | 62.36 ms | 0.32 ms |
| Base model version | Whatever the repository's `main` pointed to | A pinned commit, recorded in each run |
| CI | None | Lint and build, macOS and Linux tests, Python 3.11 and 3.12 |
| Tests | 47 test functions | 130 passed, 3 skipped (NoulXP version checks) |

The polling figures are for repeated polls, which is what the page does every second. The first time a job's log is read, it is still parsed in full.

## The changes

### CI

**Before:** nothing ran the tests or the linter on a push or pull request. A change that broke Linux, Python 3.12 or the wheel was found by the next person to install it.

**After:** `.github/workflows/ci.yml` lints and builds on Ubuntu, runs the full suite on macOS (Apple silicon, Python 3.11 and 3.12), and runs everything except the MLX-only tests on Linux. Hugging Face runs offline in CI.

**Why it matters:** the studio is meant to work on Macs, Linux and Windows. CI keeps it that way as more people change the code.

### README corrections

**Before:** the README disagreed with the code in several places:
- the NoulXP test rows;
- the list of network calls, which left out sign-in, the registry and publishing;
- Windows and Linux support, which said "no" although PyTorch works there;
- the project layout;
- an out-of-date test count.

**After:** each statement was checked against the code and corrected. The README also gains notes on CI, the start link and the pinned models.

**Why it matters:** the README is the first thing a user reads. A privacy section that leaves out real network calls costs trust once someone notices.

### One training loop for both backends

**Before:** the fine-tuning loop was written twice, as `fit()` in `engine.py` (MLX) and `fit()` in `torch_engine.py` (PyTorch). A fix to one could miss the other, and a model trained on a Mac could quietly differ from one trained on Linux.

**After:** `trainer.fine_tune()` holds the loop once: data, batching, the schedule, early stopping, calibration and the record of the run. `MLXBackend` and `TorchBackend` supply only the operations that differ between the two frameworks.

**Why it matters:** the studio's value is in the results it produces. With one loop, the same data and settings are trained the same way on every machine.

### `engine.py` split up

**Before:** `engine.py` was 1,725 lines covering data handling, statistics, LoRA, the MLX backend, evaluation, training and the job runner.

**After:** nine focused modules: `core`, `questions`, `stats`, `data`, `lora`, `mlx_engine`, `evaluation`, `trainer` and `jobs`. `engine.py` re-exports every name, so `engine.<name>` and `python -m layastudio.engine run <job>` work as before.

**Why it matters:** each part can be read, reviewed and tested on its own. No code that imports the engine had to change.

### UI in its own files

**Before:** the whole UI (HTML, CSS and about 1,300 lines of JavaScript) was one string inside `server.py`. That meant:
- no syntax highlighting and no JavaScript linting;
- hard-to-read diffs;
- a page security policy that had to allow inline scripts.

**After:** the page is `layastudio/static/index.html`, `app.css` and `app.js`. They are read once at start and served, behind the key, with the right content types. The security policy now allows scripts only from the studio's own files, so an injected `<script>` tag or `onclick=` attribute does not run. The wheel includes the files.

**Why it matters:** most product work happens in the UI, and it can now be edited and reviewed like any other code. Blocking inline scripts also closes the usual route from a cross-site scripting bug to running code in the user's browser.

### A key for each launch

**Before:** the studio listens on `127.0.0.1`, but it answered anything on the machine that reached the port: other local users, other programs, or a browser tab that found the port. Any of them could start jobs, read datasets, delete runs and publish models.

**After:**
- Each launch makes a random key. The terminal prints a start link ending in `?token=…`.
- Opening the link stores the key in a cookie for that port (`HttpOnly`, `SameSite=Strict`) and redirects, so the key does not stay in the address bar or history.
- Scripts can send the key as `Authorization: Bearer <key>`.
- Without the key, the studio shows the page below, and API calls get a 401.
- If no key is set, every request is refused. Training jobs never see the key.

**Why it matters:** people train on private data. "Local" should mean this user in this browser, not everything on the machine.

| Before: opening the studio's address | After: opening it without the key |
|---|---|
| ![The studio's Datasets page, open to anyone who reached the port](review/before-open-address.png) | ![The locked page asking for the start link](review/after-without-key.png) |

Opened from the start link, the studio looks exactly as it did before.

### Pinned base models

**Before:** every download followed the model repository's `main` branch. A push upstream could change the base model under a run without anyone noticing.

**After:** `PINNED_REVISIONS` in `core.py` lists the commit each model was tested at. Every download asks for it: at startup, in the download job and when measuring the download size. Each run records its `base_revision`.

$\color{red}{\textsf{TODO}}$: pin `aac6fef/laya-multilingual-mlx` and `aac6fef/laya-typed-decisions-mlx`. Each needs one line in `PINNED_REVISIONS`; `tests/test_revisions.py` already checks every entry.

**Why it matters:** comparing a fine-tune with its base only means something if the base stays fixed. Every run can now name the exact weights it started from.

### Security tests

**Before:** there was one test each for a bad Host, a foreign Origin and the wrong Content-Type. Nothing tested ids on every route, and there was no authentication to test.

**After:** `tests/test_security.py` covers:
- the key: missing, wrong, another port's cookie, and refusing everything when none is set;
- the start link;
- Host and Origin checks, which still refuse even when the key is present;
- every bad id on every route that takes one;
- request body limits;
- the page's own files.

The key tests fail when run against the old server.

**Why it matters:** if someone removes one of these protections by mistake, CI fails.

### Cheaper job polling

**Before:** every poll re-read and re-parsed a job's whole `events.jsonl`, and did it twice. The page polls a running job every second, and the overview did the same for every job it listed. To show one error line, it also read the job's full `output.log`. The cost grew with the length of the run.

**After:** each job keeps what it has already parsed and reads only the bytes added since the last poll.
- It only takes complete lines, so a line the job is still writing is never read half-way.
- A log that is replaced or gets shorter is read again from the start; a deleted log is forgotten.
- The error line comes from the last 2 KB of the output log.

**Why it matters:** long runs and a full job list no longer slow down the studio, or the training running on the same laptop.

### Stricter request handling

**Before:** the server trusted the `Content-Length` header. A chunked body, a nonsense length or a slow sender could hold up a server thread indefinitely.

**After:** clear errors for each case:

| Request | Answer |
|---|---|
| Chunked body | 411 |
| Malformed length | 400 |
| Over 512 MB | 413 |
| Sender stalls | 408 (connections time out after 120 seconds) |
| Body shorter than declared | 400 |

**Why it matters:** a broken or stuck client can no longer tie up the server.

### Smaller fixes

- Downloading a Laya base model now fetches only the checkpoint files the studio reads, not the whole repository.
- The page knows the server's 512 MB upload limit and refuses a larger file before reading or sending it.

## How it was checked

- **Training results are unchanged.** I ran the old and new code with fixed seeds, in three configurations on each backend (228 training steps in total). Events, summaries, configs and checkpoint files were byte-for-byte identical. MLX ran on its CPU device, because its GPU results vary from run to run, even with the old code.
- **The new tests catch real regressions.**
  - the key tests fail against the old `server.py` (22 failures);
  - the request-body tests fail against the old body handling (9 of 11);
  - the page security test fails against the old page.
- **The UI looks the same.** I took headless Chrome screenshots of the original commit and the current branch, then compared them pixel by pixel. The pages are identical except for the workspace folder name and free disk space, which differ because each capture used its own workspace.
- **Packaging.** A local wheel build includes the `static/` files, `node --check` parses `app.js`, and `ruff` reports no problems.

## Trying it locally

```sh
git checkout ankits-reading-repo
uv run layastudio
```

Open the link printed in the terminal, the one ending in `?token=…`. Opening `http://127.0.0.1:8765/` directly shows the locked page, which is expected.

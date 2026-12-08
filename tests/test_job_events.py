"""Polling a job reads only what its event log gained since the last poll.

The page asks for a running job's events every second and the overview lists recent jobs on
every refresh. These tests pin the behaviour the cache must keep: the same events and cursors
as reading the whole file, never a half-written line, and a fresh read when the file is
replaced or cut short. They need no MLX.
"""

import json
import os

import pytest

from layastudio import server


@pytest.fixture
def jobs(tmp_path):
    return server.Jobs(tmp_path, before_start=lambda: None)


def write(jobs, job_id, *events, partial=""):
    folder = jobs.root / job_id
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "events.jsonl", "a") as f:
        for event in events:
            f.write(json.dumps(event) + "\n")
        f.write(partial)


def step(n):
    return {"type": "step", "step": n}


def test_a_job_without_a_log_has_no_events_and_keeps_no_cache_entry(jobs):
    assert jobs.events("nothing-yet") == ([], 0)
    assert "nothing-yet" not in jobs.logs


def test_events_and_cursor_match_a_full_read_as_the_log_grows(jobs):
    write(jobs, "j", step(1), step(2))
    assert jobs.events("j") == ([step(1), step(2)], 2)
    write(jobs, "j", step(3))
    assert jobs.events("j", since=2) == ([step(3)], 3)
    assert jobs.events("j", since=3) == ([], 3)
    assert jobs.events("j") == ([step(1), step(2), step(3)], 3)


def test_a_line_still_being_written_waits_for_its_newline(jobs):
    write(jobs, "j", step(1), partial='{"type": "st')
    assert jobs.events("j") == ([step(1)], 1)
    write(jobs, "j", partial='ep", "step": 2}\n')
    assert jobs.events("j", since=1) == ([step(2)], 2)


def test_a_complete_but_unparsable_line_stops_the_read_there(jobs):
    write(jobs, "j", step(1), partial="not json\n")
    write(jobs, "j", step(2))
    assert jobs.events("j") == ([step(1)], 1)


def test_a_replaced_or_shortened_log_is_read_again_from_the_start(jobs):
    write(jobs, "j", step(1), step(2), step(3))
    assert len(jobs.events("j")[0]) == 3
    path = jobs.root / "j" / "events.jsonl"
    replacement = path.with_name("new.jsonl")
    replacement.write_text(json.dumps(step(9)) + "\n")
    os.replace(replacement, path)
    assert jobs.events("j") == ([step(9)], 1)
    path.write_text("")  # same file, cut short
    assert jobs.events("j") == ([], 0)


def test_a_deleted_log_drops_its_cache_entry(jobs):
    write(jobs, "j", step(1))
    jobs.events("j")
    (jobs.root / "j" / "events.jsonl").unlink()
    assert jobs.events("j") == ([], 0)
    assert "j" not in jobs.logs


def test_callers_cannot_change_the_cached_events(jobs):
    write(jobs, "j", step(1))
    events, _ = jobs.events("j")
    events.append(step(99))
    assert jobs.events("j") == ([step(1)], 1)


def test_info_reports_the_last_progress_and_the_terminal_event(jobs):
    folder = jobs.root / "j"
    folder.mkdir(parents=True)
    (folder / "job.json").write_text(json.dumps({"id": "j", "kind": "train"}))
    write(jobs, "j", {"type": "phase", "phase": "train"}, step(1), {"type": "log"}, step(2))
    job = jobs.info("j")
    assert job["last"] == step(2) and job["state"] == "interrupted"
    write(jobs, "j", {"type": "done"})
    assert jobs.info("j")["state"] == "done"


def test_a_failed_job_shows_the_last_line_of_its_output(jobs):
    folder = jobs.root / "j"
    folder.mkdir(parents=True)
    (folder / "job.json").write_text(json.dumps({"id": "j", "kind": "train"}))
    (folder / "output.log").write_text("x" * 5000 + "\nTraceback\nValueError: bad rows\n\n")
    write(jobs, "j", {"type": "error", "message": "bad rows"})
    assert jobs.info("j")["state"] == "failed"
    assert server.tail_line(folder / "output.log") == "ValueError: bad rows"
    assert server.tail_line(folder / "missing.log") == ""


def test_job_ids_are_still_checked(jobs):
    with pytest.raises(ValueError):
        jobs.events("../escape")

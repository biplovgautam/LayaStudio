"""Hugging Face downloads ask for the commit the studio was tested at, and runs record it.

Without a pin, every download resolves the repository's main branch, so a branch that moves or
a file replaced upstream changes the base model under a run without anyone noticing. These
tests stand in for the Hub, so they need no network and no MLX.
"""

import re

import huggingface_hub
import pytest

from layastudio import bootstrap, engine

SHA = re.compile(r"[0-9a-f]{40}")
UNPINNED = "someone/not-pinned"


def fake_checkpoint(root):
    for name in ("model.safetensors", "rl_agent_config.json", "encoder/config.json",
                 "tokenizer/tokenizer.json"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("{}")
    return root


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A stand-in for snapshot_download: records each call, answers with a cache-shaped path."""
    calls = []

    def snapshot_download(repo_id, revision=None, **kwargs):
        calls.append({"repo_id": repo_id, "revision": revision, **kwargs})
        commit = revision or "f" * 40
        folder = tmp_path / f"models--{repo_id.replace('/', '--')}" / "snapshots" / commit
        return str(fake_checkpoint(folder))

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    return calls


# ----------------------------------------------------------------------------- the pins


def test_the_models_a_fresh_studio_fetches_are_pinned():
    for repo in (bootstrap.MLX_DEFAULT, bootstrap.TORCH_DEFAULT, "madhavbiplov/laya-snake-mlx"):
        assert SHA.fullmatch(engine.PINNED_REVISIONS[repo]), repo


def test_every_pin_is_a_full_commit_hash_for_a_known_repository():
    known = set(engine.BASE_MODELS) | {"madhavbiplov/laya-snake-mlx"}
    for repo, revision in engine.PINNED_REVISIONS.items():
        assert repo in known, f"{repo} is pinned but the studio never fetches it"
        assert SHA.fullmatch(revision), f"{repo}: {revision!r} is not a 40-character commit"


def test_an_unlisted_repository_follows_its_main_branch():
    assert engine.hub_revision(UNPINNED) is None


def test_the_commit_of_a_cached_checkpoint_is_read_from_its_folder(tmp_path):
    sha = "0123456789abcdef0123456789abcdef01234567"
    assert engine.hub_commit(tmp_path / "models--a--b" / "snapshots" / sha) == sha
    assert engine.hub_commit(tmp_path / "models--a--b" / "snapshots" / "main") is None
    assert engine.hub_commit(tmp_path / "runs" / "my-run" / "model") is None
    assert engine.hub_commit(tmp_path / sha) is None  # a hash alone is not a hub snapshot


# ----------------------------------------------------------------------------- every download asks for it


def test_looking_up_a_hub_model_asks_for_its_pinned_commit(hub):
    path = engine.resolve_model_ref(f"hub:{bootstrap.MLX_DEFAULT}")
    assert hub[-1]["revision"] == engine.PINNED_REVISIONS[bootstrap.MLX_DEFAULT]
    assert hub[-1]["local_files_only"] is True
    assert engine.hub_commit(path) == engine.PINNED_REVISIONS[bootstrap.MLX_DEFAULT]
    engine.resolve_model_ref(f"hub:{UNPINNED}", allow_download=True)
    assert hub[-1]["revision"] is None and hub[-1]["local_files_only"] is False


def test_the_download_job_asks_for_the_pin_and_reports_the_commit(hub):
    events = []
    engine.download({"repo_id": bootstrap.TORCH_DEFAULT}, lambda k, **d: events.append((k, d)))
    pin = engine.PINNED_REVISIONS[bootstrap.TORCH_DEFAULT]
    assert hub[-1]["revision"] == pin
    assert events[-1][0] == "result" and events[-1][1]["revision"] == pin


def test_the_download_job_fetches_only_what_a_laya_base_needs(hub):
    # A Laya base: only the checkpoint files resolve_model_ref reads.
    engine.download({"repo_id": bootstrap.MLX_DEFAULT}, lambda k, **d: None)
    assert hub[-1]["allow_patterns"] == list(engine.CHECKPOINT_FILES)
    # A catalogue model of another family: the whole repository, which its trainer needs.
    engine.download({"repo_id": UNPINNED}, lambda k, **d: None)
    assert hub[-1]["allow_patterns"] is None


def test_startup_fetches_the_base_and_the_demos_at_their_pins(hub, tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "hub_cached", lambda repo: False)
    monkeypatch.setattr(bootstrap, "repo_size", lambda repo: 0)
    monkeypatch.setattr(
        engine, "DEMO_MODELS", {"madhavbiplov/laya-snake-mlx": "demo", UNPINNED: "demo"}
    )
    setup = bootstrap.Bootstrap(
        tmp_path / "ws", model=bootstrap.MLX_DEFAULT, download=True, fetch_examples=False
    )
    setup._model()
    setup._demos()
    asked = {call["repo_id"]: call["revision"] for call in hub}
    assert asked[bootstrap.MLX_DEFAULT] == engine.PINNED_REVISIONS[bootstrap.MLX_DEFAULT]
    assert asked["madhavbiplov/laya-snake-mlx"] == engine.PINNED_REVISIONS[
        "madhavbiplov/laya-snake-mlx"
    ]
    assert asked[UNPINNED] is None
    assert all(call["allow_patterns"] == list(engine.CHECKPOINT_FILES) for call in hub)
    assert setup.step("model").state == "done" and setup.step("demos").state == "done"


def test_the_progress_bar_measures_the_pinned_commit(monkeypatch):
    asked = {}

    class FakeApi:
        def model_info(self, repo_id, revision=None, files_metadata=False):
            asked.update(repo_id=repo_id, revision=revision)

            class Info:
                siblings = []

            return Info()

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    assert bootstrap.repo_size(bootstrap.MLX_DEFAULT) == 0
    assert asked["revision"] == engine.PINNED_REVISIONS[bootstrap.MLX_DEFAULT]

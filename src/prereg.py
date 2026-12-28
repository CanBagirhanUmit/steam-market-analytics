"""Gates that keep the 2025 test blind: what must be committed, and what may not change.

Used by src.blind_2025, src.fetch_outcomes and src.equal_time. The rules themselves are in
PREREGISTRATION_2025.md.
"""

import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

from src import config as cfg

# Everything that decides a prediction, an outcome or a result.
RULE_FILES = (
    "PREREGISTRATION_2025.md", "src/config.py", "src/prereg.py", "src/blind_2025.py",
    "src/fetch_outcomes.py", "src/outcome_sample.py", "src/equal_time.py", "src/fetch_steam_api.py",
    "src/prelaunch_features.py", "src/train_prelaunch.py", "src/calibrate_decide.py", "src/decision.py",
    "outputs/models/prelaunch_models.joblib", "outputs/models/prelaunch_settings.json",
    "outputs/models/decision_artifact.joblib", "outputs/models/decision_settings.json",
)


def text_sha(path: Path) -> str:
    """SHA-256 that ignores line endings: Git may rewrite them between checkouts."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def git(*args: str, root: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=root or cfg.ROOT, capture_output=True, text=True,
                          encoding="utf-8")


def name_of(path: Path) -> str:
    return path.relative_to(cfg.ROOT).as_posix()


def uncommitted(names, root: Path | None = None) -> list[str]:
    """Files that are missing from the last commit, or differ from it."""
    return [n for n in names if git("cat-file", "-e", f"HEAD:{n}", root=root).returncode != 0
            or git("diff", "--quiet", "HEAD", "--", n, root=root).returncode != 0]


def require_committed(names, root: Path | None = None) -> None:
    bad = uncommitted(names, root)
    if bad:
        raise SystemExit("commit these first, so the record comes before the result: " + ", ".join(bad))


def committed_at(name: str, root: Path | None = None) -> datetime:
    """Time of the last commit that touched a file."""
    return datetime.fromisoformat(git("log", "-1", "--format=%cI", "--", name, root=root).stdout.strip())


def is_pushed(name: str, root: Path | None = None) -> bool:
    """Whether a remote branch, as last seen by Git, contains the last commit of a file."""
    commit = git("log", "-1", "--format=%H", "--", name, root=root).stdout.strip()
    return bool(commit and git("branch", "-r", "--contains", commit, root=root).stdout.strip())


def load_lock() -> dict:
    """The committed predictions' lock, only if nothing it covers has changed."""
    predictions, lock_path = cfg.BLIND_PREDICTIONS_PATH, cfg.BLIND_LOCK_PATH
    if not (predictions.exists() and lock_path.exists()):
        raise SystemExit("no 2025 predictions yet: run src.blind_2025 --predict")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    current = {
        "preregistration_sha256": text_sha(cfg.PREREGISTRATION_PATH),
        "predictions_sha256": text_sha(predictions),
        "models_sha256": hashlib.sha256(cfg.PRELAUNCH_MODEL_PATH.read_bytes()).hexdigest(),
        "decision_settings_sha256": text_sha(cfg.DECISION_SETTINGS_PATH),
    }
    changed = [k for k, value in current.items() if lock[k] != value]
    if changed:
        raise SystemExit("changed since the predictions were locked: " + ", ".join(changed))
    return lock


def require_blind_record() -> dict:
    """Rules, code and predictions are all committed and unchanged. Returns the lock."""
    names = [name_of(cfg.BLIND_PREDICTIONS_PATH), name_of(cfg.BLIND_LOCK_PATH)]
    require_committed([*RULE_FILES, *names])
    lock = load_lock()
    if not is_pushed(names[0]):
        print("WARNING: the predictions are committed but not pushed. A local commit date can be "
              "changed later, so push first for a verifiable record.")
    return lock

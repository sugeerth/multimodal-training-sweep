"""Auto-commit + GitHub Pages publish.

The repo is private but Pages is public. Two viable paths:

  (a) GitHub Actions builds Pages from the `docs/` folder on `main` (default
      here — see .github/workflows/pages.yml). We just need to commit and push
      the dashboard files under docs/.

  (b) Push the dashboard to a separate `gh-pages` branch with the orphan-history
      pattern. `--branch gh-pages` switches to this mode.

The commit author defaults to a bot identity unless GIT_AUTHOR_* / GIT_COMMITTER_*
env vars are set.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

log = logging.getLogger("orchestrator.deploy")


def _run(cmd: list[str], cwd: str | Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    log.debug("$ %s", " ".join(cmd))
    return subprocess.run(cmd, cwd=cwd, check=check, capture_output=True, text=True)


def _is_repo(repo_root: Path) -> bool:
    return (repo_root / ".git").exists()


def deploy(
    repo_root: str | Path,
    docs_dir: str | Path = "docs",
    *,
    push: bool = True,
    branch: str = "main",
    commit_message: str = "chore: refresh sweep dashboard",
) -> bool:
    """Stage docs/, commit, and (optionally) push.

    Returns True if a commit was created (or pushed). False if nothing changed.
    """
    repo_root = Path(repo_root).resolve()
    docs_dir = Path(docs_dir)

    if not _is_repo(repo_root):
        log.warning("%s is not a git repo; skipping deploy", repo_root)
        return False

    if branch == "gh-pages":
        return _deploy_gh_pages_branch(repo_root, docs_dir, push, commit_message)

    # Default: commit docs/ on the current branch.
    _run(["git", "add", str(docs_dir)], cwd=repo_root)
    status = _run(["git", "status", "--porcelain", str(docs_dir)], cwd=repo_root, check=False)
    if not status.stdout.strip():
        log.info("no dashboard changes to commit")
        return False

    _run(["git", "commit", "-m", commit_message], cwd=repo_root)
    if push:
        _run(["git", "push", "origin", branch], cwd=repo_root)
        log.info("pushed dashboard to origin/%s", branch)
    return True


def _deploy_gh_pages_branch(
    repo_root: Path, docs_dir: Path, push: bool, commit_message: str
) -> bool:
    """Publish to the `gh-pages` branch with an orphan-history overwrite.

    We do this in a worktree so the user's working tree on `main` is untouched.
    """
    import tempfile

    src = (repo_root / docs_dir).resolve()
    if not src.exists():
        log.warning("docs dir %s missing; nothing to publish", src)
        return False

    with tempfile.TemporaryDirectory(prefix="ghpages-") as tmpdir:
        worktree = Path(tmpdir) / "wt"
        # Create or check out the branch via worktree.
        try:
            _run(["git", "worktree", "add", "-B", "gh-pages", str(worktree), "HEAD"], cwd=repo_root)
        except subprocess.CalledProcessError:
            log.exception("failed to create gh-pages worktree")
            return False

        try:
            # Wipe existing content (orphan-style) and copy dashboard in.
            for child in worktree.iterdir():
                if child.name == ".git":
                    continue
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
            for item in src.iterdir():
                dest = worktree / item.name
                if item.is_dir():
                    shutil.copytree(item, dest)
                else:
                    shutil.copy2(item, dest)
            # Mark Pages no-jekyll so files starting with _ are served verbatim.
            (worktree / ".nojekyll").touch()

            _run(["git", "add", "-A"], cwd=worktree)
            status = _run(["git", "status", "--porcelain"], cwd=worktree, check=False)
            if not status.stdout.strip():
                log.info("gh-pages: no changes to publish")
                return False

            _run(["git", "commit", "-m", commit_message], cwd=worktree)
            if push:
                _run(["git", "push", "origin", "gh-pages"], cwd=worktree)
                log.info("pushed dashboard to origin/gh-pages")
            return True
        finally:
            _run(["git", "worktree", "remove", "--force", str(worktree)], cwd=repo_root, check=False)

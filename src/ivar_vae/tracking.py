"""Experiment tracking: Weights & Biases, plus a record of the software environment.

All tracking happens outside compiled code. A run can be tracked online, offline (to be
uploaded later with ``wandb sync``) or not at all; local files are written either way.
"""

from __future__ import annotations

import hashlib
import io
import os
import platform
import socket
import subprocess
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _git(*args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def source_checksum() -> str:
    """SHA-256 over the package source and the configuration files.

    Identifies the code behind a run even when it has not been committed.
    """
    digest = hashlib.sha256()
    files = sorted((ROOT / "src" / "ivar_vae").rglob("*.py")) + sorted(
        (ROOT / "configs").rglob("*.yaml")
    )
    for path in files:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def environment_metadata() -> dict:
    """Software and hardware a run was produced with."""
    import jax

    status = _git("status", "--porcelain")
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "source_sha256": source_checksum(),
        "python_version": platform.python_version(),
        "jax_version": _version("jax"),
        "equinox_version": _version("equinox"),
        "optax_version": _version("optax"),
        "numpy_version": _version("numpy"),
        "scipy_version": _version("scipy"),
        "hostname": socket.gethostname(),
        "devices": [str(device) for device in jax.devices()],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def figure_to_image(fig, dpi: int = 110):
    """A Matplotlib figure as a PIL image, rendered with the shared style."""
    import matplotlib as mpl
    from PIL import Image

    from ivar_vae.plotting import STYLE

    buffer = io.BytesIO()
    with mpl.rc_context(STYLE):
        fig.savefig(buffer, format="png", dpi=dpi)
    buffer.seek(0)
    return Image.open(buffer)


class NullTracker:
    """Tracking switched off. Every call is accepted and ignored."""

    active = False
    run_id = None
    url = None

    def log(self, metrics: dict, step: int, figures: dict | None = None) -> None:
        pass

    def summary(self, metrics: dict) -> None:
        pass

    def finish(self) -> None:
        pass


class WandbTracker:
    """One Weights & Biases run."""

    active = True

    def __init__(
        self,
        *,
        project: str,
        entity: str | None,
        group: str,
        name: str,
        config: dict,
        job_type: str,
        mode: str,
        directory: str | Path,
        resume_id: str | None = None,
    ):
        import wandb

        self._wandb = wandb
        Path(directory).mkdir(parents=True, exist_ok=True)
        self._run = wandb.init(
            project=project,
            entity=entity,
            group=group,
            name=name,
            config=config,
            job_type=job_type,
            mode=mode,
            dir=str(directory),
            id=resume_id,
            resume="allow" if resume_id else None,
            settings=wandb.Settings(console="off"),
        )
        self.run_id = self._run.id
        self.url = self._run.url if mode == "online" else None

    def log(self, metrics: dict, step: int, figures: dict | None = None) -> None:
        """Log scalars and figures that belong to one step as a single record."""
        record = {key: float(value) for key, value in metrics.items()}
        for name, fig in (figures or {}).items():
            record[f"figures/{name}"] = self._wandb.Image(figure_to_image(fig))
        self._run.log(record, step=int(step))

    def summary(self, metrics: dict) -> None:
        for key, value in metrics.items():
            self._run.summary[key] = value

    def finish(self) -> None:
        self._run.finish()


def start_tracker(
    *,
    project: str,
    entity: str | None,
    mode: str,
    group: str,
    name: str,
    config: dict,
    job_type: str,
    directory: str | Path,
    resume_id: str | None = None,
):
    """A tracker for one run: W&B online or offline, or a no-op when disabled."""
    if mode == "disabled":
        return NullTracker()
    return WandbTracker(
        project=project,
        entity=entity,
        group=group,
        name=name,
        config=config,
        job_type=job_type,
        mode=mode,
        directory=directory,
        resume_id=resume_id,
    )


def log_summary_run(
    *,
    project: str,
    entity: str | None,
    mode: str,
    group: str,
    name: str,
    job_type: str,
    config: dict,
    metrics: dict,
    directory: str | Path,
) -> str | None:
    """Record a set of numbers that does not evolve in time as one tracked run.

    Used for the data validation and the analytical benchmarks, so the reference values
    sit in the same project as the training runs. Returns the run URL when online.
    """
    tracker = start_tracker(
        project=project,
        entity=entity,
        mode=mode,
        group=group,
        name=name,
        config=config,
        job_type=job_type,
        directory=directory,
    )
    numeric = {key: value for key, value in metrics.items() if isinstance(value, (int, float))}
    tracker.log(numeric, 0)
    tracker.summary(numeric)
    tracker.finish()
    return tracker.url

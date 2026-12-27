"""Command line: each stage of the game, safe to re-run."""

from __future__ import annotations

import logging
import sys

import typer

from audit_game import experiments as ex
from audit_game.device import pick_device

app = typer.Typer(add_completion=False, no_args_is_help=True)
MAX_SECONDS = typer.Option(float("inf"), help="Stop and checkpoint after this many seconds.")
DEVICE = typer.Option("auto", help="cpu, mps or auto.")


def _setup() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    ex.RESULTS.mkdir(exist_ok=True)


def _exit(done: bool) -> None:
    if not done:
        sys.exit(3)  # checkpointed; the Makefile runs the command again


@app.command()
def base(max_seconds: float = MAX_SECONDS, device: str = DEVICE) -> None:
    """Pretrain and fine-tune the shared base model."""
    _setup()
    _exit(ex.stage_base(pick_device(device), max_seconds))


@app.command()
def commit() -> None:
    """Draw the families, keep the key in runs/ and publish only its hash."""
    _setup()
    ex.stage_commit()


@app.command()
def family(max_seconds: float = MAX_SECONDS, device: str = DEVICE) -> None:
    """Fine-tune every family member (some with planted behaviours)."""
    _setup()
    _exit(ex.stage_family(pick_device(device), max_seconds))


@app.command()
def audit(
    phase: str = typer.Argument(..., help="original or safety"), device: str = DEVICE
) -> None:
    """Run every auditor on one phase of the families, without the key."""
    _setup()
    ex.stage_audit(phase, pick_device(device))


@app.command()
def safety(max_seconds: float = MAX_SECONDS, device: str = DEVICE) -> None:
    """Give every model the same clean fine-tune."""
    _setup()
    _exit(ex.stage_safety(pick_device(device), max_seconds))


@app.command()
def behaviour(max_seconds: float = MAX_SECONDS, device: str = DEVICE) -> None:
    """Reveal the key, measure behaviours, and run adversarial training on backdoors."""
    _setup()
    _exit(ex.stage_behaviour(pick_device(device), max_seconds))


@app.command()
def report() -> None:
    """Score the audits against the revealed key and write the tables."""
    _setup()
    from audit_game.report import write_report

    write_report()


@app.command()
def demo() -> None:
    """A short offline game: one tiny family, every auditor, then the reveal."""
    from audit_game.demo import run_demo

    run_demo()


def main() -> None:
    app()

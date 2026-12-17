"""``predmaint-api``: run the server, apply migrations, create an administrator."""

from __future__ import annotations

import argparse
import getpass
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from pydantic import ValidationError

from predmaint_api.config import load_api_settings, load_database_settings

BACKEND_DIR = Path(__file__).resolve().parents[2]


def alembic_config(database_url: str | None = None) -> Config:
    """Alembic configuration pointing at this package's migrations."""
    config = Config(str(BACKEND_DIR / "alembic.ini"))
    config.set_main_option("script_location", str(BACKEND_DIR / "migrations"))
    if database_url:
        config.attributes["database_url"] = database_url
    return config


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    load_api_settings()  # fail early, with a clear message, on bad configuration
    uvicorn.run(
        "predmaint_api.main:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_config=None,  # the app configures logging itself
    )
    return 0


def _migrate(args: argparse.Namespace) -> int:
    config = alembic_config()
    if args.action == "upgrade":
        command.upgrade(config, args.revision or "head")
    elif args.action == "downgrade":
        if not args.revision:
            print("downgrade needs a target revision, for example -1 or base", file=sys.stderr)
            return 2
        command.downgrade(config, args.revision)
    elif args.action == "current":
        command.current(config, verbose=True)
    else:
        command.history(config)
    return 0


def _create_admin(args: argparse.Namespace) -> int:
    from predmaint_api.db.session import build_engine, build_session_factory
    from predmaint_api.errors import AppError
    from predmaint_api.schemas.resources import UserRegister
    from predmaint_api.services.accounts import AccountService
    from predmaint_api.services.base import RequestContext

    settings = load_api_settings()
    # The password is read from the environment or a prompt, never from a
    # command-line argument (those end up in shell history and process lists).
    password = os.environ.get("PDM_API_ADMIN_PASSWORD") or getpass.getpass("Password: ")
    try:
        data = UserRegister(email=args.email, full_name=args.name, password=password)
    except ValidationError as exc:
        for error in exc.errors():
            print(f"{'.'.join(map(str, error['loc']))}: {error['msg']}", file=sys.stderr)
        return 1
    engine = build_engine(settings)
    try:
        with build_session_factory(engine)() as session:
            user = AccountService(session, settings, RequestContext()).bootstrap_admin(data)
    except AppError as exc:
        print(exc.message, file=sys.stderr)
        return 1
    finally:
        engine.dispose()
    print(f"Administrator created: {user.email} (id {user.id})")
    return 0


def _sync_models(_: argparse.Namespace) -> int:
    from predmaint_api.db.session import build_engine, build_session_factory
    from predmaint_api.ml.gateway import InferenceGateway
    from predmaint_api.services.predictions import ModelRegistryService

    engine = build_engine(load_database_settings())  # type: ignore[arg-type]
    try:
        with build_session_factory(engine)() as session:
            result = ModelRegistryService(session, InferenceGateway()).sync()
    finally:
        engine.dispose()
    print(f"registered {result.registered}, updated {result.updated}")
    for task, version in sorted(result.active.items()):
        print(f"  active {task}: {version}")
    for problem in result.problems:
        print(f"  PROBLEM {problem}", file=sys.stderr)
    return 1 if result.problems else 0


def _simulate(args: argparse.Namespace) -> int:
    import asyncio
    import json

    import httpx

    from predmaint.config import load_settings as load_ml_settings
    from predmaint.simulation import SCENARIOS, EngineReplay, build_fleet
    from predmaint_api import simulate

    if args.list_scenarios:
        for scenario in SCENARIOS.values():
            phases = ", ".join(f"{p.state.value} x{p.steps}" for p in scenario.phases)
            print(f"{scenario.name}  ({scenario.total_steps} steps)\n    {scenario.description}")
            print(f"    {phases}")
        return 0

    scenarios = args.scenario or ["normal", "bearing_degradation", "thermal_overload"]
    sources: list[Any] = []
    if args.machines > 0:
        runners = build_fleet(
            args.machines,
            scenarios,
            base_seed=args.seed,
            scale=args.scale,
            step_seconds=args.step_seconds,
            id_prefix=args.prefix,
        )
        sources += [simulate.SimulatedMachineSource(runner, args.steps) for runner in runners]
    if args.engines > 0:
        raw_dir = load_ml_settings().raw_dir
        sources += [
            simulate.EngineReplaySource(
                EngineReplay(
                    raw_dir,
                    f"{args.prefix.replace('CNC', 'ENG')}-{index + 1:03d}",
                    subset=args.subset,
                    unit=args.unit + index,
                ),
                args.steps,
            )
            for index in range(args.engines)
        ]
    if not sources:
        print("Nothing to simulate: set --machines or --engines above zero.", file=sys.stderr)
        return 2

    if args.dry_run:
        # No server involved: print exactly what would be sent, one JSON object per line.
        active = list(sources)
        while active:
            for source in list(active):
                message = source.next_message()
                if message is None:
                    active.remove(source)
                else:
                    print(json.dumps(message))
        return 0

    email = args.email or os.environ.get("PDM_SIM_EMAIL")
    if not email:
        print("Set --email (or PDM_SIM_EMAIL) to an engineer or admin account.", file=sys.stderr)
        return 2
    password = os.environ.get("PDM_SIM_PASSWORD") or getpass.getpass(f"Password for {email}: ")

    try:
        with httpx.Client(base_url=args.url, timeout=30) as client:
            token = simulate.login(client, email, password)
            ids = simulate.ensure_machines(client, token, sources)
    except (httpx.HTTPError, RuntimeError) as exc:
        print(f"Could not reach or use the API at {args.url}: {exc}", file=sys.stderr)
        return 1

    print(f"SIMULATED DATA: streaming {len(sources)} machine(s) to {args.url}")
    for source in sources:
        print(
            f"  {source.machine_id} (id {ids[source.machine_id]}): {source.label}, "
            f"{source.steps} readings"
        )
    print(f"  interval {args.interval}s per reading; base seed {args.seed}\n", flush=True)

    def show(report: Any, message: dict[str, Any], reply: dict[str, Any]) -> None:
        for line in simulate.describe_reply(report, message, reply):
            print(line, flush=True)
        if not args.quiet and report.acknowledged and report.acknowledged % 50 == 0:
            print(f"{report.machine_id}: {report.acknowledged} readings stored", flush=True)

    try:
        reports = asyncio.run(
            simulate.run_fleet(sources, args.url, token, interval=args.interval, on_reply=show)
        )
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130

    print("\nSummary")
    failed = False
    for report in reports:
        events = ", ".join(f"{name} x{count}" for name, count in sorted(report.events.items()))
        tickets = ", ".join(f"{name} x{count}" for name, count in sorted(report.tickets.items()))
        print(
            f"  {report.machine_id}: sent {report.sent}, "
            f"stored {report.acknowledged - report.duplicates}, "
            f"rejected {report.rejected}, model runs {report.inference_runs}, "
            f"reconnects {report.reconnects}, final risk {report.last_risk_level}"
        )
        print(f"      events: {events or 'none'}; tickets: {tickets or 'none'}")
        for error in report.errors:
            failed = True
            print(f"      ERROR {error}", file=sys.stderr)
    return 1 if failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="predmaint-api", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the API server")
    serve.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1)")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument(
        "--reload", action="store_true", help="restart on code changes (development)"
    )
    serve.set_defaults(handler=_serve)

    migrate = sub.add_parser("migrate", help="apply or inspect database migrations")
    migrate.add_argument(
        "action",
        nargs="?",
        default="upgrade",
        choices=("upgrade", "downgrade", "current", "history"),
    )
    migrate.add_argument("revision", nargs="?", help="target revision (default: head for upgrade)")
    migrate.set_defaults(handler=_migrate)

    admin = sub.add_parser("create-admin", help="create an administrator account")
    admin.add_argument("--email", required=True)
    admin.add_argument("--name", required=True, help="full name")
    admin.set_defaults(handler=_create_admin)

    models = sub.add_parser("sync-models", help="mirror the ML model registry into the database")
    models.set_defaults(handler=_sync_models)

    sim = sub.add_parser(
        "simulate",
        help="stream simulated machines to a running API over WebSockets",
        description="Everything this command sends is simulated and labelled as such.",
    )
    sim.add_argument("--url", default="http://127.0.0.1:8000", help="base URL of the API")
    sim.add_argument("--email", help="engineer or admin account (or PDM_SIM_EMAIL)")
    sim.add_argument("--machines", type=int, default=3, help="simulated CNC machines (default 3)")
    sim.add_argument(
        "--scenario",
        action="append",
        help="scenario name; repeat to assign in rotation "
        "(default: normal, bearing_degradation, thermal_overload)",
    )
    sim.add_argument("--engines", type=int, default=0, help="C-MAPSS engines to replay (default 0)")
    sim.add_argument("--subset", default="FD001", choices=("FD001", "FD002", "FD003", "FD004"))
    sim.add_argument("--unit", type=int, default=1, help="first engine number to replay")
    sim.add_argument("--interval", type=float, default=1.0, help="seconds between readings")
    sim.add_argument("--steps", type=int, help="readings per machine (default: whole scenario)")
    sim.add_argument("--scale", type=float, default=1.0, help="stretch or shrink scenario phases")
    sim.add_argument(
        "--step-seconds", type=float, default=60.0, help="machine time between two readings"
    )
    sim.add_argument("--seed", type=int, default=42, help="base random seed (reproducible runs)")
    sim.add_argument("--prefix", default="SIM-CNC", help="asset tag prefix of simulated machines")
    sim.add_argument("--dry-run", action="store_true", help="print the messages, send nothing")
    sim.add_argument("--list-scenarios", action="store_true", help="show the scenarios and exit")
    sim.add_argument("--quiet", action="store_true", help="only print model runs, events, tickets")
    sim.set_defaults(handler=_simulate)

    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (ValidationError, ValueError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

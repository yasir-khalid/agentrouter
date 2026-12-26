"""Command line: run the demo agents, the router, a chat, and the evals."""

import asyncio
import json
import uuid
from pathlib import Path
from typing import Annotated

import httpx
import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from agentrouter.config import load_settings

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
registry_app = typer.Typer(no_args_is_help=True, help="Check and reload agent manifests.")
eval_app = typer.Typer(no_args_is_help=True, help="Validate, run and compare evals.")
app.add_typer(registry_app, name="registry")
app.add_typer(eval_app, name="eval")
out = Console()
Url = Annotated[str, typer.Option(help="Address of a running router.")]
ROUTER = "http://127.0.0.1:8080"


def fail(message: str) -> typer.Exit:
    out.print(f"[red]{escape(message)}[/red]")
    return typer.Exit(1)


@app.command()
def agents(host: str = "127.0.0.1") -> None:
    """Start the five demo A2A agents on ports 8101 to 8105."""
    from agentrouter.demo.agents import AGENTS
    from agentrouter.demo.server import busy_ports
    from agentrouter.demo.server import serve as serve_agents

    if busy := busy_ports(host):
        raise fail(f"Already in use: port {', '.join(map(str, busy))}. Are the demo agents running?")
    for agent_id, (_, port, about, _) in AGENTS.items():
        out.print(f"  http://{host}:{port}  [bold]{agent_id}[/bold]  {about}", soft_wrap=True)
    try:
        asyncio.run(serve_agents(host))
    except KeyboardInterrupt:
        pass


@app.command()
def serve(host: str | None = None, port: int | None = None) -> None:
    """Start the router: API and web page."""
    import uvicorn

    from agentrouter.api import create_app
    from agentrouter.llm import LangChainModels, ModelError
    from agentrouter.registry import Registry, RegistryError

    settings = load_settings()
    try:  # fail here with a clear message rather than on the first question
        models = LangChainModels(settings)
        for role in ("interpreter", "planner", "writer"):
            models._model(role)
        snapshot = Registry(settings.registry_dir, settings.snapshot_dir).current
    except (ModelError, RegistryError) as exc:
        raise fail(str(exc)) from exc
    host, port = host or settings.host, port or settings.port
    out.print(f"{len(snapshot.agents)} agents in {snapshot.version}. Open [bold]http://{host}:{port}[/bold]")
    uvicorn.run(create_app(settings), host=host, port=port, log_level="info")


@app.command()
def chat(url: Url = ROUTER, conversation: str | None = None) -> None:
    """Talk to a running router from the terminal."""
    conversation = conversation or f"cli-{uuid.uuid4().hex[:8]}"
    out.print(f"[dim]Conversation {conversation}. Ctrl-D to leave.[/dim]")
    with httpx.Client(base_url=url, timeout=None) as http:
        while True:
            try:
                text = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                out.print()
                return
            if text:
                _say(http, conversation, text)


def _say(http: httpx.Client, conversation: str, text: str) -> None:
    body = {"message": text, "client_message_id": str(uuid.uuid4())}
    try:
        with http.stream("POST", f"/conversations/{conversation}/messages/stream", json=body) as response:
            if response.status_code != 200:
                response.read()
                out.print(f"[red]{escape(response.text)}[/red]")
                return
            kind = ""
            for line in response.iter_lines():
                if line.startswith("event:"):
                    kind = line[6:].strip()
                elif line.startswith("data:"):
                    _show(kind, json.loads(line[5:]))
    except httpx.HTTPError as exc:
        out.print(f"[red]Cannot reach the router at {http.base_url}: {escape(type(exc).__name__)}[/red]")


def _show(kind: str, data: dict) -> None:
    if kind == "task_started":
        verb = "resumed" if data.get("resumed") else "started"
        out.print(f"[dim]  {data['task_id']} {data['agent_id']} {verb}[/dim]")
    elif kind == "task_finished":
        out.print(f"[dim]  {data['task_id']} {data['agent_id']} {data['state']}[/dim]")
    elif kind == "error":
        out.print(f"[red]{escape(data['message'])}[/red]")
    elif kind == "done":
        for earlier in data["recovered"]:
            out.print(f"\n[dim]Finished after an interruption:[/dim]\n{escape(earlier)}", soft_wrap=True)
        out.print(f"\n{escape(data['text'].replace('**', ''))}", soft_wrap=True)


@registry_app.command("check")
def registry_check(directory: Annotated[Path | None, typer.Argument()] = None) -> None:
    """Check every manifest without loading it into a router."""
    from agentrouter.registry import RegistryError, Snapshot, read_manifests

    directory = directory or load_settings().registry_dir
    try:
        snapshot = Snapshot.build(read_manifests(directory))
    except RegistryError as exc:
        raise fail("\n".join(exc.errors)) from exc
    table = Table("id", "version", "owner", "status", "url", title=snapshot.version)
    for a in snapshot.agents:
        table.add_row(a.id, a.version, a.owner, a.status, a.url)
    out.print(table)


@registry_app.command("reload")
def registry_reload(url: Url = ROUTER) -> None:
    """Ask a running router to load the manifests again."""
    try:
        response = httpx.post(f"{url}/registry/reload", timeout=30)
    except httpx.HTTPError as exc:
        raise fail(f"Cannot reach the router at {url}") from exc
    if response.status_code != 200:
        detail = response.json().get("detail", {})
        raise fail("\n".join(detail.get("errors", [response.text])))
    out.print_json(data=response.json())


CASES = Path("evals/cases")


@eval_app.command("validate")
def eval_validate(cases: Path = CASES) -> None:
    """Check the eval files without calling a model."""
    from agentrouter.evals.validate import validate_suite

    report = validate_suite(cases)
    if report.errors:
        raise fail("\n".join(report.errors))
    out.print(f"{report.cases} cases, {report.turns} turns. {report.summary}", soft_wrap=True)


@eval_app.command("coverage")
def eval_coverage(cases: Path = CASES, to: Path = Path("docs/eval-coverage.md")) -> None:
    """Write the table of requirements, failure modes and cases."""
    from agentrouter.evals.validate import coverage_markdown

    to.write_text(coverage_markdown(cases), "utf-8")
    out.print(f"Wrote {to}")


@eval_app.command("run")
def eval_run(
    cases: Path = CASES,
    only: Annotated[
        str, typer.Option(help="Run cases whose id, file or tag contains this. Separate several with commas.")
    ] = "",
    repeat: Annotated[int, typer.Option(min=1, help="Times to run each case.")] = 3,
    parallel: Annotated[int, typer.Option(min=1, help="Cases to run at once.")] = 4,
    reports: Path = Path("evals/reports"),
    name: Annotated[str, typer.Option(help="Report name; a timestamp by default.")] = "",
    without: Annotated[
        list[str] | None, typer.Option(help="Leave this agent out of every case, for a before/after run.")
    ] = None,
    pad: Annotated[
        int, typer.Option(min=0, max=100, help="Add at least this many distractor agents to every case.")
    ] = 0,
) -> None:
    """Run the evals against live models. This costs money."""
    from agentrouter.evals.runner import run_suite
    from agentrouter.llm import ModelError

    try:
        path, passed, total = asyncio.run(
            run_suite(
                load_settings(), cases, only, repeat, parallel, reports, name, without or [], pad, out.print
            )
        )
    except ModelError as exc:
        raise fail(str(exc)) from exc
    out.print(f"\n{passed} of {total} cases passed every run. Report: {path}")
    if passed < total:
        raise typer.Exit(1)


@eval_app.command("compare")
def eval_compare(before: Path, after: Path) -> None:
    """Show which cases flipped between two JSON reports."""
    from agentrouter.evals.compare import compare

    out.print(compare(json.loads(before.read_text()), json.loads(after.read_text())), markup=False)


def main() -> None:
    app()

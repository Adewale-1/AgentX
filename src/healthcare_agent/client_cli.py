"""
CLI Client for Healthcare Green Agent

Provides a command-line interface for sending clinical assessment requests
to the Healthcare Green Agent.
"""

import sys
import json
import asyncio
from pathlib import Path
from typing import Any
import tomllib
from a2a.types import (
    AgentCard,
    Message,
    TaskStatusUpdateEvent,
    TaskArtifactUpdateEvent,
    Part,
    TextPart,
    DataPart,
)
from healthcare_agent.client import send_message
from healthcare_agent.models import ClinicalTask, TaskType


def print_parts(parts: list[Part], task_state: str | None = None):
    """Print message parts with optional state prefix."""
    text_parts = []
    data_parts = []

    for part in parts:
        if isinstance(part.root, TextPart):
            try:
                data_item = json.loads(part.root.text)
                data_parts.append(data_item)
            except Exception:
                text_parts.append(part.root.text.strip())
        elif isinstance(part.root, DataPart):
            data_parts.append(part.root.data)
    output = []
    if task_state:
        output.append(f"[Status: {task_state}]")
    if text_parts:
        output.append("\n".join(text_parts))
    if data_parts:
        output.extend(json.dumps(item, indent=2) for item in data_parts)
    print("\n".join(output) + "\n")


async def event_consumer(event, card: AgentCard):
    """Consume and display streaming events."""
    match event:
        case Message() as msg:
            print_parts(msg.parts)

        case (task, TaskStatusUpdateEvent() as status_event):
            status = status_event.status
            parts = status.message.parts if status.message else []
            print_parts(parts, status.state.value)
            if status.state.value == "completed":
                if task.artifacts:
                    print("=== Artifacts ===")
                    for artifact in task.artifacts:
                        print_parts(artifact.parts)

        case (task, TaskArtifactUpdateEvent() as artifact_event):
            print_parts(artifact_event.artifact.parts, "Artifact update")

        case task, None:
            status = task.status
            parts = status.message.parts if status.message else []
            print_parts(parts, task.status.state.value)

        case _:
            print("Unhandled event")


def parse_scenario_toml(data: dict[str, Any]) -> tuple[ClinicalTask, str]:
    """
    Parse a scenario TOML file into a ClinicalTask and endpoint.
    Expected TOML structure:
    
    [green_agent]
    endpoint = "http://127.0.0.1:9019"

    [task]
    patient_id = 1000123
    task_type = "general_assessment"
    time_horizon_hours = 24
    query = "Assess patient condition"
    """
    green = data.get("green_agent")
    if not isinstance(green, dict) or "endpoint" not in green:
        raise ValueError("green_agent.endpoint is required in TOML")
    green_endpoint: str = green["endpoint"]

    task_data = data.get("task", {})

    task = ClinicalTask(
        patient_id=task_data.get("patient_id", 1000123),
        task_type=TaskType(task_data.get("task_type", "general_assessment")),
        time_horizon_hours=task_data.get("time_horizon_hours"),
        query=task_data.get("query"),
        context=task_data.get("context", {}),
    )
    return task, green_endpoint


async def run_from_toml(toml_path: Path):
    """Run assessment from a TOML scenario file."""
    toml_data = toml_path.read_text()
    data = tomllib.loads(toml_data)

    task, green_url = parse_scenario_toml(data)

    print(f"Sending clinical task to {green_url}")
    print(f"Task: {task.model_dump_json(indent=2)}\n")

    msg = task.model_dump_json()
    await send_message(msg, green_url, streaming=True, consumer=event_consumer)


async def run_direct(
    endpoint: str,
    patient_id: int,
    task_type: str = "general_assessment",
    time_horizon: float | None = None,
    query: str | None = None,
):
    """Run assessment with direct parameters."""
    task = ClinicalTask(
        patient_id=patient_id,
        task_type=TaskType(task_type),
        time_horizon_hours=time_horizon,
        query=query,
    )
    print(f"Sending clinical task to {endpoint}")
    print(f"Task: {task.model_dump_json(indent=2)}\n")
    msg = task.model_dump_json()
    await send_message(msg, endpoint, streaming=True, consumer=event_consumer)


async def main():
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Healthcare Green Agent CLI Client")

    subparsers = parser.add_subparsers(dest="command", help="Commands")
    # Scenario subcommand
    scenario_parser = subparsers.add_parser(
        "scenario", help="Run from a TOML scenario file"
    )
    scenario_parser.add_argument(
        "toml_file", type=Path, help="Path to scenario TOML file"
    )
    # Direct subcommand
    direct_parser = subparsers.add_parser(
        "assess", help="Run assessment with direct parameters"
    )
    direct_parser.add_argument(
        "--endpoint",
        type=str,
        default="http://127.0.0.1:9019",
        help="Healthcare agent endpoint URL",
    )
    direct_parser.add_argument(
        "--patient-id", type=int, required=True, help="Patient ID to assess"
    )
    direct_parser.add_argument(
        "--task-type",
        type=str,
        default="general_assessment",
        choices=[t.value for t in TaskType],
        help="Type of clinical task",
    )
    direct_parser.add_argument(
        "--time-horizon", type=float, default=None, help="Hours of data to include"
    )
    direct_parser.add_argument(
        "--query", type=str, default=None, help="Natural language query"
    )
    args = parser.parse_args()

    if args.command == "scenario":
        if not args.toml_file.exists():
            print(f"File not found: {args.toml_file}")
            sys.exit(1)
        await run_from_toml(args.toml_file)

    elif args.command == "assess":
        await run_direct(
            endpoint=args.endpoint,
            patient_id=args.patient_id,
            task_type=args.task_type,
            time_horizon=args.time_horizon,
            query=args.query,
        )

    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())

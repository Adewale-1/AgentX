"""
A2A Client for Healthcare Green Agent

Provides messaging utilities for communicating with the Healthcare Green Agent
following the A2A protocol specification.
"""

import asyncio
import json
from uuid import uuid4
import httpx
from a2a.client import (
    A2ACardResolver,
    ClientConfig,
    ClientFactory,
    Consumer,
)
from a2a.types import (
    Message,
    Part,
    Role,
    TextPart,
    DataPart,
)
from healthcare_agent.models import ClinicalTask, PatientObservation


DEFAULT_TIMEOUT = 300


def create_message(
    *, role: Role = Role.user, text: str, context_id: str | None = None
) -> Message:
    """Create an A2A message with the given content."""
    return Message(
        kind="message",
        role=role,
        parts=[Part(TextPart(kind="text", text=text))],
        message_id=uuid4().hex,
        context_id=context_id,
    )


def merge_parts(parts: list[Part]) -> str:
    """Merge message parts into a single string."""
    chunks = []
    for part in parts:
        if isinstance(part.root, TextPart):
            chunks.append(part.root.text)
        elif isinstance(part.root, DataPart):
            chunks.append(str(part.root.data))
    return "\n".join(chunks)


async def send_clinical_task(
    task: ClinicalTask,
    base_url: str,
    context_id: str | None = None,
    streaming: bool = False,
    consumer: Consumer | None = None,
) -> dict:
    """
    Send a clinical task to the Healthcare Green Agent.

    Args:
        task: The ClinicalTask to send
        base_url: Base URL of the Healthcare Green Agent
        context_id: Optional context ID for conversation tracking
        streaming: Whether to use streaming mode
        consumer: Optional event consumer for streaming

    Returns:
        Dictionary with context_id, response, and status
    """
    message = task.model_dump_json()
    return await send_message(
        message=message,
        base_url=base_url,
        context_id=context_id,
        streaming=streaming,
        consumer=consumer,
    )


async def send_message(
    message: str,
    base_url: str,
    context_id: str | None = None,
    streaming: bool = False,
    consumer: Consumer | None = None,
) -> dict:
    """
    Send a message to an A2A agent.

    Args:
        message: The message content (usually JSON)
        base_url: Base URL of the agent
        context_id: Optional context ID
        streaming: Whether to use streaming mode
        consumer: Optional event consumer

    Returns:
        Dictionary with context_id, response, and status (if exists)
    """
    async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT) as httpx_client:
        resolver = A2ACardResolver(httpx_client=httpx_client, base_url=base_url)
        agent_card = await resolver.get_agent_card()

        config = ClientConfig(
            httpx_client=httpx_client,
            streaming=streaming,
        )
        factory = ClientFactory(config)
        client = factory.create(agent_card)

        if consumer:
            await client.add_event_consumer(consumer)

        outbound_msg = create_message(text=message, context_id=context_id)
        last_event = None
        outputs = {"response": "", "context_id": None}

        async for event in client.send_message(outbound_msg):
            last_event = event

        match last_event:
            case Message() as msg:
                outputs["context_id"] = msg.context_id
                outputs["response"] += merge_parts(msg.parts)

            case (task, update):
                outputs["context_id"] = task.context_id
                outputs["status"] = task.status.state.value
                msg = task.status.message
                if msg:
                    outputs["response"] += merge_parts(msg.parts)
                if task.artifacts:
                    for artifact in task.artifacts:
                        outputs["response"] += merge_parts(artifact.parts)

            case _:
                pass

        return outputs


def parse_observation_from_response(response: str) -> PatientObservation | None:
    """
    Parse a PatientObservation from the agent response.

    Args:
        response: The raw response string from the agent

    Returns:
        PatientObservation if parsing successful, None otherwise
    """
    try:
        # Try to find JSON in the response
        lines = response.split("\n")
        for i, line in enumerate(lines):
            if line.strip().startswith("{"):
                # Try to parse from this line onwards
                json_str = "\n".join(lines[i:])
                try:
                    data = json.loads(json_str)
                    return PatientObservation(**data)
                except (json.JSONDecodeError, ValueError):
                    continue
        return None
    except Exception:
        return None

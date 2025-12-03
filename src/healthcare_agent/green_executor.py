"""
Healthcare Green Agent Executor

Implements the A2A protocol executor for clinical assessments.
Orchestrates evaluations of clinical agents using MIMIC-IV patient data.
"""

import argparse
import asyncio
import contextlib
import logging
from abc import abstractmethod
from datetime import datetime
from typing import Any
import uvicorn
from dotenv import load_dotenv
from pydantic import ValidationError
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentSkill,
    InvalidParamsError,
    Task,
    TaskState,
    UnsupportedOperationError,
    InternalError,
    Part,
    TextPart,
)
from a2a.utils import new_agent_text_message, new_task
from a2a.utils.errors import ServerError
from healthcare_agent.models import (
    ClinicalTask,
    PatientObservation,
    EvalRequest,
    EvalResult,
    TaskType,
    ObservationType,
    Severity,
)
from healthcare_agent.patient_state import PatientState, PatientStateManager

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("healthcare_green_agent")


# ============================================================================
# Abstract Green Agent Interface
# ============================================================================
class HealthcareGreenAgent:
    """
    Abstract base class for Healthcare Green Agents.

    Subclass this to implement specific clinical assessment scenarios.
    """

    @abstractmethod
    async def run_assessment(
        self,
        task: ClinicalTask,
        patient_state: PatientState,
        updater: TaskUpdater,
    ) -> PatientObservation:
        """
        Run a clinical assessment on the patient.

        Args:
            task: The clinical task to perform
            patient_state: Patient data state object
            updater: A2A task updater for progress reporting

        Returns:
            PatientObservation containing assessment results
        """
        pass

    @abstractmethod
    def validate_task(self, task: ClinicalTask) -> tuple[bool, str]:
        """
        Validate a clinical task request.

        Args:
            task: The task to validate

        Returns:
            Tuple of (is_valid, error_message)
        """
        pass


class HelloWorldHealthcareAgent(HealthcareGreenAgent):
    """
    Simple "Hello World" Healthcare Agent for testing A2A connectivity.

    This is the baseline implementation that simply acknowledges
    requests and returns a basic observation.
    """

    def __init__(self, data_dir: str = "data/mimic_iv"):
        self._state_manager = PatientStateManager(data_dir)

    def validate_task(self, task: ClinicalTask) -> tuple[bool, str]:
        """Validate the clinical task."""
        if task.patient_id <= 0:
            return False, "Invalid patient_id: must be positive integer"
        return True, "ok"

    async def run_assessment(
        self,
        task: ClinicalTask,
        patient_state: PatientState,
        updater: TaskUpdater,
    ) -> PatientObservation:
        """
        Run a simple "Hello World" assessment.

        This baseline implementation:
        1. Acknowledges the task
        2. Retrieves basic patient info
        3. Returns a greeting observation
        """
        logger.info(f"Starting Hello World assessment for patient {task.patient_id}")

        # Report progress
        await updater.update_status(
            TaskState.working,
            new_agent_text_message(
                f"Processing assessment for Patient {task.patient_id}..."
            ),
        )

        # Apply time windowing if specified
        if task.time_horizon_hours is not None:
            patient_state = patient_state.get_state_at_time(task.time_horizon_hours)

        # Build findings list
        findings = [
            f"Patient ID: {patient_state.patient.patient_id}",
            f"Age: {patient_state.patient.age} years",
            f"Gender: {patient_state.patient.gender.value}",
        ]

        if patient_state.admission:
            findings.append(f"Admission Type: {patient_state.admission.admission_type}")
            if patient_state.admission.chief_complaint:
                findings.append(
                    f"Chief Complaint: {patient_state.admission.chief_complaint}"
                )

        findings.append(f"Available Vitals: {len(patient_state.vitals)} measurements")
        findings.append(f"Available Labs: {len(patient_state.labs)} results")

        # Create observation
        observation = PatientObservation(
            patient_id=task.patient_id,
            observation_type=ObservationType.ASSESSMENT,
            timestamp=datetime.utcnow(),
            findings=findings,
            assessment="Hello World! Healthcare Green Agent successfully connected and processed patient data.",
            severity=Severity.NORMAL,
            recommendations=[
                "This is a test assessment - implement clinical logic for real assessments"
            ],
            confidence=1.0,
            raw_data={
                "task_type": task.task_type.value,
                "time_horizon": task.time_horizon_hours,
                "query": task.query,
                "vitals_count": len(patient_state.vitals),
                "labs_count": len(patient_state.labs),
            },
        )

        logger.info(f"Completed Hello World assessment: {observation.assessment}")
        return observation


# ============================================================================
# A2A Executor Implementation
# ============================================================================
class HealthcareGreenExecutor(AgentExecutor):
    """
    A2A Protocol Executor for Healthcare Green Agent.

    Handles the A2A message flow:
    1. Receives assessment_request with ClinicalTask
    2. Loads patient state from MIMIC-IV data
    3. Delegates to the healthcare agent for assessment
    4. Returns PatientObservation as A2A response
    """
    def __init__(
        self,
        agent: HealthcareGreenAgent,
        state_manager: PatientStateManager,
    ):
        self.agent = agent
        self.state_manager = state_manager

    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        """Execute the A2A assessment request."""
        request_text = context.get_user_input()
        # Parse the clinical task
        try:
            task = ClinicalTask.model_validate_json(request_text)
            ok, msg = self.agent.validate_task(task)
            if not ok:
                raise ServerError(error=InvalidParamsError(message=msg))
        except ValidationError as e:
            raise ServerError(error=InvalidParamsError(message=e.json()))

        # Create A2A task
        msg = context.message
        if msg:
            a2a_task = new_task(msg)
            await event_queue.enqueue_event(a2a_task)
        else:
            raise ServerError(error=InvalidParamsError(message="Missing message."))
        updater = TaskUpdater(event_queue, a2a_task.id, a2a_task.context_id)
        await updater.update_status(
            TaskState.working,
            new_agent_text_message(
                f"Starting clinical assessment for Patient {task.patient_id}.\n"
                f"Task Type: {task.task_type.value}",
                context_id=context.context_id,
            ),
        )

        try:
            # Load patient state
            try:
                patient_state = self.state_manager.get_patient(task.patient_id)
            except (FileNotFoundError, ValueError) as e:
                # If patient data not found, create minimal state for demo
                logger.warning(f"Patient data not found: {e}. Creating demo state.")
                from healthcare_agent.models import CorePatient, Gender

                patient_state = PatientState(
                    patient=CorePatient(
                        patient_id=task.patient_id,
                        age=55,
                        gender=Gender.UNKNOWN,
                    )
                )
            # Run assessment
            observation = await self.agent.run_assessment(task, patient_state, updater)
            # Return result as artifact
            await updater.add_artifact(
                parts=[
                    Part(root=TextPart(text=observation.assessment)),
                    Part(root=TextPart(text=observation.model_dump_json(indent=2))),
                ],
                name="Clinical Assessment Result",
            )

            await updater.complete()

        except Exception as e:
            logger.error(f"Assessment error: {e}", exc_info=True)
            await updater.failed(
                new_agent_text_message(
                    f"Assessment failed: {e}", context_id=context.context_id
                )
            )
            raise ServerError(error=InternalError(message=str(e)))

    async def cancel(
        self,
        request: RequestContext,
        event_queue: EventQueue,
    ) -> Task | None:
        """Cancel is not supported."""
        raise ServerError(error=UnsupportedOperationError())


# ============================================================================
# Agent Card Configuration
# ============================================================================
def healthcare_agent_card(agent_name: str, card_url: str) -> AgentCard:
    """Create the A2A agent card for the Healthcare Green Agent."""

    skill = AgentSkill(
        id="clinical_assessment",
        name="Clinical Patient Assessment",
        description=(
            "Performs clinical assessments on patients using MIMIC-IV data. "
            "Supports diagnosis, treatment recommendations, risk assessment, "
            "lab interpretation, and vital sign monitoring tasks."
        ),
        tags=["healthcare", "clinical", "mimic", "assessment"],
        examples=[
            """{
  "task_type": "general_assessment",
  "patient_id": 1000123,
  "time_horizon_hours": 24,
  "query": "Provide an initial assessment of this patient's condition"
}""",
            """{
  "task_type": "risk_assessment",
  "patient_id": 1000456,
  "query": "Assess sepsis risk based on current vitals and labs"
}""",
        ],
    )
    return AgentCard(
        name=agent_name,
        description=(
            "Healthcare Green Agent for clinical patient assessments. "
            "Uses MIMIC-IV clinical data to provide evidence-based assessments, "
            "supporting the AgentX Competition evaluation framework."
        ),
        url=card_url,
        version="0.1.0",
        default_input_modes=["text"],
        default_output_modes=["text"],
        capabilities=AgentCapabilities(streaming=True),
        skills=[skill],
    )


# ============================================================================
# Server Entry Point
# ============================================================================
async def run_server(
    host: str = "127.0.0.1",
    port: int = 9019,
    card_url: str | None = None,
    data_dir: str = "data/mimic_iv",
):
    """Run the Healthcare Green Agent server."""

    agent_url = card_url or f"http://{host}:{port}/"

    # Initialize components
    state_manager = PatientStateManager(data_dir)
    agent = HelloWorldHealthcareAgent(data_dir)
    executor = HealthcareGreenExecutor(agent, state_manager)
    agent_card = healthcare_agent_card("HealthcareGreenAgent", agent_url)
    request_handler = DefaultRequestHandler(
        agent_executor=executor,
        task_store=InMemoryTaskStore(),
    )
    server = A2AStarletteApplication(
        agent_card=agent_card,
        http_handler=request_handler,
    )
    logger.info(f"Starting Healthcare Green Agent at {agent_url}")
    uvicorn_config = uvicorn.Config(
        server.build(),
        host=host,
        port=port,
        log_level="info",
    )
    uvicorn_server = uvicorn.Server(uvicorn_config)
    await uvicorn_server.serve()


def main():
    """CLI entry point for the Healthcare Green Agent."""
    parser = argparse.ArgumentParser(
        description="Healthcare Green Agent - A2A Clinical Assessment Server"
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host to bind the server (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port", type=int, default=9019, help="Port to bind the server (default: 9019)"
    )
    parser.add_argument(
        "--card-url", type=str, help="External URL to provide in the agent card"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/mimic_iv",
        help="Directory containing MIMIC-IV data files",
    )
    args = parser.parse_args()
    asyncio.run(
        run_server(
            host=args.host,
            port=args.port,
            card_url=args.card_url,
            data_dir=args.data_dir,
        )
    )


if __name__ == "__main__":
    main()

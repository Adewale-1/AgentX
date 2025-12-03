"""
Unit Tests for Pydantic Models

Tests the data models used for A2A protocol communication.
"""

import pytest
from datetime import datetime
from healthcare_agent.models import (
    ClinicalTask,
    PatientObservation,
    CorePatient,
    Admission,
    VitalSign,
    LabResult,
    EvalRequest,
    EvalResult,
    TaskType,
    ObservationType,
    Severity,
    Gender,
)

class TestClinicalTask:
    """Test ClinicalTask input model."""
    def test_minimal_task(self):
        """Test creating task with minimal required fields."""
        task = ClinicalTask(patient_id=123)
        assert task.patient_id == 123
        assert task.task_type == TaskType.GENERAL_ASSESSMENT
        assert task.time_horizon_hours is None
        assert task.query is None

    def test_full_task(self):
        """Test creating task with all fields."""
        task = ClinicalTask(
            task_type=TaskType.DIAGNOSIS,
            patient_id=456,
            time_horizon_hours=24.0,
            query="What is the likely diagnosis?",
            context={"urgency": "high"},
        )
        assert task.task_type == TaskType.DIAGNOSIS
        assert task.patient_id == 456
        assert task.time_horizon_hours == 24.0
        assert task.query == "What is the likely diagnosis?"
        assert task.context["urgency"] == "high"

    def test_task_serialization(self):
        """Test task JSON serialization."""
        task = ClinicalTask(
            patient_id=789,
            task_type=TaskType.RISK_ASSESSMENT,
            query="Assess sepsis risk",
        )
        json_str = task.model_dump_json()
        restored = ClinicalTask.model_validate_json(json_str)

        assert restored.patient_id == task.patient_id
        assert restored.task_type == task.task_type
        assert restored.query == task.query


class TestPatientObservation:
    """Test PatientObservation output model."""
    def test_minimal_observation(self):
        """Test creating observation with minimal fields."""
        obs = PatientObservation(
            patient_id=123,
            observation_type=ObservationType.ASSESSMENT,
            assessment="Patient appears stable",
        )
        assert obs.patient_id == 123
        assert obs.observation_type == ObservationType.ASSESSMENT
        assert obs.assessment == "Patient appears stable"
        assert obs.findings == []
        assert obs.confidence == 1.0

    def test_full_observation(self):
        """Test creating observation with all fields."""
        obs = PatientObservation(
            patient_id=456,
            observation_type=ObservationType.DIAGNOSIS,
            timestamp=datetime(2024, 1, 15, 10, 30),
            findings=["Elevated troponin", "ST elevation"],
            assessment="Acute myocardial infarction suspected",
            severity=Severity.CRITICAL,
            recommendations=["Immediate cardiology consult", "Prepare for cath lab"],
            confidence=0.85,
            raw_data={"troponin": 0.25},
        )
        assert obs.severity == Severity.CRITICAL
        assert len(obs.findings) == 2
        assert len(obs.recommendations) == 2
        assert obs.confidence == 0.85

    def test_observation_serialization(self):
        """Test observation JSON serialization."""
        obs = PatientObservation(
            patient_id=789,
            observation_type=ObservationType.LAB_RESULT,
            assessment="Labs within normal limits",
            severity=Severity.NORMAL,
        )
        json_str = obs.model_dump_json()
        restored = PatientObservation.model_validate_json(json_str)

        assert restored.patient_id == obs.patient_id
        assert restored.severity == obs.severity


class TestCorePatient:
    """Test CorePatient demographics model."""
    def test_patient_creation(self):
        """Test creating patient demographics."""
        patient = CorePatient(
            patient_id=1000123, age=65, gender=Gender.MALE, anchor_year=2150
        )
        assert patient.patient_id == 1000123
        assert patient.age == 65
        assert patient.gender == Gender.MALE

    def test_patient_age_validation(self):
        """Test age validation bounds."""
        with pytest.raises(ValueError):
            CorePatient(patient_id=1, age=-1, gender=Gender.MALE)

        with pytest.raises(ValueError):
            CorePatient(patient_id=1, age=200, gender=Gender.MALE)


class TestVitalSign:
    """Test VitalSign model."""
    def test_vital_creation(self):
        """Test creating vital sign measurement."""
        vital = VitalSign(
            charttime=datetime(2024, 1, 15, 10, 30),
            itemid=220045,
            label="Heart Rate",
            value=72.0,
            valueuom="bpm",
        )
        assert vital.label == "Heart Rate"
        assert vital.value == 72.0
        assert vital.valueuom == "bpm"


class TestLabResult:
    """Test LabResult model."""

    def test_lab_creation(self):
        """Test creating lab result."""
        lab = LabResult(
            charttime=datetime(2024, 1, 15, 10, 30),
            itemid=50912,
            label="Creatinine",
            value="1.2",
            valuenum=1.2,
            valueuom="mg/dL",
            ref_range_lower=0.7,
            ref_range_upper=1.3,
        )
        assert lab.label == "Creatinine"
        assert lab.valuenum == 1.2
        assert lab.flag is None  # Within normal range

    def test_abnormal_lab(self):
        """Test creating abnormal lab result."""
        lab = LabResult(
            charttime=datetime(2024, 1, 15, 10, 30),
            itemid=51301,
            label="White Blood Cell Count",
            value="18.5",
            valuenum=18.5,
            valueuom="K/uL",
            ref_range_lower=4.5,
            ref_range_upper=11.0,
            flag="abnormal",
        )
        assert lab.flag == "abnormal"


class TestEvalRequest:
    """Test A2A EvalRequest model."""

    def test_eval_request_creation(self):
        """Test creating evaluation request."""
        req = EvalRequest(
            participants={"clinical_agent": "http://localhost:9001"},
            config={"patient_id": 1000123, "task_type": "diagnosis"},
        )
        assert "clinical_agent" in req.participants
        assert req.config["patient_id"] == 1000123


class TestEvalResult:
    """Test A2A EvalResult model."""
    def test_eval_result_creation(self):
        """Test creating evaluation result."""
        result = EvalResult(
            winner="clinical_agent",
            scores={"clinical_agent": 0.85},
            detail={"diagnostic_accuracy": 0.9, "reasoning_quality": 0.8},
        )
        assert result.winner == "clinical_agent"
        assert result.scores["clinical_agent"] == 0.85


class TestEnums:
    """Test enum types."""
    def test_task_types(self):
        """Test all task types are valid."""
        for task_type in TaskType:
            task = ClinicalTask(patient_id=1, task_type=task_type)
            assert task.task_type == task_type

    def test_severity_levels(self):
        """Test all severity levels."""
        for severity in Severity:
            obs = PatientObservation(
                patient_id=1,
                observation_type=ObservationType.ASSESSMENT,
                assessment="Test",
                severity=severity,
            )
            assert obs.severity == severity

    def test_gender_values(self):
        """Test gender enum values."""
        assert Gender.MALE.value == "M"
        assert Gender.FEMALE.value == "F"
        assert Gender.OTHER.value == "O"
        assert Gender.UNKNOWN.value == "U"

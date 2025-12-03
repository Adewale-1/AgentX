"""
Pydantic models for Healthcare Green Agent I/O

Defines the data structures for clinical tasks and patient observations
following FHIR-inspired patterns for healthcare data exchange.
"""

from datetime import datetime
from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field, HttpUrl


# Enums for Clinical Data Types
class Gender(str, Enum):
    """Patient gender classification"""
    MALE = "M"
    FEMALE = "F"
    OTHER = "O"
    UNKNOWN = "U"

class TaskType(str, Enum):
    """Types of clinical assessment tasks"""
    DIAGNOSIS = "diagnosis"
    TREATMENT_RECOMMENDATION = "treatment_recommendation"
    RISK_ASSESSMENT = "risk_assessment"
    LAB_INTERPRETATION = "lab_interpretation"
    VITAL_MONITORING = "vital_monitoring"
    GENERAL_ASSESSMENT = "general_assessment"

class Severity(str, Enum):
    """Clinical severity levels"""
    CRITICAL = "critical"
    HIGH = "high"
    MODERATE = "moderate"
    LOW = "low"
    NORMAL = "normal"


class ObservationType(str, Enum):
    """Types of patient observations"""
    VITAL_SIGN = "vital_sign"
    LAB_RESULT = "lab_result"
    MEDICATION = "medication"
    DIAGNOSIS = "diagnosis"
    PROCEDURE = "procedure"
    ASSESSMENT = "assessment"
    NOTE = "note"


# ============================================================================
# Core Patient Demographics
# ============================================================================
class CorePatient(BaseModel):
    """
    Core patient demographic information extracted from MIMIC-IV patients table.

    Attributes:
        patient_id: Unique patient identifier (subject_id in MIMIC-IV)
        age: Patient age at admission
        gender: Patient gender (M/F/O/U)
        anchor_year: Reference year for age calculation
        dod: Date of death if applicable
    """
    patient_id: int = Field(..., description="Unique patient identifier (subject_id)")
    age: int = Field(..., ge=0, le=130, description="Patient age at admission")
    gender: Gender = Field(..., description="Patient gender")
    anchor_year: Optional[int] = Field(None, description="Reference year for MIMIC-IV")
    dod: Optional[datetime] = Field(None, description="Date of death if applicable")


class Admission(BaseModel):
    """
    Hospital admission information from MIMIC-IV admissions table.

    Attributes:
        hadm_id: Unique hospital admission ID
        admittime: Admission timestamp
        dischtime: Discharge timestamp
        admission_type: Type of admission (EMERGENCY, ELECTIVE, etc.)
        admission_location: Where patient was admitted from
        discharge_location: Where patient was discharged to
        insurance: Patient insurance type
        language: Patient primary language
        marital_status: Patient marital status
        race: Patient race/ethnicity
        chief_complaint: Primary reason for admission
    """
    hadm_id: int = Field(..., description="Hospital admission ID")
    admittime: datetime = Field(..., description="Admission timestamp")
    dischtime: Optional[datetime] = Field(None, description="Discharge timestamp")
    admission_type: str = Field(
        ..., description="Admission type (EMERGENCY, ELECTIVE, etc.)"
    )
    admission_location: Optional[str] = Field(
        None, description="Admission source location"
    )
    discharge_location: Optional[str] = Field(None, description="Discharge destination")
    insurance: Optional[str] = Field(None, description="Insurance type")
    language: Optional[str] = Field(None, description="Primary language")
    marital_status: Optional[str] = Field(None, description="Marital status")
    race: Optional[str] = Field(None, description="Race/ethnicity")
    chief_complaint: Optional[str] = Field(
        None, description="Chief complaint on admission"
    )


# ============================================================================
# Clinical Observations (Time-Series Data)
# ============================================================================
class VitalSign(BaseModel):
    """
    Single vital sign measurement from MIMIC-IV chartevents.
    
    Attributes:
        charttime: Time of measurement
        itemid: MIMIC item identifier
        label: Human-readable vital sign name
        value: Measured value
        valueuom: Unit of measurement
    """
    charttime: datetime = Field(..., description="Time of measurement")
    itemid: int = Field(..., description="MIMIC item identifier")
    label: str = Field(..., description="Vital sign name (e.g., 'Heart Rate')")
    value: float = Field(..., description="Measured value")
    valueuom: Optional[str] = Field(None, description="Unit of measurement")


class LabResult(BaseModel):
    """
    Single laboratory result from MIMIC-IV labevents.

    Attributes:
        charttime: Time specimen was charted
        itemid: MIMIC item identifier
        label: Lab test name
        value: Result value (may be numeric or text)
        valuenum: Numeric value if applicable
        valueuom: Unit of measurement
        ref_range_lower: Lower reference range
        ref_range_upper: Upper reference range
        flag: Abnormal flag (abnormal, delta, etc.)
    """
    charttime: datetime = Field(..., description="Time of lab result")
    itemid: int = Field(..., description="MIMIC item identifier")
    label: str = Field(..., description="Lab test name")
    value: str = Field(..., description="Result value (text)")
    valuenum: Optional[float] = Field(None, description="Numeric value")
    valueuom: Optional[str] = Field(None, description="Unit of measurement")
    ref_range_lower: Optional[float] = Field(None, description="Lower reference range")
    ref_range_upper: Optional[float] = Field(None, description="Upper reference range")
    flag: Optional[str] = Field(None, description="Abnormal flag")


class Medication(BaseModel):
    """
    Medication administration from MIMIC-IV emar/pharmacy tables.

    Attributes:
        charttime: Time of administration
        drug: Drug name
        dose_val: Dosage value
        dose_unit: Dosage unit
        route: Administration route
    """
    charttime: datetime = Field(..., description="Administration time")
    drug: str = Field(..., description="Drug name")
    dose_val: Optional[float] = Field(None, description="Dosage value")
    dose_unit: Optional[str] = Field(None, description="Dosage unit")
    route: Optional[str] = Field(None, description="Administration route")


# ============================================================================
# A2A Protocol Models (Input/Output)
# ============================================================================
class ClinicalTask(BaseModel):
    """
    Input model for clinical assessment tasks.

    This is the primary input format for the Healthcare Green Agent,
    containing the task specification and patient context.

    Attributes:
        task_type: Type of clinical assessment requested
        patient_id: Target patient identifier
        time_horizon_hours: How many hours of data to include
        query: Natural language query or specific question
        context: Additional context for the assessment
    """
    task_type: TaskType = Field(
        default=TaskType.GENERAL_ASSESSMENT, description="Type of clinical assessment"
    )
    patient_id: int = Field(..., description="Patient identifier to assess")
    time_horizon_hours: Optional[float] = Field(
        None,
        ge=0,
        description="Hours of patient data to include (None = all available)",
    )
    query: Optional[str] = Field(None, description="Natural language clinical query")
    context: dict[str, Any] = Field(
        default_factory=dict, description="Additional context parameters"
    )


class PatientObservation(BaseModel):
    """
    Output model for patient clinical observations/assessments.

    This is the primary output format from the Healthcare Green Agent,
    containing the assessment results and clinical findings.

    Attributes:
        patient_id: Patient identifier
        observation_type: Type of observation
        timestamp: When the observation was made
        findings: List of clinical findings
        assessment: Clinical assessment summary
        severity: Overall severity level
        recommendations: List of recommended actions
        confidence: Confidence score (0-1)
        raw_data: Optional raw data for transparency
    """
    patient_id: int = Field(..., description="Patient identifier")
    observation_type: ObservationType = Field(..., description="Type of observation")
    timestamp: datetime = Field(
        default_factory=datetime.utcnow, description="Observation timestamp"
    )
    findings: list[str] = Field(
        default_factory=list, description="List of clinical findings"
    )
    assessment: str = Field(..., description="Clinical assessment summary")
    severity: Optional[Severity] = Field(None, description="Severity level")
    recommendations: list[str] = Field(
        default_factory=list, description="Recommended actions"
    )
    confidence: float = Field(
        default=1.0, ge=0.0, le=1.0, description="Confidence score"
    )
    raw_data: Optional[dict[str, Any]] = Field(None, description="Raw supporting data")


# ============================================================================
# A2A Evaluation Protocol Models
# ============================================================================
class EvalRequest(BaseModel):
    """
    A2A evaluation request format.

    Follows the AgentBeats protocol for assessment requests,
    containing participant endpoints and configuration.

    Attributes:
        participants: Role-to-endpoint mapping for participating agents
        config: Assessment configuration parameters
    """

    participants: dict[str, HttpUrl] = Field(
        ..., description="Role-endpoint mapping for participants"
    )
    config: dict[str, Any] = Field(
        default_factory=dict, description="Assessment configuration"
    )


class EvalResult(BaseModel):
    """
    A2A evaluation result format.

    Follows the AgentBeats protocol for assessment results.

    Attributes:
        winner: Role of the winning agent (if applicable)
        scores: Score breakdown by participant
        detail: Detailed evaluation information
    """
    winner: Optional[str] = Field(None, description="Role of winner (if applicable)")
    scores: dict[str, float] = Field(
        default_factory=dict, description="Scores by participant role"
    )
    detail: dict[str, Any] = Field(
        default_factory=dict, description="Detailed evaluation results"
    )


# ============================================================================
# Healthcare-Specific Evaluation Models
# ============================================================================
class ClinicalAssessmentConfig(BaseModel):
    """
    Configuration for clinical assessment scenarios.

    Attributes:
        patient_id: Target patient for assessment
        task_type: Type of clinical task
        time_limit_hours: Maximum hours of data to reveal
        num_queries: Number of queries the agent can make
        ground_truth_available: Whether ground truth is available
    """
    patient_id: int = Field(..., description="Patient ID for assessment")
    task_type: TaskType = Field(
        default=TaskType.GENERAL_ASSESSMENT, description="Type of clinical task"
    )
    time_limit_hours: Optional[float] = Field(
        None, description="Max hours of patient data"
    )
    num_queries: int = Field(default=5, ge=1, description="Max queries agent can make")
    ground_truth_available: bool = Field(
        default=False, description="Whether ground truth exists for evaluation"
    )


class ClinicalEvalMetrics(BaseModel):
    """
    Evaluation metrics for clinical assessments.

    Attributes:
        diagnostic_accuracy: Accuracy of diagnosis (if applicable)
        recommendation_relevance: Relevance of recommendations
        clinical_reasoning: Quality of clinical reasoning
        safety_score: Patient safety considerations
        efficiency_score: Assessment efficiency
        overall_score: Weighted overall score
    """
    diagnostic_accuracy: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Diagnostic accuracy score"
    )
    recommendation_relevance: float = Field(
        ..., ge=0.0, le=1.0, description="Relevance of recommendations"
    )
    clinical_reasoning: float = Field(
        ..., ge=0.0, le=1.0, description="Quality of clinical reasoning"
    )
    safety_score: float = Field(..., ge=0.0, le=1.0, description="Patient safety score")
    efficiency_score: float = Field(
        ..., ge=0.0, le=1.0, description="Assessment efficiency"
    )
    overall_score: float = Field(
        ..., ge=0.0, le=1.0, description="Weighted overall score"
    )

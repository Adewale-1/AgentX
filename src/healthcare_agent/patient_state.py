"""
PatientState - MIMIC-IV Data Layer

Provides stateful access to patient clinical data with time-windowed queries.
Implements the state object pattern for clinical assessments.
"""

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional
import json
import pandas as pd
from pydantic import BaseModel
from healthcare_agent.models import (
    CorePatient,
    Admission,
    VitalSign,
    LabResult,
    Medication,
    Gender,
)


class PatientState:
    """
    Stateful patient data container for MIMIC-IV clinical data.

    Holds both static (demographics) and dynamic (time-series) patient data.
    Provides time-windowed access via `get_state_at_time(t)` to simulate
    prospective clinical decision-making.

    Attributes:
        patient: Core patient demographics
        admission: Hospital admission information
        vitals: Time-series vital sign measurements
        labs: Time-series laboratory results
        medications: Time-series medication administrations
        admission_time: Reference time for hour calculations

    Example:
        >>> state = PatientState.from_mimic(patient_id=1000123, data_dir="data/mimic_iv")
        >>> state_at_2h = state.get_state_at_time(hours=2)
        >>> print(state_at_2h.vitals)  # Only vitals from first 2 hours
    """
    def __init__(
        self,
        patient: CorePatient,
        admission: Optional[Admission] = None,
        vitals: Optional[list[VitalSign]] = None,
        labs: Optional[list[LabResult]] = None,
        medications: Optional[list[Medication]] = None,
    ):
        self.patient = patient
        self.admission = admission
        self.vitals = vitals or []
        self.labs = labs or []
        self.medications = medications or []
        # Set reference time for hour calculations
        self._admission_time = admission.admittime if admission else None

    @property
    def admission_time(self) -> Optional[datetime]:
        """Get the admission time (reference point for time calculations)."""
        return self._admission_time

    @property
    def patient_id(self) -> int:
        """Get the patient ID."""
        return self.patient.patient_id

    def get_state_at_time(self, hours: Optional[float] = None) -> "PatientState":
        """
        Get patient state visible up to a specific time point.

        This method filters all time-series data to only include observations
        that occurred within the specified hours from admission. This enables
        prospective clinical decision-making simulations.

        Args:
            hours: Number of hours from admission to include.
                   If None, returns all available data.

        Returns:
            A new PatientState with filtered time-series data.

        Example:
            >>> full_state = PatientState.from_mimic(patient_id=123)
            >>> early_state = full_state.get_state_at_time(hours=2)
            >>> # early_state only contains data from first 2 hours
        """
        if hours is None or self._admission_time is None:
            return self

        cutoff_time = self._admission_time + timedelta(hours=hours)
        # Filter vitals
        filtered_vitals = [v for v in self.vitals if v.charttime <= cutoff_time]
        # Filter labs
        filtered_labs = [lab for lab in self.labs if lab.charttime <= cutoff_time]
        # Filter medications
        filtered_meds = [
            med for med in self.medications if med.charttime <= cutoff_time
        ]

        # filtered admission (hide discharge info if still in hospital)
        filtered_admission = None
        if self.admission:
            filtered_admission = Admission(
                hadm_id=self.admission.hadm_id,
                admittime=self.admission.admittime,
                dischtime=(
                    self.admission.dischtime
                    if (
                        self.admission.dischtime
                        and self.admission.dischtime <= cutoff_time
                    )
                    else None
                ),
                admission_type=self.admission.admission_type,
                admission_location=self.admission.admission_location,
                discharge_location=(
                    self.admission.discharge_location
                    if (
                        self.admission.dischtime
                        and self.admission.dischtime <= cutoff_time
                    )
                    else None
                ),
                insurance=self.admission.insurance,
                language=self.admission.language,
                marital_status=self.admission.marital_status,
                race=self.admission.race,
                chief_complaint=self.admission.chief_complaint,
            )

        return PatientState(
            patient=self.patient,
            admission=filtered_admission,
            vitals=filtered_vitals,
            labs=filtered_labs,
            medications=filtered_meds,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert state to dictionary for serialization."""
        return {
            "patient": self.patient.model_dump(),
            "admission": self.admission.model_dump() if self.admission else None,
            "vitals": [v.model_dump() for v in self.vitals],
            "labs": [lab.model_dump() for lab in self.labs],
            "medications": [med.model_dump() for med in self.medications],
        }

    def get_latest_vitals(self) -> dict[str, VitalSign]:
        """Get the most recent value for each vital sign type."""
        latest: dict[str, VitalSign] = {}
        for vital in sorted(self.vitals, key=lambda v: v.charttime):
            latest[vital.label] = vital
        return latest

    def get_latest_labs(self) -> dict[str, LabResult]:
        """Get the most recent value for each lab test type."""
        latest: dict[str, LabResult] = {}
        for lab in sorted(self.labs, key=lambda l: l.charttime):
            latest[lab.label] = lab
        return latest

    def get_summary(self) -> str:
        """Generate a human-readable patient summary."""
        lines = [
            f"Patient ID: {self.patient.patient_id}",
            f"Age: {self.patient.age}",
            f"Gender: {self.patient.gender.value}",
        ]
        if self.admission:
            lines.extend(
                [
                    f"Admission Type: {self.admission.admission_type}",
                    f"Chief Complaint: {self.admission.chief_complaint or 'Not recorded'}",
                    f"Admit Time: {self.admission.admittime}",
                ]
            )

        lines.append(f"Vitals Count: {len(self.vitals)}")
        lines.append(f"Labs Count: {len(self.labs)}")
        lines.append(f"Medications Count: {len(self.medications)}")

        return "\n".join(lines)

    @classmethod
    def from_mimic(
        cls,
        patient_id: int,
        data_dir: str | Path = "data/mimic_iv",
    ) -> "PatientState":
        """
        Load patient state from MIMIC-IV CSV files.

        Expects the following files in data_dir:
        - patients.csv: Core demographics
        - admissions.csv: Admission information
        - chartevents.csv: Vital signs
        - labevents.csv: Lab results

        Args:
            patient_id: The subject_id to load
            data_dir: Directory containing MIMIC-IV CSV files

        Returns:
            Populated PatientState instance

        Raises:
            FileNotFoundError: If required files are missing
            ValueError: If patient_id not found
        """
        data_path = Path(data_dir)
        patients_file = data_path / "patients.csv"
        if not patients_file.exists():
            raise FileNotFoundError(f"patients.csv not found in {data_dir}")

        patients_df = pd.read_csv(patients_file)
        patient_row = patients_df[patients_df["subject_id"] == patient_id]

        if patient_row.empty:
            raise ValueError(f"Patient ID {patient_id} not found in patients.csv")

        patient_row = patient_row.iloc[0]
        # Parse patient demographics
        patient = CorePatient(
            patient_id=int(patient_row["subject_id"]),
            age=int(patient_row.get("anchor_age", 0)),
            gender=Gender(patient_row.get("gender", "U")),
            anchor_year=(
                int(patient_row.get("anchor_year"))
                if pd.notna(patient_row.get("anchor_year"))
                else None
            ),
            dod=(
                pd.to_datetime(patient_row.get("dod"))
                if pd.notna(patient_row.get("dod"))
                else None
            ),
        )

        # Load admissions
        admission = None
        admissions_file = data_path / "admissions.csv"
        if admissions_file.exists():
            admissions_df = pd.read_csv(admissions_file)
            adm_rows = admissions_df[admissions_df["subject_id"] == patient_id]

            if not adm_rows.empty:
                # Take the first admission (or most recent)
                adm_row = adm_rows.sort_values("admittime").iloc[-1]
                admission = Admission(
                    hadm_id=int(adm_row["hadm_id"]),
                    admittime=pd.to_datetime(adm_row["admittime"]),
                    dischtime=(
                        pd.to_datetime(adm_row["dischtime"])
                        if pd.notna(adm_row.get("dischtime"))
                        else None
                    ),
                    admission_type=str(adm_row.get("admission_type", "UNKNOWN")),
                    admission_location=(
                        str(adm_row.get("admission_location"))
                        if pd.notna(adm_row.get("admission_location"))
                        else None
                    ),
                    discharge_location=(
                        str(adm_row.get("discharge_location"))
                        if pd.notna(adm_row.get("discharge_location"))
                        else None
                    ),
                    insurance=(
                        str(adm_row.get("insurance"))
                        if pd.notna(adm_row.get("insurance"))
                        else None
                    ),
                    language=(
                        str(adm_row.get("language"))
                        if pd.notna(adm_row.get("language"))
                        else None
                    ),
                    marital_status=(
                        str(adm_row.get("marital_status"))
                        if pd.notna(adm_row.get("marital_status"))
                        else None
                    ),
                    race=(
                        str(adm_row.get("race"))
                        if pd.notna(adm_row.get("race"))
                        else None
                    ),
                    chief_complaint=(
                        str(adm_row.get("chief_complaint"))
                        if pd.notna(adm_row.get("chief_complaint"))
                        else None
                    ),
                )

        # Load vitals (chartevents)
        vitals = []
        chartevents_file = data_path / "chartevents.csv"
        if chartevents_file.exists():
            chart_df = pd.read_csv(chartevents_file)
            chart_rows = chart_df[chart_df["subject_id"] == patient_id]

            for _, row in chart_rows.iterrows():
                try:
                    vital = VitalSign(
                        charttime=pd.to_datetime(row["charttime"]),
                        itemid=int(row["itemid"]),
                        label=str(row.get("label", f"Item_{row['itemid']}")),
                        value=(
                            float(row["valuenum"])
                            if pd.notna(row.get("valuenum"))
                            else float(row.get("value", 0))
                        ),
                        valueuom=(
                            str(row.get("valueuom"))
                            if pd.notna(row.get("valueuom"))
                            else None
                        ),
                    )
                    vitals.append(vital)
                except (ValueError, KeyError):
                    continue

        # Load labs (labevents)
        labs = []
        labevents_file = data_path / "labevents.csv"
        if labevents_file.exists():
            lab_df = pd.read_csv(labevents_file)
            lab_rows = lab_df[lab_df["subject_id"] == patient_id]

            for _, row in lab_rows.iterrows():
                try:
                    lab = LabResult(
                        charttime=pd.to_datetime(row["charttime"]),
                        itemid=int(row["itemid"]),
                        label=str(row.get("label", f"Lab_{row['itemid']}")),
                        value=str(row.get("value", "")),
                        valuenum=(
                            float(row["valuenum"])
                            if pd.notna(row.get("valuenum"))
                            else None
                        ),
                        valueuom=(
                            str(row.get("valueuom"))
                            if pd.notna(row.get("valueuom"))
                            else None
                        ),
                        ref_range_lower=(
                            float(row["ref_range_lower"])
                            if pd.notna(row.get("ref_range_lower"))
                            else None
                        ),
                        ref_range_upper=(
                            float(row["ref_range_upper"])
                            if pd.notna(row.get("ref_range_upper"))
                            else None
                        ),
                        flag=(
                            str(row.get("flag")) if pd.notna(row.get("flag")) else None
                        ),
                    )
                    labs.append(lab)
                except (ValueError, KeyError):
                    continue

        return cls(
            patient=patient,
            admission=admission,
            vitals=sorted(vitals, key=lambda v: v.charttime),
            labs=sorted(labs, key=lambda l: l.charttime),
            medications=[],  # TODO : Add medication loading only if I think it's needed
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PatientState":
        """Create PatientState from dictionary representation."""
        patient = CorePatient(**data["patient"])
        admission = None
        if data.get("admission"):
            admission = Admission(**data["admission"])

        vitals = [VitalSign(**v) for v in data.get("vitals", [])]
        labs = [LabResult(**l) for l in data.get("labs", [])]
        medications = [Medication(**m) for m in data.get("medications", [])]
        return cls(
            patient=patient,
            admission=admission,
            vitals=vitals,
            labs=labs,
            medications=medications,
        )


class PatientStateManager:
    """
    Manager for loading and caching patient states.

    Provides efficient access to patient data with optional caching
    for multi-query assessment scenarios.
    """

    def __init__(self, data_dir: str | Path = "data/mimic_iv"):
        self.data_dir = Path(data_dir)
        self._cache: dict[int, PatientState] = {}

    def get_patient(self, patient_id: int, use_cache: bool = True) -> PatientState:
        """
        Get patient state, using cache if available.

        Args:
            patient_id: Patient identifier
            use_cache: Whether to use cached state

        Returns:
            PatientState for the requested patient
        """
        if use_cache and patient_id in self._cache:
            return self._cache[patient_id]

        state = PatientState.from_mimic(patient_id, self.data_dir)

        if use_cache:
            self._cache[patient_id] = state

        return state

    def clear_cache(self):
        """Clear the patient state cache."""
        self._cache.clear()

    def list_available_patients(self) -> list[int]:
        """List all patient IDs available in the data directory."""
        patients_file = self.data_dir / "patients.csv"
        if not patients_file.exists():
            return []

        df = pd.read_csv(patients_file)
        return df["subject_id"].tolist()

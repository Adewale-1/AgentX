"""
Unit Tests for PatientState - MIMIC-IV Data Ingestion

Tests GA-02 acceptance criteria:
- Load Patient ID #1000123 - Verify age and gender match CSV
- Call get_state_at_time(hour=2) - Verify it returns admission vitals but NOT discharge summary
"""


# TODO: WILL update it when I download the data

import pytest
from datetime import datetime, timedelta
from pathlib import Path
from healthcare_agent.patient_state import PatientState, PatientStateManager
from healthcare_agent.models import CorePatient, Admission, VitalSign, LabResult, Gender


# Path to test data
TEST_DATA_DIR = Path(__file__).parent.parent / "data" / "mimic_iv"


class TestPatientStateLoading:
    """Test loading patient state from MIMIC-IV CSV files."""
    def test_load_patient_1000123(self):
        """
        GA-02 Acceptance Criteria Test 1:
        Load Patient ID #1000123. Verify age and gender match CSV.
        """
        state = PatientState.from_mimic(patient_id=1000123, data_dir=TEST_DATA_DIR)
        # Verify patient demographics from patients.csv
        assert state.patient.patient_id == 1000123
        assert state.patient.age == 65  # anchor_age from CSV
        assert state.patient.gender == Gender.MALE  # 'M' from CSV

    def test_load_patient_admission(self):
        """Test loading admission information for patient."""
        state = PatientState.from_mimic(patient_id=1000123, data_dir=TEST_DATA_DIR)
        assert state.admission is not None
        assert state.admission.hadm_id == 20001
        assert state.admission.admission_type == "EMERGENCY"
        assert state.admission.chief_complaint == "Chest pain and shortness of breath"

    def test_load_patient_vitals(self):
        """Test loading vital signs from chartevents."""
        state = PatientState.from_mimic(patient_id=1000123, data_dir=TEST_DATA_DIR)
        # Patient 1000123 has multiple vital measurements
        assert len(state.vitals) > 0
        # Check that we have heart rate measurements
        heart_rates = [v for v in state.vitals if v.label == "Heart Rate"]
        assert len(heart_rates) > 0
        # First heart rate should be 92 bpm at admission
        first_hr = sorted(heart_rates, key=lambda v: v.charttime)[0]
        assert first_hr.value == 92.0

    def test_load_patient_labs(self):
        """Test loading lab results from labevents."""
        state = PatientState.from_mimic(patient_id=1000123, data_dir=TEST_DATA_DIR)
        assert len(state.labs) > 0
        # Check troponin values (cardiac marker)
        troponins = [l for l in state.labs if "Troponin" in l.label]
        assert len(troponins) > 0
        # First troponin should show elevated value
        first_trop = sorted(troponins, key=lambda l: l.charttime)[0]
        assert first_trop.valuenum == 0.08  # Initial elevated troponin
        assert first_trop.flag == "abnormal"

    def test_load_nonexistent_patient(self):
        """Test that loading non-existent patient raises error."""
        with pytest.raises(ValueError, match="Patient ID 9999999 not found"):
            PatientState.from_mimic(patient_id=9999999, data_dir=TEST_DATA_DIR)


class TestTimeWindowedAccess:
    """Test time-windowed access via get_state_at_time()."""

    def test_get_state_at_time_2_hours(self):
        """
        GA-02 Acceptance Criteria Test 2:
        Call get_state_at_time(hour=2). Verify it returns admission vitals
        but NOT discharge summary.
        """
        full_state = PatientState.from_mimic(patient_id=1000123, data_dir=TEST_DATA_DIR)
        state_at_2h = full_state.get_state_at_time(hours=2)

        # Patient was admitted at 08:30, so 2 hours = 10:30
        # Should include vitals from 08:45 and 10:00, but NOT 14:00

        # Verify we have some vitals
        assert len(state_at_2h.vitals) > 0

        # All vitals should be within 2 hours of admission
        admission_time = state_at_2h.admission.admittime
        cutoff = admission_time + timedelta(hours=2)

        for vital in state_at_2h.vitals:
            assert (
                vital.charttime <= cutoff
            ), f"Vital at {vital.charttime} exceeds cutoff {cutoff}"

        # Full state should have more vitals than 2-hour window
        assert len(full_state.vitals) >= len(state_at_2h.vitals)

        # Discharge info should be hidden (patient still in hospital at hour 2)
        assert state_at_2h.admission.dischtime is None
        assert state_at_2h.admission.discharge_location is None

        # Full state DOES have discharge info
        assert full_state.admission.dischtime is not None

    def test_get_state_at_time_none_returns_all(self):
        """Test that None time horizon returns all data."""
        full_state = PatientState.from_mimic(patient_id=1000123, data_dir=TEST_DATA_DIR)
        state_at_none = full_state.get_state_at_time(hours=None)

        assert len(state_at_none.vitals) == len(full_state.vitals)
        assert len(state_at_none.labs) == len(full_state.labs)

    def test_get_state_labs_filtered(self):
        """Test that labs are also filtered by time."""
        full_state = PatientState.from_mimic(patient_id=1000123, data_dir=TEST_DATA_DIR)

        # At 1 hour, should have initial labs but not follow-up troponin
        state_at_1h = full_state.get_state_at_time(hours=1)

        # Get troponin values
        troponins_at_1h = [l for l in state_at_1h.labs if "Troponin" in l.label]
        troponins_full = [l for l in full_state.labs if "Troponin" in l.label]

        # Should have fewer troponin values at 1 hour
        assert len(troponins_at_1h) < len(troponins_full)


class TestPatientStateManager:
    """Test the PatientStateManager caching functionality."""
    def test_manager_caches_patient(self):
        """Test that manager caches patient state."""
        manager = PatientStateManager(TEST_DATA_DIR)
        # First load
        state1 = manager.get_patient(1000123)
        # Second load should return same object
        state2 = manager.get_patient(1000123)
        assert state1 is state2

    def test_manager_no_cache_returns_new(self):
        """Test that disabling cache returns new object."""
        manager = PatientStateManager(TEST_DATA_DIR)
        state1 = manager.get_patient(1000123, use_cache=False)
        state2 = manager.get_patient(1000123, use_cache=False)
        assert state1 is not state2
        assert state1.patient.patient_id == state2.patient.patient_id

    def test_manager_clear_cache(self):
        """Test clearing the cache."""
        manager = PatientStateManager(TEST_DATA_DIR)
        state1 = manager.get_patient(1000123)
        manager.clear_cache()
        state2 = manager.get_patient(1000123)
        assert state1 is not state2

    def test_manager_list_patients(self):
        """Test listing available patients."""
        manager = PatientStateManager(TEST_DATA_DIR)
        patients = manager.list_available_patients()
        assert 1000123 in patients
        assert 1000456 in patients
        assert 1000789 in patients


class TestPatientStateSerialization:
    """Test serialization and deserialization of PatientState."""
    def test_to_dict(self):
        """Test converting state to dictionary."""
        state = PatientState.from_mimic(patient_id=1000123, data_dir=TEST_DATA_DIR)
        data = state.to_dict()
        assert "patient" in data
        assert "admission" in data
        assert "vitals" in data
        assert "labs" in data
        assert data["patient"]["patient_id"] == 1000123

    def test_from_dict(self):
        """Test creating state from dictionary."""
        state = PatientState.from_mimic(patient_id=1000123, data_dir=TEST_DATA_DIR)
        data = state.to_dict()
        restored = PatientState.from_dict(data)
        assert restored.patient.patient_id == state.patient.patient_id
        assert restored.patient.age == state.patient.age
        assert len(restored.vitals) == len(state.vitals)
        assert len(restored.labs) == len(state.labs)


class TestPatientSummary:
    """Test patient summary generation."""
    def test_get_summary(self):
        """Test generating patient summary."""
        state = PatientState.from_mimic(patient_id=1000123, data_dir=TEST_DATA_DIR)
        summary = state.get_summary()
        assert "Patient ID: 1000123" in summary
        assert "Age: 65" in summary
        assert "Gender: M" in summary
        assert "EMERGENCY" in summary
        assert "Chest pain" in summary

    def test_get_latest_vitals(self):
        """Test getting latest vital values."""
        state = PatientState.from_mimic(patient_id=1000123, data_dir=TEST_DATA_DIR)
        latest = state.get_latest_vitals()
        assert "Heart Rate" in latest
        # Latest heart rate for patient 1000123 should be 72 bpm (from day 2)
        assert latest["Heart Rate"].value == 72.0

    def test_get_latest_labs(self):
        """Test getting latest lab values."""
        state = PatientState.from_mimic(patient_id=1000123, data_dir=TEST_DATA_DIR)
        latest = state.get_latest_labs()
        assert "Troponin T" in latest
        # Latest troponin should be 0.18 (from 06:00 on day 2)
        assert latest["Troponin T"].valuenum == 0.18


class TestMultiplePatients:
    """Test loading different patients with varying data."""
    def test_load_patient_with_sepsis_markers(self):
        """Test patient 1000789 who has sepsis-like presentation."""
        state = PatientState.from_mimic(patient_id=1000789, data_dir=TEST_DATA_DIR)
        assert state.patient.gender == Gender.MALE
        assert state.patient.age == 78
        assert state.admission.chief_complaint == "Altered mental status and fever"
        # Check for elevated lactate (sepsis marker)
        lactates = [l for l in state.labs if "Lactate" in l.label]
        assert len(lactates) > 0
        assert lactates[0].flag == "abnormal"

    def test_load_elective_patient(self):
        """Test patient 1000456 with elective admission."""
        state = PatientState.from_mimic(patient_id=1000456, data_dir=TEST_DATA_DIR)
        assert state.patient.gender == Gender.FEMALE
        assert state.patient.age == 42
        assert state.admission.admission_type == "ELECTIVE"
        # Elective patient should have normal vitals
        hr = [v for v in state.vitals if v.label == "Heart Rate"][0]
        assert 60 <= hr.value <= 100  # Normal range

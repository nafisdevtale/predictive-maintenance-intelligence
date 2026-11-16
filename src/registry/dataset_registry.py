"""
Dataset Registry for Predictive Maintenance Intelligence System.
Maintains identity, provenance, licensing, supported tasks, and physical availability
for independent industrial machine-learning tracks.
"""

from typing import Dict, List, Optional
from src.registry.exceptions import DatasetUnavailableError, UnknownDatasetError
from src.schemas.registry_schemas import (
    CommercialUsageStatus,
    DatasetAvailability,
    DatasetRecord,
)


class DatasetRegistry:
    """
    In-memory registry of supported and planned industrial datasets.
    Guarantees strict separation between verified local datasets and planned candidates.
    """

    def __init__(self) -> None:
        self._datasets: Dict[str, DatasetRecord] = {}
        self._register_default_datasets()

    def register_dataset(self, record: DatasetRecord) -> None:
        """
        Registers a dataset record in the registry.
        Re-registration is allowed if the record is identical or updated explicitly.
        """
        self._datasets[record.dataset_id] = record

    def get_dataset(self, dataset_id: str) -> DatasetRecord:
        """
        Retrieves a dataset record by its identifier.
        Raises UnknownDatasetError if the dataset is not registered.
        """
        if dataset_id not in self._datasets:
            raise UnknownDatasetError(
                f"Unknown dataset identifier '{dataset_id}'. "
                f"Registered datasets: {list(self._datasets.keys())}"
            )
        return self._datasets[dataset_id]

    def list_datasets(self, available_only: bool = False) -> List[DatasetRecord]:
        """
        Returns a list of registered datasets.
        If available_only is True, filters to LOCAL_AVAILABLE datasets only.
        """
        if available_only:
            return [
                d for d in self._datasets.values()
                if d.availability_status == DatasetAvailability.LOCAL_AVAILABLE
            ]
        return list(self._datasets.values())

    def is_dataset_available(self, dataset_id: str) -> bool:
        """Checks whether the dataset is registered and locally available for inference."""
        if dataset_id not in self._datasets:
            return False
        return self._datasets[dataset_id].availability_status == DatasetAvailability.LOCAL_AVAILABLE

    def validate_dataset_for_inference(self, dataset_id: str) -> DatasetRecord:
        """
        Validates that a dataset exists and is locally available for inference.
        Raises UnknownDatasetError if unregistered, or DatasetUnavailableError if planned/unavailable.
        """
        record = self.get_dataset(dataset_id)
        if record.availability_status != DatasetAvailability.LOCAL_AVAILABLE:
            raise DatasetUnavailableError(
                f"Dataset '{dataset_id}' has availability status '{record.availability_status.value}' "
                "and is NOT authorized or available for inference."
            )
        return record

    def _register_default_datasets(self) -> None:
        """Pre-populates accepted baseline datasets and explicit architecture candidates."""

        # 1. AI4I 2020 Machine Failure Track
        self.register_dataset(
            DatasetRecord(
                dataset_id="ai4i_machine_failure",
                dataset_name="AI4I 2020 Predictive Maintenance Dataset",
                source="UCI Machine Learning Repository (Dua and Graff, 2019 / Matzka, 2020)",
                dataset_version="1.0.0",
                licence="Creative Commons Attribution 4.0 International (CC BY 4.0)",
                commercial_usage_status=CommercialUsageStatus.PERMITTED_WITH_ATTRIBUTION,
                data_format="tabular_csv",
                description=(
                    "Synthetic milling machine telemetry benchmark reflecting real-world industrial "
                    "predictive maintenance conditions with 10,000 operational records."
                ),
                supported_task_ids=["ai4i_machine_failure_classification"],
                associated_feature_schema_ids=["ai4i_tabular_v1"],
                provenance="https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset",
                availability_status=DatasetAvailability.LOCAL_AVAILABLE,
            )
        )

        # 2. CWRU Bearing Fault Track
        self.register_dataset(
            DatasetRecord(
                dataset_id="cwru_bearing",
                dataset_name="Case Western Reserve University Bearing Data Center Seeded Fault Dataset",
                source="Case Western Reserve University Bearing Data Center (Loparo, 2003)",
                dataset_version="1.1.0",
                licence="Academic and research use; commercial usage and redistribution require institutional confirmation",
                commercial_usage_status=CommercialUsageStatus.RESTRICTED_RESEARCH_ONLY,
                data_format="vibration_time_series_mat_npy",
                description=(
                    "Drive-end and fan-end accelerometer vibration signals from a 2 hp Reliance "
                    "electric motor test rig with EDM electro-discharge machined bearing defects."
                ),
                supported_task_ids=["cwru_bearing_fault_4class", "cwru_bearing_fault_3class"],
                associated_feature_schema_ids=["cwru_time_freq_16feat_v1"],
                provenance="https://engineering.case.edu/bearingdatacenter",
                availability_status=DatasetAvailability.LOCAL_AVAILABLE,
            )
        )

        # 3. Planned Candidate: NASA Milling Tool Wear
        self.register_dataset(
            DatasetRecord(
                dataset_id="nasa_milling_wear",
                dataset_name="NASA Milling Machine Tool Wear Dataset",
                source="NASA Prognostics Data Repository (Goebel and Agogino, 1999)",
                dataset_version="planned",
                licence="NASA Open Source Agreement / Public Domain Research",
                commercial_usage_status=CommercialUsageStatus.UNCONFIRMED,
                data_format="milling_acoustic_emission_and_current_mat",
                description=(
                    "Acoustic emission and spindle motor current measurements from milling operations "
                    "at varying feed rates and depths of cut to track tool flank wear."
                ),
                supported_task_ids=["nasa_milling_flank_wear_regression"],
                associated_feature_schema_ids=["nasa_milling_features_draft"],
                provenance="https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pds/data-summary/milling-dataset/",
                availability_status=DatasetAvailability.PLANNED_CANDIDATE,
            )
        )

        # 4. Planned Candidate: NASA IMS Bearing Run-to-Failure
        self.register_dataset(
            DatasetRecord(
                dataset_id="nasa_ims_bearing",
                dataset_name="NASA IMS Bearing Run-to-Failure Dataset",
                source="University of Cincinnati / NSF I/UCRC Center for Intelligent Maintenance Systems (Lee et al., 2007)",
                dataset_version="planned",
                licence="Research and academic use",
                commercial_usage_status=CommercialUsageStatus.UNCONFIRMED,
                data_format="vibration_run_to_failure_ascii",
                description=(
                    "High-frequency vibration signals collected across four double-row Rexnord "
                    "bearings run to natural outer race and roller defect failure over several weeks."
                ),
                supported_task_ids=["nasa_ims_run_to_failure_anomaly_detection", "bearing_rul_regression"],
                associated_feature_schema_ids=["nasa_ims_features_draft", "bearing_degradation_features_v1"],
                provenance="https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pds/data-summary/ims-bearing-dataset/",
                availability_status=DatasetAvailability.PLANNED_CANDIDATE,
            )
        )

        # 5. Planned Candidate: Paderborn University Bearing Dataset
        self.register_dataset(
            DatasetRecord(
                dataset_id="paderborn_bearing_fault",
                dataset_name="Paderborn University Bearing Dataset",
                source="Chair of Design and Drive Technology (KAt), Paderborn University (Lessmeier et al., 2016)",
                dataset_version="planned",
                licence="Creative Commons Attribution 4.0 International (CC BY 4.0)",
                commercial_usage_status=CommercialUsageStatus.UNCONFIRMED,
                data_format="vibration_current_mat",
                description=(
                    "Synchronous high-resolution vibration and motor phase current measurements "
                    "for rolling bearing damage classification with both artificial and real fatigue damage."
                ),
                supported_task_ids=["paderborn_bearing_damage_classification"],
                associated_feature_schema_ids=["paderborn_bearing_features_draft"],
                provenance="https://mb.uni-paderborn.de/kat/forschung/datacenter/bearing-datacenter",
                availability_status=DatasetAvailability.PLANNED_CANDIDATE,
            )
        )


# Singleton instance
_DATASET_REGISTRY_INSTANCE: Optional[DatasetRegistry] = None


def get_dataset_registry() -> DatasetRegistry:
    """Returns the singleton instance of DatasetRegistry."""
    global _DATASET_REGISTRY_INSTANCE
    if _DATASET_REGISTRY_INSTANCE is None:
        _DATASET_REGISTRY_INSTANCE = DatasetRegistry()
    return _DATASET_REGISTRY_INSTANCE

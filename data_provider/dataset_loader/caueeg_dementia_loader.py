"""Compatibility imports for the original CAUEEG-Dementia loader."""
from functools import partial

from data_provider.data_loader import DiagnosisDataset
from data_provider.subject_splits import get_id_list


class CAUEEGDementiaLoader(DiagnosisDataset):
    dataset_name = "CAUEEG-Dementia"


get_id_list_caueeg_dementia = partial(get_id_list, dataset="CAUEEG-Dementia")

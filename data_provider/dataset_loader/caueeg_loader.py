"""Compatibility imports for the original CAUEEG loader."""
from functools import partial

from data_provider.data_loader import DiagnosisDataset
from data_provider.subject_splits import get_id_list


class CAUEEGLoader(DiagnosisDataset):
    dataset_name = "CAUEEG"


get_id_list_caueeg = partial(get_id_list, dataset="CAUEEG")

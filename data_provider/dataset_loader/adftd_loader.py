"""Compatibility imports for the original ADFTD loader."""
from functools import partial

from data_provider.data_loader import DiagnosisDataset
from data_provider.subject_splits import get_id_list


class ADFTDLoader(DiagnosisDataset):
    dataset_name = "ADFTD"


get_id_list_adftd = partial(get_id_list, dataset="ADFTD")

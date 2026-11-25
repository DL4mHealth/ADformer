"""Compatibility imports for the original CNBPM loader."""
from functools import partial

from data_provider.data_loader import DiagnosisDataset
from data_provider.subject_splits import get_id_list


class CNBPMLoader(DiagnosisDataset):
    dataset_name = "CNBPM"


get_id_list_cnbpm = partial(get_id_list, dataset="CNBPM")

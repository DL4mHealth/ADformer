"""Compatibility imports for the original Cognision-rsEEG loader."""
from functools import partial

from data_provider.data_loader import DiagnosisDataset
from data_provider.subject_splits import get_id_list


class COGrsEEGLoader(DiagnosisDataset):
    dataset_name = "Cognision-rsEEG"


get_id_list_cognision_rseeg = partial(get_id_list, dataset="Cognision-rsEEG")

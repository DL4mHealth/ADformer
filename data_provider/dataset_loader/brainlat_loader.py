"""Compatibility imports for the original BrainLat loader."""
from functools import partial

from data_provider.data_loader import DiagnosisDataset
from data_provider.subject_splits import get_id_list


class BrainLatLoader(DiagnosisDataset):
    dataset_name = "BrainLat"


get_id_list_brainlat = partial(get_id_list, dataset="BrainLat")

"""Compatibility imports for the original P-ADIC loader."""
from functools import partial

from data_provider.data_loader import DiagnosisDataset
from data_provider.subject_splits import get_id_list


class PADICLoader(DiagnosisDataset):
    dataset_name = "P-ADIC"


get_id_list_p_adic = partial(get_id_list, dataset="P-ADIC")

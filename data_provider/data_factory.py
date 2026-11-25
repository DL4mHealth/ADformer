from functools import partial
from torch.utils.data import DataLoader

from data_provider.data_loader import MultiDatasetsLoader, SingleDatasetLoader
from data_provider.uea import collate_fn


data_type_dict = {"SingleDataset": SingleDatasetLoader, "MultiDatasets": MultiDatasetsLoader}


def data_provider(args, flag):
    mode = flag.upper()
    dataset = data_type_dict[args.data](args, args.root_path, mode)
    training = mode in ("TRAIN", "PRETRAIN")
    length = dataset.max_seq_len if training else args.seq_len
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=training,
        drop_last=training and len(dataset) >= args.batch_size, num_workers=args.num_workers,
        collate_fn=partial(collate_fn, max_len=length),
    )
    return dataset, loader

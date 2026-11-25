"""Run a supervised EEG diagnosis experiment."""
import argparse
import random

import numpy as np
import torch


def parse_bool(value):
    if value.lower() in {"1", "true", "yes", "on"}:
        return True
    if value.lower() in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError("Expected true or false")


def supervised_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    run = parser.add_argument_group("Experiment")
    run.add_argument("--task_name", default="supervised", choices=["supervised"])
    run.add_argument("--method", default="ADformer")
    run.add_argument("--model", default="ADformer")
    run.add_argument("--model_id", default="test")
    run.add_argument("--is_training", type=int, choices=[0, 1], default=1)
    run.add_argument("--itr", type=int, default=1, help="Number of consecutive seeds starting at 41")

    data = parser.add_argument_group("NumPy datasets and segmentation")
    data.add_argument("--root_path", default="./dataset/")
    data.add_argument("--data", choices=["SingleDataset", "MultiDatasets"], default="SingleDataset")
    data.add_argument("--training_datasets", default="ADFTD")
    data.add_argument("--testing_datasets", default="ADFTD")
    data.add_argument("--classify_choice", default="multi_class",
                      choices=["ad_vs_hc", "ad_vs_nonad", "hc_vs_abnormal", "hc_ad_vd", "multi_class"])
    data.add_argument("--cross_val", default="mccv", choices=["fixed", "mccv", "5-fold", "loso"])
    data.add_argument("--segment_length", type=int, default=128)
    data.add_argument("--overlapping", type=float, default=0.5)
    data.add_argument("--sampling_rate", type=int, default=128)
    data.add_argument("--adftd_aligned", action="store_true",
                      help="Use a locally verified canonical ADFTD folder for source-aligned RS/PS clinical splits")
    data.add_argument("--no_normalize", action="store_true")
    data.add_argument("--single_channel_mask", default="none")
    data.add_argument("--num_workers", type=int, default=0)

    model = parser.add_argument_group("Backbone")
    model.add_argument("--checkpoints_path", help="Optional file overriding the bundled BIOT pretrained encoder")
    model.add_argument("--d_model", type=int, default=512)
    model.add_argument("--d_ff", type=int, default=2048)
    model.add_argument("--n_heads", type=int, default=8)
    model.add_argument("--e_layers", type=int, default=2)
    model.add_argument("--dropout", type=float, default=0.1)
    model.add_argument("--embed", default="timeF")
    model.add_argument("--freq", default="h")
    model.add_argument("--activation", default="gelu", help="Encoder feed-forward activation (gelu or relu)")
    model.add_argument("--output_attention", action="store_true")
    model.add_argument("--patch_len", type=int, default=32)
    model.add_argument("--stride", type=int, default=8)
    model.add_argument("--resolution_list", default="2,4,6,8")
    model.add_argument("--nodedim", type=int, default=10)
    model.add_argument("--ffn_ratio", type=int, default=2)
    model.add_argument("--num_blocks", type=int, nargs="+", default=[1, 1, 1, 1])
    model.add_argument("--large_size", type=int, nargs="+", default=[31, 29, 27, 13])
    model.add_argument("--small_size", type=int, nargs="+", default=[5, 5, 5, 5])
    model.add_argument("--dims", type=int, nargs="+", default=[128] * 4)
    model.add_argument("--dw_dims", type=int, nargs="+", default=[256] * 4)
    model.add_argument("--patch_len_list", default="4,8")
    model.add_argument("--up_dim_list", default="38,76")
    model.add_argument("--positional_embedding", choices=("fixed", "learnable"), default="fixed",
                       help="ADformer temporal patch-position embedding")
    model.add_argument("--channel_embedding", choices=("fixed", "learnable"), default="learnable",
                       help="ADformer input channel embedding, indexed by electrode order")
    model.add_argument("--augmentations", default="flip,frequency,jitter,mask,channel,drop",
                       help="Comma-separated training choices, e.g. none,patch0.2 or patch0.2 alone")
    for flag in ("no_inter_attn", "no_temporal_block", "no_spatial_block"):
        model.add_argument("--" + flag, action="store_true")

    train = parser.add_argument_group("Training")
    train.add_argument("--train_epochs", type=int, default=10)
    train.add_argument("--batch_size", type=int, default=32)
    train.add_argument("--patience", type=int, default=3)
    train.add_argument("--learning_rate", type=float, default=0.0001)
    train.add_argument("--swa", action="store_true")
    train.add_argument('--use_gpu', type=parse_bool, nargs='?', const=True, default=True, help='use gpu')
    train.add_argument('--gpu', type=int, default=0, help='gpu')
    train.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=True)
    # train.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multiple gpus')
    train.add_argument('--devices', type=str, default='0', help='device ids of multiple gpus')

    # Original scripts also pass options inherited from an earlier forecasting/pretraining CLI.
    # Preserve the historical command lines. Dataset dimensions come from the training arrays.
    for option in ("des", "data_path", "loss", "lradj", "pretraining_datasets",
                   "top_k", "num_kernels", "seq_len", "enc_in", "dec_in", "c_out", "d_layers", "moving_avg",
                   "factor", "low_cut", "high_cut", "p_hidden_layers"):
        parser.add_argument("--" + option, help=argparse.SUPPRESS)
    parser.add_argument("--p_hidden_dims", nargs="+", help=argparse.SUPPRESS)
    for option in ("distil", "use_amp"):
        parser.add_argument("--" + option, action="store_true", help=argparse.SUPPRESS)
    return parser


def print_experiment(args, experiment):
    device = str(experiment.device)
    if args.use_gpu and args.use_multi_gpu:
        device = f"cuda {args.device_ids}"
    print("Args in experiment:")
    print(f"  Run: model={args.model}, model_id={args.model_id}, seed={args.seed}, device={device}")
    print(f"  Data: train={args.training_datasets}, test={args.testing_datasets}, root={args.root_path}, "
          f"classification={args.classify_choice}, split={args.cross_val}")
    print(f"  EEG: seq_len={args.seq_len}, channels={args.enc_in}, classes={args.num_class}, "
          f"sampling_rate={args.sampling_rate} Hz, overlap={args.overlapping}, normalize={not args.no_normalize}")
    if args.model == "ADformer":
        print(f"  Backbone: d_model={args.d_model}, d_ff={args.d_ff}, heads={args.n_heads}, "
              f"layers={args.e_layers}, dropout={args.dropout}, norm=LayerNorm, "
              f"activation={'ReLU' if args.activation == 'relu' else 'GELU'}, head_activation=GELU")
        print(f"  Branches: temporal_patches={args.patch_len_list if not args.no_temporal_block else 'off'}, "
              f"spatial_dims={args.up_dim_list if not args.no_spatial_block else 'off'}, "
              f"inter_attention={not args.no_inter_attn}")
        print(f"  Embeddings: positional={args.positional_embedding}, channel={args.channel_embedding}, "
              f"augmentations={args.augmentations}, spatial_patch_len={args.patch_len}")
    elif args.model == "BIOT":
        print("  Backbone: BIOT, d_model=256, heads=8, layers=4, channels=18, n_fft=200, hop_length=100")
    print(f"  Training: batch_size={args.batch_size}, epochs={args.train_epochs}, lr={args.learning_rate}, "
          f"patience={args.patience if args.cross_val != 'loso' else 'off (LOSO)'}, swa={args.swa}")


def run_supervised(args):
    from exp.exp_supervised import Exp_Supervised
    from utils.metrics import compute_avg_std

    if args.itr < 1 or min(args.batch_size, args.patience, args.train_epochs) < 1:
        raise ValueError("Repetitions, batch size, patience, and epochs must be positive")
    args.use_gpu = args.use_gpu and torch.cuda.is_available()
    try:
        args.device_ids = [int(i) for i in args.devices.split(",")]
    except ValueError:
        raise ValueError("--devices expects comma-separated GPU indices, e.g. 0 or 0,2") from None
    if min(args.device_ids) < 0 or len(set(args.device_ids)) != len(args.device_ids):
        raise ValueError("--devices requires distinct nonnegative GPU indices")
    if args.use_multi_gpu is None:
        args.use_multi_gpu = len(args.device_ids) > 1
    if not args.use_multi_gpu:
        args.device_ids = [args.gpu if args.gpu is not None else args.device_ids[0]]
    args.gpu = args.device_ids[0]
    if args.use_gpu and any(not 0 <= i < torch.cuda.device_count() for i in args.device_ids):
        raise ValueError(f"Invalid visible CUDA device indices: {args.device_ids}")

    reports = []
    for seed in range(41, 41 + args.itr):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        args.seed = seed
        setting = f"nh{args.n_heads}_el{args.e_layers}_dm{args.d_model}_df{args.d_ff}_seed{seed}"
        if args.model == "BIOT":
            setting = f"BIOT-pretrained18_seed{seed}"
        experiment = Exp_Supervised(args)
        print_experiment(args, experiment)
        if args.is_training:
            print(f">>>>>>>start training : {setting}>>>>>>>>>>>>>>>>>>>>>>>>>>")
            experiment.train(setting)
        print(f">>>>>>>testing : {setting}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
        *metrics, total_params = experiment.test(setting, test=not args.is_training)
        reports.append(metrics)
        del experiment
    compute_avg_std(args, *zip(*reports), total_params)


def main(argv=None):
    run_supervised(supervised_parser().parse_args(argv))


if __name__ == "__main__":
    main()

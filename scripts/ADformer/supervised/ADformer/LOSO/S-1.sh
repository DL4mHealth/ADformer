# Training
# ADFTD
python -u run.py --method ADformer --task_name supervised --is_training 1 --root_path ./dataset/128Hz/ --model_id S-ADFTD-Multi --model ADformer --data MultiDatasets \
--training_datasets ADFTD \
--testing_datasets ADFTD \
--patch_len_list 8,8,8,16,16,16 --up_dim_list 76,76,76 \
--segment_length 128 --overlapping 0.5 \
--e_layers 6 --batch_size 512 --n_heads 8 --d_model 128 --d_ff 256 --classify_choice multi_class --swa \
--cross_val loso --itr 65 --learning_rate 0.0001 --train_epochs 20 --patience 20

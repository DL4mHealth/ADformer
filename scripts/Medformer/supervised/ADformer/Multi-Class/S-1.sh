# Training
# ADFTD
python -u run.py --method Medformer --task_name supervised --is_training 1 --root_path ./dataset/128Hz/ --model_id S-ADFTD-Multi --model Medformer --data MultiDatasets \
--training_datasets ADFTD \
--testing_datasets ADFTD \
--patch_len_list 2,4,8 \
--e_layers 12 --batch_size 512 --n_heads 8 --d_model 128 --d_ff 256 --classify_choice multi_class --swa \
--itr 5 --learning_rate 0.0001 --train_epochs 200 --patience 15

# CNBPM
python -u run.py --method Medformer --task_name supervised --is_training 1 --root_path ./dataset/128Hz/ --model_id S-CNBPM-Multi --model Medformer --data MultiDatasets \
--training_datasets CNBPM \
--testing_datasets CNBPM \
--patch_len_list 2,4,8 \
--e_layers 12 --batch_size 512 --n_heads 8 --d_model 128 --d_ff 256 --classify_choice multi_class --swa \
--itr 5 --learning_rate 0.0001 --train_epochs 200 --patience 15

# P-ADIC
python -u run.py --method Medformer --task_name supervised --is_training 1 --root_path ./dataset/128Hz/ --model_id S-P-ADIC-Multi --model Medformer --data MultiDatasets \
--training_datasets P-ADIC \
--testing_datasets P-ADIC \
--patch_len_list 2,4,8 \
--e_layers 12 --batch_size 512 --n_heads 8 --d_model 128 --d_ff 256 --classify_choice multi_class --swa \
--itr 5 --learning_rate 0.0001 --train_epochs 200 --patience 15

# CAUEEG
python -u run.py --method Medformer --task_name supervised --is_training 1 --root_path ./dataset/128Hz/ --model_id S-CAUEEG-Multi --model Medformer --data MultiDatasets \
--training_datasets CAUEEG \
--testing_datasets CAUEEG \
--patch_len_list 2,4,8 \
--e_layers 12 --batch_size 512 --n_heads 8 --d_model 128 --d_ff 256 --classify_choice multi_class --swa \
--itr 5 --learning_rate 0.0001 --train_epochs 200 --patience 15

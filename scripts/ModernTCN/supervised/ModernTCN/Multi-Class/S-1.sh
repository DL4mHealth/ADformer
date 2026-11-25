# Training
# ADFTD
python -u run.py --method ModernTCN --task_name supervised --is_training 1 --root_path ./dataset/128Hz/ --model_id S-ADFTD-Multi --model ModernTCN --data MultiDatasets \
--training_datasets ADFTD \
--testing_datasets ADFTD \
--batch_size 512 --ffn_ratio 1 --patch_len 16 --stride 8 --num_blocks 1 1 1 1 --large_size 9 9 9 9 --small_size 5 5 5 5 --dims 32 64 128 128 --classify_choice multi_class --swa \
--itr 5 --learning_rate 0.0001 --train_epochs 200 --patience 15

# CNBPM
python -u run.py --method ModernTCN --task_name supervised --is_training 1 --root_path ./dataset/128Hz/ --model_id S-CNBPM-Multi --model ModernTCN --data MultiDatasets \
--training_datasets CNBPM \
--testing_datasets CNBPM \
--batch_size 512 --ffn_ratio 1 --patch_len 16 --stride 8 --num_blocks 1 1 1 1 --large_size 9 9 9 9 --small_size 5 5 5 5 --dims 32 64 128 128 --classify_choice multi_class --swa \
--itr 5 --learning_rate 0.0001 --train_epochs 200 --patience 15

# P-ADIC
python -u run.py --method ModernTCN --task_name supervised --is_training 1 --root_path ./dataset/128Hz/ --model_id S-P-ADIC-Multi --model ModernTCN --data MultiDatasets \
--training_datasets P-ADIC \
--testing_datasets P-ADIC \
--batch_size 512 --ffn_ratio 1 --patch_len 16 --stride 8 --num_blocks 1 1 1 1 --large_size 9 9 9 9 --small_size 5 5 5 5 --dims 32 64 128 128 --classify_choice multi_class --swa \
--itr 5 --learning_rate 0.0001 --train_epochs 200 --patience 15

# CAUEEG
python -u run.py --method ModernTCN --task_name supervised --is_training 1 --root_path ./dataset/128Hz/ --model_id S-CAUEEG-Multi --model ModernTCN --data MultiDatasets \
--training_datasets CAUEEG \
--testing_datasets CAUEEG \
--batch_size 1024 --ffn_ratio 1 --patch_len 16 --stride 8 --num_blocks 1 1 1 1 --large_size 9 9 9 9 --small_size 5 5 5 5 --dims 32 64 128 128 --classify_choice multi_class --swa \
--itr 5 --learning_rate 0.0001 --train_epochs 200 --patience 15

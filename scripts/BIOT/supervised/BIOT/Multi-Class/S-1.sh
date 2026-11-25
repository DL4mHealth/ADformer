# Training
# ADFTD
python -u run.py --method BIOT --task_name supervised --is_training 1 --root_path ./dataset/128Hz/ --model_id S-ADFTD-Multi --model BIOT --data MultiDatasets \
--training_datasets ADFTD \
--testing_datasets ADFTD \
--batch_size 512 --checkpoints_path ./checkpoints/BIOT/pretrain_biot/BIOT/EEG-six-datasets-18-channels.ckpt --classify_choice multi_class --swa \
--itr 5 --learning_rate 0.0001 --train_epochs 200 --patience 15

# CNBPM
python -u run.py --method BIOT --task_name supervised --is_training 1 --root_path ./dataset/128Hz/ --model_id S-CNBPM-Multi --model BIOT --data MultiDatasets \
--training_datasets CNBPM \
--testing_datasets CNBPM \
--batch_size 512 --checkpoints_path ./checkpoints/BIOT/pretrain_biot/BIOT/EEG-six-datasets-18-channels.ckpt --classify_choice multi_class --swa \
--itr 5 --learning_rate 0.0001 --train_epochs 200 --patience 15

# P-ADIC
python -u run.py --method BIOT --task_name supervised --is_training 1 --root_path ./dataset/128Hz/ --model_id S-P-ADIC-Multi --model BIOT --data MultiDatasets \
--training_datasets P-ADIC \
--testing_datasets P-ADIC \
--batch_size 512 --checkpoints_path ./checkpoints/BIOT/pretrain_biot/BIOT/EEG-six-datasets-18-channels.ckpt --classify_choice multi_class --swa \
--itr 5 --learning_rate 0.0001 --train_epochs 200 --patience 15

# CAUEEG
python -u run.py --method BIOT --task_name supervised --is_training 1 --root_path ./dataset/128Hz/ --model_id S-CAUEEG-Multi --model BIOT --data MultiDatasets \
--training_datasets CAUEEG \
--testing_datasets CAUEEG \
--batch_size 1024 --checkpoints_path ./checkpoints/BIOT/pretrain_biot/BIOT/EEG-six-datasets-18-channels.ckpt --classify_choice multi_class --swa \
--itr 5 --learning_rate 0.0001 --train_epochs 200 --patience 15

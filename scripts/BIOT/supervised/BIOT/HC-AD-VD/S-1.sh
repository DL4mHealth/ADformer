# Training
# CAUEEG
python -u run.py --method BIOT --task_name supervised --is_training 1 --root_path ./dataset/128Hz/ --model_id S-CAUEEG-Dementia --model BIOT --data MultiDatasets \
--training_datasets CAUEEG-Dementia \
--testing_datasets CAUEEG-Dementia \
--batch_size 1024 --checkpoints_path ./checkpoints/BIOT/pretrain_biot/BIOT/EEG-six-datasets-18-channels.ckpt --classify_choice hc_ad_vd --swa \
--itr 5 --learning_rate 0.0001 --train_epochs 200 --patience 15

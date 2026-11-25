# Training
# CAUEEG
python -u run.py --method ModernTCN --task_name supervised --is_training 1 --root_path ./dataset/128Hz/ --model_id S-CAUEEG-Dementia --model ModernTCN --data MultiDatasets \
--training_datasets CAUEEG-Dementia \
--testing_datasets CAUEEG-Dementia \
--batch_size 1024 --ffn_ratio 1 --patch_len 16 --stride 8 --num_blocks 1 1 1 1 --large_size 9 9 9 9 --small_size 5 5 5 5 --dims 32 64 128 128 --classify_choice hc_ad_vd --swa \
--itr 5 --learning_rate 0.0001 --train_epochs 200 --patience 15

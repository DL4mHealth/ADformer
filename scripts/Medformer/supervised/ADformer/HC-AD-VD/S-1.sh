# Training
# CAUEEG
python -u run.py --method Medformer --task_name supervised --is_training 1 --root_path ./dataset/128Hz/ --model_id S-CAUEEG-Dementia --model Medformer --data MultiDatasets \
--training_datasets CAUEEG-Dementia \
--testing_datasets CAUEEG-Dementia \
--patch_len_list 2,4,8 \
--e_layers 12 --batch_size 512 --n_heads 8 --d_model 128 --d_ff 256 --classify_choice hc_ad_vd --swa \
--itr 5 --learning_rate 0.0001 --train_epochs 200 --patience 15

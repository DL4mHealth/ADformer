# Training
# CAUEEG
python -u run.py --method ManualFeature --task_name supervised --is_training 1 --root_path ./dataset/128Hz/ --model_id S-CAUEEG-Dementia --model ManualFeature --data MultiDatasets \
--training_datasets CAUEEG-Dementia \
--testing_datasets CAUEEG-Dementia \
--batch_size 512 --classify_choice hc_ad_vd --swa \
--itr 5 --learning_rate 0.0001 --train_epochs 200 --patience 15

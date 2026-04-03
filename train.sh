# CUDA_VISIBLE_DEVICES=3,4 torchrun  --master_port=29505 --nproc_per_node=2 train.py --expname test --rootdir . --distributed --ft_corrup 'gen' --eval_dataset 'llff_test_dyn' --train_dataset 'ibrnet_collected_dyn' --N_rand 256

CUDA_VISIBLE_DEVICES=0 python train.py --expname test --rootdir . --ft_corrup 'gen' --eval_dataset 'llff_test_dyn' --train_dataset 'ibrnet_collected_dyn'
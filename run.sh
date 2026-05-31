### TRAIN ###
# CUDA_VISIBLE_DEVICES=4,5,6,7 \
# python train.py \
# --epochs 300 \
# --batch_size 2 \
# --lr 2e-4 \
# --patch_size 128 \
# --data_file_dir ./dataset/ \
# --ckpt_dir ./checkpoints/exp1/ \
# --ckpt_name exp1 \
# --num_gpus 4

#############################################
# EXPERIMENT=exp4
# echo "Training experiment: ${EXPERIMENT}"
# CUDA_VISIBLE_DEVICES=4,5,6,7 \
# python train_wavelet_loss.py \
# --epochs 300 \
# --batch_size 2 \
# --lr 2e-4 \
# --patch_size 128 \
# --data_file_dir ./dataset/ \
# --ckpt_dir ./checkpoints/${EXPERIMENT}/ \
# --ckpt_name ${EXPERIMENT} \
# --num_gpus 4 \
# --wandb_name ${EXPERIMENT}

#############################################
# EXPERIMENT=exp5
# echo "Training experiment: ${EXPERIMENT}"
# CUDA_VISIBLE_DEVICES=4,5,6,7 \
# python train.py \
# --epochs 300 \
# --batch_size 4 \
# --lr 2e-4 \
# --patch_size 64 \
# --data_file_dir ./dataset/ \
# --ckpt_dir ./checkpoints/${EXPERIMENT}/ \
# --ckpt_name ${EXPERIMENT} \
# --num_gpus 4 \
# --wandb_name ${EXPERIMENT}

#############################################
# EXPERIMENT=exp6
# echo "Training experiment: ${EXPERIMENT}"
# CUDA_VISIBLE_DEVICES=3,4,6,7 \
# python train.py \
# --epochs 300 \
# --batch_size 1 \
# --lr 2e-4 \
# --patch_size 192 \
# --data_file_dir ./dataset/ \
# --ckpt_dir ./checkpoints/${EXPERIMENT}/ \
# --ckpt_name ${EXPERIMENT} \
# --num_gpus 4 \
# --wandb_name ${EXPERIMENT}


#############################################
# EXPERIMENT=exp8
# echo "Training experiment: ${EXPERIMENT}"
# CUDA_VISIBLE_DEVICES=3,4,6,7 \
# python train.py \
# --epochs 300 \
# --batch_size 2 \
# --lr 2e-4 \
# --patch_size 128 \
# --data_file_dir ./dataset/ \
# --ckpt_dir ./checkpoints/${EXPERIMENT}/ \
# --ckpt_name ${EXPERIMENT} \
# --num_gpus 4 \
# --wandb_name ${EXPERIMENT} \
# --use_strong_aug True

# #############################################
# EXPERIMENT=exp9
# echo "Training experiment: ${EXPERIMENT}"
# CUDA_VISIBLE_DEVICES=3,4,6,7 \
# python train_aux_classifier.py \
# --epochs 300 \
# --batch_size 2 \
# --lr 2e-4 \
# --patch_size 128 \
# --data_file_dir ./dataset/ \
# --ckpt_dir ./checkpoints/${EXPERIMENT}/ \
# --ckpt_name ${EXPERIMENT} \
# --num_gpus 4 \
# --wandb_name ${EXPERIMENT} \
# --use_strong_aug False

# #############################################
# EXPERIMENT=exp10
# echo "Training experiment: ${EXPERIMENT}"
# CUDA_VISIBLE_DEVICES=3,4,6,7 \
# python train_charbonnier_loss.py \
# --epochs 300 \
# --batch_size 2 \
# --lr 2e-4 \
# --patch_size 128 \
# --data_file_dir ./dataset/ \
# --ckpt_dir ./checkpoints/${EXPERIMENT}/ \
# --ckpt_name ${EXPERIMENT} \
# --num_gpus 4 \
# --wandb_name ${EXPERIMENT} \
# --use_strong_aug False

#############################################
EXPERIMENT=Final
echo "Training experiment: ${EXPERIMENT}"
CUDA_VISIBLE_DEVICES=1,5 \
python train_final.py \
--epochs 950 \
--batch_size 2 \
--lr 2e-4 \
--patch_size 192 \
--data_file_dir ./hw4_realse_dataset/ \
--ckpt_dir ./checkpoints/${EXPERIMENT}/ \
--ckpt_name ${EXPERIMENT} \
--num_gpus 2 \
--wandb_name ${EXPERIMENT} \
--use_strong_aug True
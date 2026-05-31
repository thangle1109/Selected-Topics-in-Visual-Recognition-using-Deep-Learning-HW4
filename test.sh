# ### TEST ###
# EXPERIMENT=exp10
# echo "Testing experiment: ${EXPERIMENT}"
# CUDA_VISIBLE_DEVICES=0 python demo.py \
# --test_path ./dataset/test/degraded \
# --exp_name ${EXPERIMENT} \
# --output_path results/${EXPERIMENT}/ \
# --ckpt_path checkpoints/${EXPERIMENT}/${EXPERIMENT}.ckpt \
# --tile True \
# --tile_size 128 \
# --tile_overlap 32

# #######################################
# EXPERIMENT=exp5
# echo "Testing experiment: ${EXPERIMENT}"
# CUDA_VISIBLE_DEVICES=0 python demo.py \
# --test_path ./dataset/test/degraded \
# --exp_name ${EXPERIMENT} \
# --output_path results/${EXPERIMENT}/ \
# --ckpt_path checkpoints/${EXPERIMENT}/${EXPERIMENT}.ckpt \
# --tile True \
# --tile_size 64 \
# --tile_overlap 32

# #######################################
# EXPERIMENT=exp7
# echo "Testing experiment: ${EXPERIMENT}"
# CUDA_VISIBLE_DEVICES=0 python demo.py \
# --test_path ./dataset/test/degraded \
# --exp_name ${EXPERIMENT} \
# --output_path results/${EXPERIMENT}/ \
# --ckpt_path checkpoints/exp1/exp1.ckpt \
# --tile True \
# --tile_size 128 \
# --tile_overlap 32

# #######################################
# EXPERIMENT=exp6
# echo "Testing experiment: ${EXPERIMENT}"
# CUDA_VISIBLE_DEVICES=0 python demo.py \
# --test_path ./dataset/test/degraded \
# --exp_name ${EXPERIMENT} \
# --output_path results/${EXPERIMENT}/ \
# --ckpt_path checkpoints/${EXPERIMENT}/${EXPERIMENT}.ckpt \
# --tile True \
# --tile_size 192 \
# --tile_overlap 32


# EXPERIMENT=exp6
# echo "Testing experiment: ${EXPERIMENT}"
# CUDA_VISIBLE_DEVICES=0 python demo_TTA.py \
# --test_path ./dataset/test/degraded \
# --exp_name ${EXPERIMENT} \
# --output_path results/${EXPERIMENT}/ \
# --ckpt_path checkpoints/${EXPERIMENT}/${EXPERIMENT}.ckpt \
# --tile True \
# --tile_size 192 \
# --tile_overlap 160

# #######################################
# EXPERIMENT=exp9
# echo "Testing experiment: ${EXPERIMENT}"
# CUDA_VISIBLE_DEVICES=5 python demo.py \
# --test_path ./dataset/test/degraded \
# --exp_name ${EXPERIMENT} \
# --output_path results/${EXPERIMENT}/ \
# --ckpt_path checkpoints/${EXPERIMENT}/${EXPERIMENT}.ckpt \
# --tile True \
# --tile_size 64 \
# --tile_overlap 32 \
# --use_aux_classifier

#######################################
EXPERIMENT=Final
echo "Testing experiment: ${EXPERIMENT}"
CUDA_VISIBLE_DEVICES=6 python demo_TTA.py \
--test_path ./hw4_realse_dataset/test/degraded \
--exp_name ${EXPERIMENT} \
--output_path results/${EXPERIMENT}/ \
--ckpt_path checkpoints/${EXPERIMENT}/${EXPERIMENT}.ckpt \
--tile True \
--tile_size 192 \
--tile_overlap 184
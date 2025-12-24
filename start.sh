CUDA_VISIBLE_DEVICES=5 python train_refactored.py \
  --train-images npzs/train_images \
  --train-labels npzs/train_labels \
  --outdir . \
  --max-epochs 50 \
  --volume-shape 160 160 160

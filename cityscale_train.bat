@echo off

REM takes 2100s on Ada 2000 (device 1)
set CUDA_VISIBLE_DEVICES=0

REM uv run python inferencer.py --config=config/toponet_vitb_256_spacenet.yaml --checkpoint=sam_ckpts/spacenet_vitb_256_e10.ckpt
REM uv run python inferencer.py --config=config/toponet_vitb_256_spacenet_google_z18.yaml --checkpoint=sam_ckpts/spacenet_vitb_256_e10.ckpt

REM cd cityscale && uv run python generate_labels.py

REM around 0.76034 val_mask_loss (wrong config used)
REM for training
REM uv run python train.py --config=config/city-scale/toponet_vitb_512/base.yaml
REM uv run python train.py --config=config/city-scale/toponet_vitb_512/debug.yaml --fast_dev_run=True --precision=32

REM for debugging
REM uv run python train.py --config=config/city-scale/toponet_vitb_512/debug.yaml --dev_run
REM uv run python train.py --config=config/city-scale/toponet_vitb_512/debug.yaml

REM perform inference using trained checkpoint
REM uv run python inferencer.py --config=config/city-scale/toponet_vitb_512/debug.yaml --output_dir=cityscale-debug --checkpoint=lightning_logs\ygvtensr\checkpoints\epoch=1-step=288.ckpt
REM Inference completed for config/city-scale/toponet_vitb_512/debug.yaml in 529.1130740642548 seconds.

REM compute APLS
REM cd cityscale_metrics && apls.bat save\cityscale-debug

REM compute TOPO
REM cd cityscale_metrics && topo.bat save\cityscale-debug

REM uv run python train.py --config=config/city-scale/toponet_vitb_512/base.yaml --resume lightning_logs\q9cg71a2\checkpoints\epoch=112-step=16272.ckpt
REM uv run python inferencer.py --config=config/city-scale/toponet_vitb_512/base.yaml --output_dir=cityscale-baseline --checkpoint=lightning_logs\q9cg71a2\checkpoints\epoch=112-step=16272.ckpt
REM cd cityscale_metrics && apls.bat save\cityscale-baseline && topo.bat save\cityscale-baseline

REM uv run python inferencer.py --config=config/city-scale/toponet_vitb_512/base.yaml --output_dir=cityscale-170 --checkpoint=lightning_logs\fuldhdg0\checkpoints\last.ckpt
REM cd cityscale_metrics && apls.bat save\cityscale-baseline && topo.bat save\cityscale-baseline

REM uv run python test.py --config=config/city-scale/toponet_vitb_512/base.yaml --checkpoint lightning_logs\k2vwknze\checkpoints\epoch=2-step=432.ckpt
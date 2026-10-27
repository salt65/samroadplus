@echo off

REM takes 2100s on Ada 2000 (device 1)
set CUDA_VISIBLE_DEVICES=0

REM cd spacenet && uv run python generate_labels.py

REM for training
REM uv run python train.py --config=config/space/debug.yaml --dev_run
REM uv run python train.py --config=config/space/debug.yaml
REM uv run python train.py --config=config/space/toponet_vitb_256_spacenet.yaml
REM uv run python train.py --config=config/space/toponet_vitb_256_spacenet.yaml --resume lightning_logs\j4c9e1lu\checkpoints\last.ckpt

REM for testing and getting thresholds
REM uv run python test.py --config=config/space/toponet_vitb_256_spacenet.yaml --checkpoint=lightning_logs\61dgf1zb\checkpoints\epoch=277-step=8896.ckpt
REM uv run python test.py --config=config/space/toponet_vitb_256_spacenet.yaml --checkpoint=lightning_logs\b5uod00r\checkpoints\epoch=315-step=10112.ckpt

REM uv run python compute_threshold/test.py --config config/space/toponet_vitb_256_spacenet.yaml --checkpoint lightning_logs\b5uod00r\checkpoints\epoch=315-step=10112.ckpt
REM python compute_threshold/test.py --config config/space/toponet_vitb_256_spacenet.yaml --checkpoint
REM uv run python compute_threshold/compute_best_threshold.py --target kp
REM uv run python compute_threshold/compute_best_threshold.py --target road

REM uv run python inferencer.py --config=config/space/toponet_vitb_256_spacenet.yaml --output_dir=spacenet-baseline-277-mag2 --checkpoint=lightning_logs\61dgf1zb\checkpoints\epoch=277-step=8896.ckpt

REM uv run python inferencer.py --config=config/space/toponet_vitb_256_spacenet.yaml --output_dir=spacenet-baseline-debug --checkpoint=lightning_logs\61dgf1zb\checkpoints\epoch=417-step=13376.ckpt
REM uv run python inferencer.py --config=config/space/toponet_vitb_256_spacenet.yaml --output_dir=spacenet-baseline --checkpoint=lightning_logs\61dgf1zb\checkpoints\epoch=417-step=13376.ckpt
REM uv run python inferencer.py --config=config/space/toponet_vitb_256_spacenet.yaml --output_dir=spacenet-baseline-277-mag --checkpoint=lightning_logs\61dgf1zb\checkpoints\epoch=277-step=8896.ckpt
REM uv run python inferencer.py --config=config/space/toponet_vitb_256_spacenet.yaml --output_dir=spacenet-baseline2 --checkpoint=lightning_logs\j4c9e1lu\checkpoints\epoch=447-step=14336.ckpt
REM uv run python inferencer.py --config=config/space/toponet_vitb_256_spacenet.yaml --output_dir=spacenet-baseline-302 --checkpoint=lightning_logs\j4c9e1lu\checkpoints\epoch=302-step=9696.ckpt
uv run python inferencer.py --config=config/space/toponet_vitb_256_spacenet.yaml --output_dir=spacenet-baseline-315 --checkpoint=lightning_logs\b5uod00r\checkpoints\epoch=315-step=10112.ckpt

REM TOPO: [0.7920093409537552, 0.9295918513224597, 0.6899017217347176]
REM APLS 0.6952976573033708

REM cd spacenet_metrics && apls.bat save\spacenet-baseline && topo.bat save\spacenet-baseline
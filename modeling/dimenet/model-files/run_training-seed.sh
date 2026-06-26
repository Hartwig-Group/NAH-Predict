#!/bin/bash

WORKING_DIR=$1
WANDB_PROJECT="NAH-Predict-Modeling"

echo "Starting training..."

split=$2
seed=$3

echo "----------------------------------------------------"
echo "RUNNING: Split=${split}, Seed=${seed}"
echo "----------------------------------------------------"

time_uid=$(date +%s)
run_name="split_${split}-seed_${seed}-time_${time_uid}"

OUTPUT_DIR="${WORKING_DIR}/models/${split}/seed_${seed}/"
DATA_JSON="${WORKING_DIR}/data/${split}-${seed}.json"

mkdir -p "${OUTPUT_DIR}"

if find "${OUTPUT_DIR}" -name "results.csv" | read; then
  echo "Skipping split ${split}, seed ${seed} because results.csv already exists."
  exit 0
fi

uv run python train_cli.py fit \
  --config config.yaml \
  --data.split_json="${DATA_JSON}" \
  --trainer.default_root_dir="${OUTPUT_DIR}" \
  --trainer.logger+=lightning.pytorch.loggers.TensorBoardLogger \
  --trainer.logger.save_dir="${OUTPUT_DIR}" \
  --trainer.logger+=lightning.pytorch.loggers.WandbLogger \
  --trainer.logger.project="${WANDB_PROJECT}" \
  --trainer.logger.name="${run_name}" \
  --trainer.logger.save_dir="${OUTPUT_DIR}" \
  --seed_everything="${seed}" \
  "${@:4}"

if [ $? -ne 0 ]; then
  echo "ERROR occurred for split ${split} and seed ${seed}."
fi

echo "All training runs completed."
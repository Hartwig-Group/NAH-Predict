#!/bin/bash

model_dir=$1
max_split=$2

# Common arguments for all runs
ARGS="--data.batch_size=32 \
--optimizer.init_args.lr=3e-4 \
--data.init_args.use_topo=True \
--trainer.gradient_clip_val=0.1 \
--trainer.max_epochs=200 \
--model.init_args.mlp_input_dim=256 \
--model.init_args.mlp_dropout=0.1"

for split in $(seq 0 $max_split); do
    for seed in {0..4}; do
        bash run_training-seed.sh $model_dir $split $seed $ARGS 
    done                                    
done

exit 0
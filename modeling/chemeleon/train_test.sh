#!/bin/bash

# Handle Ctrl+C gracefully
trap 'echo -e "\nInterrupted. Exiting..."; exit 130' INT TERM

cd $1 

for i in $(seq 0 $2); do
    for seed in $(seq 0 4); do
        if [ -f "models/${i}/seed_${seed}/predictions.csv" ]; then
            echo "Skipping i=${i} seed=${seed} - predictions.csv already exists"
            continue
        fi

        uv run chemprop train \
            --pytorch-seed ${seed} \
            --splits-column split \
            --data-path data/${i}/seed_${seed}/data.csv \
            --task-type regression \
            --output-dir models/${i}/seed_${seed} \
            --smiles-columns ligand_1_smiles ligand_2_smiles startingmat_1_smiles \
            --from-foundation CheMeleon \
            --target-columns product_1_ddG

        uv run chemprop predict \
            --test-path data/${i}/seed_${seed}/data.csv \
            --model-path models/${i}/seed_${seed} \
            --output models/${i}/seed_${seed}/predictions.csv \
            --smiles-columns ligand_1_smiles ligand_2_smiles startingmat_1_smiles \
            --devices 1
    done
done

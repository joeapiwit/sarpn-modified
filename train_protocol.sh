# Full code for train.sh

#!/usr/bin/env bash

# Assuming the new custom config file is named 'acne_severity_rpn.py'
CONFIG=configs/acne_severity_rpn.py 
GPUS=1 # Set this to the number of GPUs you want to use

# Run training for 5-fold cross-validation
for FOLD in {0..4}; do
    echo "--- Starting Training for Fold ${FOLD} ---"
    
    # Use MMDetection's utility to launch the training
    # The --cfg-options dynamically injects the fold number into the config
    # to select the correct NNEW_train/val/test_FOLD.txt files.
    PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
    python -m torch.distributed.launch --nproc_per_node=$GPUS --master_port=$(($RANDOM + 10000)) \
        $(dirname $0)/train.py $CONFIG \
        --work-dir ./work_dirs/acne_fold_${FOLD} \
        --seed 0 \
        --cfg-options data.train.fold=${FOLD} data.val.fold=${FOLD} data.test.fold=${FOLD} \
        --deterministic
        
    echo "--- Fold ${FOLD} Training Complete ---"
done
# This script simply enables training several models at the same time. Experiments were run
# on an H100 with 8 GPUs, and given the model size multiple runs are possible in parallel
# without slowing things down. See `combos` for where to specify the various hp choices
# (lr, wd, ep, spec, train_size, seed). `MAX_JOBS` specifies max parallel job count

# TODO: specify, this is where tokenized tinystories datasets should live.
WORKSPACE=
# TODO: specify, this is where trained models will be placed.
OUTPUT_DIR=

train_size_0=1_048_576
train_size_1=2_097_152
train_size_2=4_194_304
train_size_3=8_388_608
train_size_4=16_777_216
train_size_5=33_554_432
train_size_6=67_108_864
train_size_7=134_217_728
train_size_8=268_435_456

# Already ran:
# "1e-3|3.0|8|large|$train_size_6|1235"
# "1e-3|3.0|8|large|$train_size_7|1235"
# "1e-3|3.0|8|large|$train_size_8|1235"
combos=(
    "1e-3|3.0|8|large|$train_size_5|1235"
    "3e-3|10.0|28|large|$train_size_0|1235"
    "3e-3|10.0|28|large|$train_size_1|1235"
    "3e-3|3.0|28|large|$train_size_2|1235"
    "3e-3|3.0|28|large|$train_size_3|1235"
    "1e-3|3.0|24|large|$train_size_4|1235"
)

MAX_JOBS=1
pids=()
running=0

wait_any () {
  # Wait until *one* PID in pids finishes, then remove it from the list.
  while :; do
    for i in "${!pids[@]}"; do
      pid="${pids[i]}"
      if ! kill -0 "$pid" 2>/dev/null; then
        # reap it (avoid zombies) and remove from array
        wait "$pid" 2>/dev/null || true
        unset 'pids[i]'
        # re-pack array indexes
        pids=("${pids[@]}")
        return 0
      fi
    done
    sleep 0.2
  done
}

for combo in "${combos[@]}"; do
    IFS='|' read -r lr wd ep spec train_size seed <<<"$combo"
    # throttle
    while [ "${#pids[@]}" -ge "$MAX_JOBS" ]; do
        wait_any
    done
    echo "Launching: ep=$ep lr=$lr wd=$wd, spec=$spec, train_size=$train_size, seed=$seed"

    # --train_tokens 16777216 \
    python train_hf.py \
        --train_dataset $WORKSPACE/tinystories/tinystories.BPE8192.train.npy \
        --val_dataset $WORKSPACE/tinystories/tinystories.BPE8192.valid.npy \
        --vocab_size 8192 \
        --block_size 512 \
        --batch_size 64 \
        --per_device_train_batch_size 8 \
        --per_device_val_batch_size 16 \
        --train_tokens $train_size \
        --val_tokens 1048576 \
        --eval_steps 10 \
        --save_steps 10 \
        --logging_steps 5 \
        --n_epochs $ep \
        --lr $lr \
        --weight_decay $wd \
        --output_dir $OUTPUT_DIR \
        --global_seed $seed \
        --spec $spec &
      pids+=("$!")
done
# wait the rest
while [ "${#pids[@]}" -gt 0 ]; do
  wait_any
done

echo "All done."

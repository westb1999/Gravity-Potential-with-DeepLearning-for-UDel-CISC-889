#!/bin/bash
# DR4 flow-training sweep: 30/60/90/120 epochs x 16 flows each (this script submits 60/90/120), differing only in epoch count.
# Same seeds (flow ids 0-15) in every batch, same data, so the epoch count is the only thing that changes.
# Run on the Expanse login node:  bash /expanse/lustre/projects/del126/yelgharably/CISC889/sbatch/submit_dr4_sweep.sh
# Time limits come from ~500 s/epoch on 791,581 stars (measured locally, 1 thread) plus margin; check sacct afterwards.
S=/expanse/lustre/projects/del126/yelgharably/CISC889/sbatch/run_gaia_flows.sbatch
# The 30-epoch batch was submitted separately (OUTDIR=flows_dr4), so it is not repeated here.
for cfg in "60 16:00:00" "90 24:00:00" "120 30:00:00"; do
    set -- $cfg
    sbatch --job-name=dr4e$1 --time=$2 --export=ALL,DATA=gaia_dr4_6d.npz,OUTDIR=flows_dr4_e$1,EPOCHS=$1 "$S"
done

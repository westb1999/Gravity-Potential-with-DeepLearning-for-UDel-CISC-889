#!/bin/bash
# DR4 flow-training sweep: 30/60/90/120 epochs x 16 flows each (this script submits 60/90/120), differing only in epoch count.
# Same seeds (flow ids 0-15) in every batch, same data, so the epoch count is the only thing that changes.
# Run on the Expanse login node:  bash /expanse/lustre/projects/del126/yelgharably/CISC889/sbatch/submit_dr4_sweep.sh
# Time limits: DR3 flows on Expanse took 3676-5566 s for 30 epochs on 549,189 stars (2.0-3.1 min/epoch), i.e. about
# 3.0-4.5 min/epoch on 791,581 stars; limits are ~1.8x the slow end. Check sacct afterwards.
S=/expanse/lustre/projects/del126/yelgharably/CISC889/sbatch/run_gaia_flows.sbatch
# NOTE: only the 60-epoch batch was kept; the 90 and 120 batches were cancelled after 60 epochs showed no change vs 30 (gaia/DR4_RESULTS.md).
# The 30-epoch batch was submitted separately (OUTDIR=flows_dr4), so it is not repeated here.
for cfg in "60 8:00:00" "90 12:00:00" "120 16:00:00"; do
    set -- $cfg
    sbatch --job-name=dr4e$1 --time=$2 --export=ALL,DATA=gaia_dr4_6d.npz,OUTDIR=flows_dr4_e$1,EPOCHS=$1 "$S"
done

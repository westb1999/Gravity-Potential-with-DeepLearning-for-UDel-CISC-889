#!/bin/bash
#SBATCH --job-name=cisc889phi
#SBATCH --account=del126
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --array=0-35
#SBATCH --output=/expanse/lustre/projects/del126/yelgharably/CISC889/logs/%x_%A_%a.out
#SBATCH --error=/expanse/lustre/projects/del126/yelgharably/CISC889/logs/%x_%A_%a.err
#SBATCH --mail-user=yelghara@udel.edu
#SBATCH --mail-type=ALL

# Potential (Phi) training on the DR4 flow gradients, 30/60/90/120 epochs, old loss vs new loss.
#   sbatch /expanse/lustre/projects/del126/yelgharably/CISC889/sbatch/run_gaia_phi_sweep.sbatch
#
# 36 tasks = 3 models x 4 training lengths x 3 seeds.   task = 12*model + 3*length + seed
#   model 0  old : original Deep Potential loss only (stationarity + negative-density penalty), gaia_phi.py --arm baseline
#   model 1  new : Gauss-law flux (lohi, M_enc <= 1.3 M_bar) + exterior vacuum penalty (--ext 1) + mean gauge pin (--pin 1)
#   model 2  new : same with the upper bound at 1.6 M_bar
#   length     : 30/60/90/120 epochs = 3000/6000/9000/12000 steps (100 steps/epoch; one epoch = ~99.8k stars / batch 1024 = ~97 steps)
# Same recipe as the DR3 vs DR4 fits already done locally (lr 3e-3, batch 1024, best checkpoint by the stationarity loss).
# Needs gaia/gaia_phi.py (version with --ext/--pin), gaia/baryon_model.py, gauss_flux/gauss_flux.py and the DR4 flows in gaia/flows_dr4.
set -euo pipefail
ROOT=/expanse/lustre/projects/del126/yelgharably/CISC889
CONDA_ENV="${CONDA_ENV:-chgnet}"
FLOWS="${FLOWS:-flows_dr4}"; OUTDIR="${OUTDIR:-phi_sweep}"
cd "$ROOT/gaia"
mkdir -p "$OUTDIR"

TASK="${SLURM_ARRAY_TASK_ID}"
SEED=$(( TASK % 3 )); LEN=$(( (TASK / 3) % 4 )); MODEL=$(( TASK / 12 ))
EPOCHS=(30 60 90 120); STEPS=$(( ${EPOCHS[$LEN]} * 100 ))
case "$MODEL" in
    0) OPTS="--arm baseline" ;;
    1) OPTS="--arm lohi --hi-scale 1.3 --ext 1 --pin 1" ;;
    2) OPTS="--arm lohi --hi-scale 1.6 --ext 1 --pin 1" ;;
    *) echo "bad task id ${TASK}" >&2; exit 1 ;;
esac

THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS=$THREADS OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS \
       NUMEXPR_NUM_THREADS=$THREADS VECLIB_MAXIMUM_THREADS=$THREADS
export CISC889_DEVICE=cpu MPLBACKEND=Agg PYTHONUNBUFFERED=1

# Lmod's cache fails intermittently on some nodes -> retry, then continue (the conda env does not need the modules)
ok=0
for try in 1 2 3 4; do
    if module purge && module load cpu/0.21.2a; then ok=1; break; fi
    echo "module load failed (try ${try}); retrying" >&2; sleep 10
done
[ "$ok" = 1 ] || echo "WARNING: module load never succeeded; continuing with conda env only" >&2

source /expanse/lustre/projects/del126/yelgharably/LAMMPS/miniforge3/etc/profile.d/conda.sh
conda activate "$CONDA_ENV"
python3 -c "import numpy, scipy, matplotlib, torch; print('env ok: torch', torch.__version__, 'numpy', numpy.__version__)" \
    || { echo "FATAL: env '$CONDA_ENV' lacks numpy/scipy/matplotlib/torch -- see sbatch/ENV_SETUP.md" >&2; exit 1; }
[ -d "$FLOWS" ] && [ "$(ls "$FLOWS"/flow_*.npz | wc -l)" -ge 1 ] || { echo "FATAL: no flows in $ROOT/gaia/$FLOWS" >&2; exit 1; }

echo "task ${TASK}: model ${MODEL} (${OPTS}) epochs ${EPOCHS[$LEN]} steps ${STEPS} seed ${SEED} host=$(hostname) $(date)"
python3 -u gaia_phi.py --flows "$FLOWS" --outdir "$OUTDIR" --steps "$STEPS" --seed "$SEED" $OPTS
echo "finished $(date)"

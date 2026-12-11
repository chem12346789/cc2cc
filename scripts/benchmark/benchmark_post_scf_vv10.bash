#!/bin/bash
#slurm options
#SBATCH -p gpu
#SBATCH --nodes 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=2400:00:00
#SBATCH -a 0-54%1
#SBATCH -J benchmark-vv10
#SBATCH -o log/detail/benchmark-vv10-%A-%a.log -e log/detail/benchmark-vv10-%A-%a.err

SCRIPT_DIR="scripts"
source "${SCRIPT_DIR}/__lib__/runtime.sh"
source "${SCRIPT_DIR}/__lib__/test_job.sh"

export load_model_args="--load b3lyp-post-vv10 --load_epoch -1"
export if_continue_args=1
export IF_GRAD=0
export name_mol_reverse=0
export DATASET="gmtkn-def2"
export basis_args="${basis_args:-def2-QZVP(D)}"

select_molecule_profile gmtkn55 || exit $?
if [[ "${name_mol_input}" == "molecule_BH76RC" ]]; then
    echo "BH76RC uses the molecules evaluated by the BH76 task."
    exit 0
fi

setup_gpu_test_job 256000 20000
echo "NUMBER_OF_THREADS=${NUMBER_OF_THREADS}"

begin_test_job benchmark_post_scf_vv10
run_gpu_benchmark_job ${load_model_args} --benchmark_method b3lyp --benchmark_disp post-vv10
finish_test_job

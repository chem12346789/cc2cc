workspace=/home/chenzihao/workspace/cc2cc_test5
backup=~/workspace/2025.1
local_grids_dft=/home/dhem/workspace/2025.1/data/grids_dft
checkpoint_options=(-Pauv --exclude 'trash' --exclude 'backup' --exclude 'saved')

run_rsync() {
    rsync "$@"
}

if [[ -n $SSH_CONNECTION ]]; then
    case "$(hostname)" in
    "manage.hkcorp.internal")
        echo "Syncing files from manage.hkqai"
        servers=(dgx1 dgx2 data_generation)
        for directory in validate validate_hkqai validate_hkqai_done; do
            for server in "${servers[@]}"; do
                echo "Syncing ${directory} from ${server} to manage.hkqai"
                run_rsync -Pauv "${server}:${workspace}/${directory}/" "${workspace}/${directory}/"
            done
            for server in "${servers[@]}"; do
                echo "Syncing ${directory} from manage.hkqai to ${server}"
                run_rsync -Pauv "${workspace}/${directory}/" "${server}:${workspace}/${directory}/"
            done
        done

        for server in dgx1 dgx2; do
            run_rsync "${checkpoint_options[@]}" "${server}:${workspace}/checkpoints/" "${workspace}/checkpoints"
        done
        for server in dgx1 dgx2; do
            run_rsync "${checkpoint_options[@]}" "${workspace}/checkpoints/" "${server}:${workspace}/checkpoints"
        done

        echo "copy grids_dft from dgx1 to manage.hkqai"
        run_rsync -Pauv "dgx1:${workspace}/data/grids_dft/" "${workspace}/data/grids_dft/"
        echo "copy grids_dft from data_generation to manage.hkqai.hpc"
        run_rsync -Pauv "data_generation:${workspace}/data/grids_dft/" "${workspace}/data/grids_dft/"
        echo "copy grids_dft from dgx2 to manage.hkqai.hpc"
        run_rsync -Pauv "dgx2:${workspace}/data/grids_dft/" "${workspace}/data/grids_dft/"
        echo "copy grids_dft from manage.hkqai.hpc to dgx1"
        run_rsync -Pauv "${workspace}/data/grids_dft/" "dgx1:${workspace}/data/grids_dft/"
        echo "copy grids_dft from manage.hkqai.hpc to data_generation"
        run_rsync -Pauv "${workspace}/data/grids_dft/" "data_generation:${workspace}/data/grids_dft/"
        echo "copy grids_dft from manage.hkqai.hpc to dgx2"
        run_rsync -Pauv "${workspace}/data/grids_dft/" "dgx2:${workspace}/data/grids_dft/"
        ;;
    "dgxa100svr01")
        echo "Syncing files from dgxa100svr01"
        for directory in validate validate_hkqai; do
            echo "Syncing ${directory} from hkqai to dgx1"
            run_rsync -Pauv "hkqai:${workspace}/${directory}/" "${workspace}/${directory}/"
            echo "Syncing ${directory} from dgx1 to hkqai"
            run_rsync -Pauv "${workspace}/${directory}/" "hkqai:${workspace}/${directory}/"
        done

        echo "copy grids_dft from hkqai to dgxa100svr01"
        run_rsync -Pauv "hkqai:${workspace}/data/grids_dft/" "${workspace}/data/grids_dft/"
        echo "copy grids_dft from data_generation to dgxa100svr01"
        run_rsync -Pauv "data_generation:${workspace}/data/grids_dft/" "${workspace}/data/grids_dft/"
        echo "copy grids_dft from dgxa100svr01 to hkqai"
        run_rsync -Pauv "${workspace}/data/grids_dft/" "hkqai:${workspace}/data/grids_dft"
        echo "copy grids_dft from dgxa100svr01 to data_generation"
        run_rsync -Pauv "${workspace}/data/grids_dft/" "data_generation:${workspace}/data/grids_dft"

        run_rsync "${checkpoint_options[@]}" "hkqai:${workspace}/checkpoints/" "${workspace}/checkpoints"
        run_rsync "${checkpoint_options[@]}" "${workspace}/checkpoints/" "hkqai:${workspace}/checkpoints"
        ;;
    "user-MZ73-LM1-000")
        echo "Syncing files from user-MZ73-LM1-000"
        echo "copy grids_dft from hkqai to user-MZ73-LM1-000"
        run_rsync -Pauv "hkqai:${workspace}/data/grids_dft/" "${workspace}/data/grids_dft/"
        echo "copy grids_dft from data_generation to user-MZ73-LM1-000"
        run_rsync -Pauv "dgx1:${workspace}/data/grids_dft/" "${workspace}/data/grids_dft/"
        echo "copy grids_dft from user-MZ73-LM1-000 to hkqai"
        run_rsync -Pauv "${workspace}/data/grids_dft/" "dgx1:${workspace}/data/grids_dft"
        echo "copy grids_dft from user-MZ73-LM1-000 to data_generation"
        run_rsync -Pauv "${workspace}/data/grids_dft/" "hkqai:${workspace}/data/grids_dft"
        ;;
    esac
else
    echo backup test
    run_rsync -Pauv "hkqai:${workspace}/data/test/" "${backup}/data/test"
    run_rsync -Pauv "dgx1:${workspace}/data/test/" "${backup}/data/test"
    run_rsync -Pauv "${backup}/data/test/" "hkqai:${workspace}/data/test"
    run_rsync -Pauv "${backup}/data/test/" "dgx1:${workspace}/data/test"

    echo backup checkpoints
    run_rsync "${checkpoint_options[@]}" "hkqai:${workspace}/checkpoints/" "${backup}/checkpoints"
    run_rsync "${checkpoint_options[@]}" "dgx1:${workspace}/checkpoints/" "${backup}/checkpoints"
    run_rsync "${checkpoint_options[@]}" "${backup}/checkpoints/" "hkqai:${workspace}/checkpoints"
    run_rsync "${checkpoint_options[@]}" "${backup}/checkpoints/" "dgx1:${workspace}/checkpoints"

    # echo backup grids_dft

    echo "Directory ~/workspace/2025.1/data/grids_dft exists. Proceeding with rsync."
    run_rsync -Pauv "dgx1:${workspace}/data/grids_dft/" "${backup}/data/grids_dft"
    run_rsync -Pauv "hkqai:${workspace}/data/grids_dft/" "${backup}/data/grids_dft"
    run_rsync -Pauv "dgx1:${workspace}/data/grids_dft/" "${local_grids_dft}"
    run_rsync -Pauv "hkqai:${workspace}/data/grids_dft/" "${local_grids_dft}"
    run_rsync -Pauv "${backup}/data/grids_dft/" "dgx1:${workspace}/data/grids_dft"
    run_rsync -Pauv "${backup}/data/grids_dft/" "hkqai:${workspace}/data/grids_dft"
fi

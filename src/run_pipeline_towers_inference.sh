#!/bin/bash
# ==============================================================================
# PIPELINE PER AL PREPROCESSAMENT I LA INFERÈNCIA DE DADES LiDAR PER BLOCS
# ==============================================================================
#
# DESCRIPCIÓ
# -----------
# Aquest script executa el pipeline de processament de dades LiDAR de manera
# independent per lots (batches).
#
# El conjunt de dades complet conté 33.947 fitxers LAS, que es processen en
# lots de 2.500 fitxers. L'últim lot conté els fitxers restants.
#
# Per a cada lot, el pipeline executa dos passos consecutius:
#
#   1. PREPROCESSAMENT
#      - Selecciona un rang de fitxers LAS a partir de la llista principal
#        mitjançant els arguments --start_idx i --end_idx.
#      - Divideix els fitxers LAS seleccionats en finestres més petites de
#        núvols de punts.
#      - Calcula i afegeix les característiques necessàries per a la inferència.
#      - Desa les finestres preprocessades com a fitxers .pt en un directori
#        específic per a cada lot.
#
#   2. INFERÈNCIA
#      - Carrega els fitxers .pt preprocessats corresponents al lot actual.
#      - Executa el model PointNet++ entrenat per detectar torres, línies i
#        aerogeneradors.
#      - Desa els resultats de la inferència en un directori específic del
#        model i del lot.
#
# CHECKPOINTING / PUNTS DE CONTROL
# ---------------------------------
# El pipeline utilitza fitxers de checkpoint per permetre reprendre
# l'execució després d'una interrupció o d'un error.
#
# Es creen dos checkpoints per a cada lot:
#
#   batch_X_preprocess.done
#       Indica que el preprocessament del lot X s'ha completat correctament.
#
#   batch_X_inference.done
#       Indica que la inferència del lot X s'ha completat correctament.
#
# Els checkpoints només es creen quan el script de Python corresponent
# finalitza correctament.
#
# Si el pipeline falla, en tornar a executar aquest script es saltaran
# automàticament tots els passos que ja s'hagin completat i es reprendrà
# l'execució des del primer pas pendent.
#
# Per exemple, si el pipeline falla durant la inferència del lot 5:
#
#   Lots 1-4:
#       preprocessament  -> omès
#       inferència       -> omesa
#
#   Lot 5:
#       preprocessament  -> omès
#       inferència       -> es torna a executar
#
#   Lots 6 en endavant:
#       preprocessament  -> s'executa
#       inferència       -> s'executa
#
# A més, el script de preprocessament comprova si els fitxers .pt de sortida
# ja existeixen i els omet. Això proporciona un nivell addicional de
# recuperació en cas que el preprocessament s'interrompi abans de crear el
# checkpoint del lot.
#
# INDEXACIÓ DELS LOTS
# -------------------
# Els índexs dels fitxers utilitzen una indexació basada en 0 en el script
# de preprocessament, i l'índex final (end_idx) és exclusiu:
#
#   Lot 1:    fitxers [0,      2500)
#   Lot 2:    fitxers [2500,   5000)
#   ...
#   Lot 13:   fitxers [30000,  32500)
#   Lot 14:   fitxers [32500,  33947)
#
# El nombre total de lots es calcula automàticament a partir del nombre total
# de fitxers i de la mida definida per a cada lot.
#
# ESTRUCTURA DELS DIRECTORIS
# ---------------------------
# Núvols de punts preprocessats:
#
#   OUT_PATH/
#       batch_1/
#           *.pt
#       batch_2/
#           *.pt
#       ...
#       batch_14/
#           *.pt
#
# Resultats de la inferència:
#
#   PREDICTION_PATH/
#       MODEL_NAME/
#           batch_1/
#               *.las
#               results_counts_*.csv
#           batch_2/
#               *.las
#               results_counts_*.csv
#           ...
#           batch_14/
#               *.las
#               results_counts_*.csv
#
# El directori amb el nom del model es genera a partir del nom del checkpoint
# del model, de manera que els resultats de diferents models es mantenen
# separats.
#
# ==============================================================================


set -euo pipefail

#############################################
# CONFIGURATION
#############################################

PYTHON="/home/m.caros/anaconda3/envs/prod_pytorch10/bin/python"

PREPROCESS_SCRIPT="/home/m.caros/work/AI_LIDARCAT3_CLS_PROD/data_proc/proc_towers_no_ground.py"

INFERENCE_SCRIPT="/home/m.caros/work/AI_LIDARCAT3_CLS_PROD/src/infer_towers_votes_vectorized.py"

IN_PATH="/mnt/lidar_BK/LAZ_L3v1_Backup"

# FILE_LIST="doc_txt/llista_blocs_seleccionats_inferencia.txt"

OUT_PATH="/mnt/QPcotLIDev01/LiDAR/DL_preproc/INFER_Ebre_80x80_s14_p8k_f64"

PREDICTION_PATH="/mnt/QPcotLIDev01/LiDAR/DL_predictions/INFER_EbreAll/torres_linies_molins"

CHECKPOINT_DIR="checkpoints_pipeline"

BATCH_LAS_SIZE=2700

DATASET_NAME="LIDARCAT3-EBRE"

N_POINTS=8000
W_SIZE=80
STRIDE=65.714
CPUS=16
MAX_N_PTS=400000

MODEL_CHECKPOINT="/home/m.caros/work/AI_LIDARCAT3_CLS_PROD/src/checkpoints/best_towers/0716-0955_tow_e297_iou76.pth"
MODEL_NAME="$(basename "${MODEL_CHECKPOINT}" .pth)"
DEVICE="cuda"
N_WORKERS=4


# ==============================================================================
# FITXER DE LOG DE TEMPS
# ==============================================================================

TIME_LOG="${CHECKPOINT_DIR}/pipeline_times.csv"

# Crear el fitxer amb la capçalera si encara no existeix
if [ ! -f "${TIME_LOG}" ]; then
    echo "batch,n_files,preprocess_time_min,inference_time_min" > "${TIME_LOG}"
fi

# ==============================================================================
# CONTROL DE ESPAI EN DISC
# ==============================================================================

# Llindars d'espai lliure
# Mostrar avís quan quedin menys de 500 GB
WARNING_SPACE_GB=500

# Aturar el pipeline quan quedin menys de 100 GB
CRITICAL_SPACE_GB=100


check_disk_space() {

    # Obtenir l'espai lliure en GB del sistema de fitxers
    # on es troba OUT_PATH
    AVAILABLE_GB=$(df -BG "${OUT_PATH}" | awk 'NR==2 {gsub("G","",$4); print $4}')

    echo ""
    echo "----------------------------------------------"
    echo "Espai lliure al disc: ${AVAILABLE_GB} GB"
    echo "----------------------------------------------"

    # Aturar si l'espai és críticament baix
    if [ "${AVAILABLE_GB}" -lt "${CRITICAL_SPACE_GB}" ]; then

        echo ""
        echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
        echo "ERROR: ESPAI INSUFICIENT AL DISC"
        echo "Espai lliure: ${AVAILABLE_GB} GB"
        echo "Llindar crític: ${CRITICAL_SPACE_GB} GB"
        echo "Pipeline aturat."
        echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
        echo ""

        exit 1

    # Mostrar avís si queda poc espai
    elif [ "${AVAILABLE_GB}" -lt "${WARNING_SPACE_GB}" ]; then

        echo ""
        echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
        echo "AVÍS: QUEDA POC ESPAI AL DISC"
        echo "Espai lliure: ${AVAILABLE_GB} GB"
        echo "Llindar d'avís: ${WARNING_SPACE_GB} GB"
        echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
        echo ""

    else

        echo "Espai disponible suficient."

    fi
}


#############################################
# CREATE DIRECTORIES
#############################################

mkdir -p "${CHECKPOINT_DIR}"
mkdir -p "${OUT_PATH}"
mkdir -p "${PREDICTION_PATH}"

#############################################
# COUNT FILES
#############################################

TOTAL_FILES=$(find "${IN_PATH}" -maxdepth 1 \( -name "*.las" -o -name "*.laz" \) | wc -l)

N_BATCHES=$(( (TOTAL_FILES + BATCH_LAS_SIZE - 1) / BATCH_LAS_SIZE ))

echo ""
echo "**********************************************************************"
echo " INICIANT INFERÈNCIA DEL MODEL DE TORRES, LÍNIES I MOLINS"
echo "**********************************************************************"
sleep 1
echo ""
echo "Directori d'entrada   : ${IN_PATH}"
echo "Total de fitxers .LAS : ${TOTAL_FILES}"
echo "Mida del lot          : ${BATCH_LAS_SIZE}"
echo "Nombre de lots        : ${N_BATCHES}"
echo "Model                 : ${MODEL_NAME}"
echo "**********************************************************************"

#############################################
# MAIN PIPELINE
#############################################

for ((BATCH_ID=1; BATCH_ID<=N_BATCHES; BATCH_ID++)); do

    START_IDX=$(( (BATCH_ID - 1) * BATCH_LAS_SIZE ))

    END_IDX=$(( BATCH_ID * BATCH_LAS_SIZE ))

    # Don't exceed total number of files
    if [ "${END_IDX}" -gt "${TOTAL_FILES}" ]; then
        END_IDX="${TOTAL_FILES}"
    fi

    N_FILES=$(( END_IDX - START_IDX ))

    BATCH_OUT_PATH="${OUT_PATH}/batch_${BATCH_ID}"

    PREPROCESS_CHECKPOINT="${CHECKPOINT_DIR}/batch_${BATCH_ID}_preprocess.done"

    INFERENCE_CHECKPOINT="${CHECKPOINT_DIR}/batch_${BATCH_ID}_inference.done"

    #########################################
    # COMPROVAR ESPAI ABANS DEL PREPROCESSAMENT
    #########################################

    check_disk_space

    echo ""
    echo "=============================================="
    echo " PREPROCESSAT EN 80x80m DE LOT ${BATCH_ID} / ${N_BATCHES}"
    echo "=============================================="
    echo "Start index       : ${START_IDX}"
    echo "End index         : ${END_IDX}"
    echo "N fitxers LAS     : ${N_FILES}"
    echo "Output            : ${BATCH_OUT_PATH}"
    echo "=============================================="


    #########################################
    # PREPROCESSING
    #########################################
    
    PREPROCESS_START=$(date +%s)

    if [ -f "${PREPROCESS_CHECKPOINT}" ]; then

        echo ""
        echo "*** Lot ${BATCH_ID} ja s'ha processat anteriorment. Saltant funció de preprocessament.***"

    else

        echo ""
        echo "*** Iniciant preprocessament del lot ${BATCH_ID}... ***"

        mkdir -p "${BATCH_OUT_PATH}"

        "${PYTHON}" "${PREPROCESS_SCRIPT}" \
            --in_path "${IN_PATH}" \
            --out_path "${BATCH_OUT_PATH}" \
            --dataset_name "${DATASET_NAME}" \
            --n_points "${N_POINTS}" \
            --w_size "${W_SIZE}" \
            --stride "${STRIDE}" \
            --cpus "${CPUS}" \
            --max_n_pts "${MAX_N_PTS}" \
            --start_idx "${START_IDX}" \
            --end_idx "${END_IDX}"

        # This is reached only if preprocessing exits successfully.
        touch "${PREPROCESS_CHECKPOINT}"

        PREPROCESS_END=$(date +%s)

        PREPROCESS_TIME_SEC=$((PREPROCESS_END - PREPROCESS_START))

        PREPROCESS_TIME_MIN=$(awk "BEGIN {printf \"%.2f\", ${PREPROCESS_TIME_SEC}/60}")
        
        echo ""
        echo "*** Preprocessament del lot ${BATCH_ID} finalitzat. Temps: ${PREPROCESS_TIME_MIN} min ***"

    fi


    #########################################
    # INFERENCE
    #########################################
    echo ""
    echo "=============================================="
    echo " INFERÈNCIA DE CLASSES DE LOT ${BATCH_ID} / ${N_BATCHES}"
    echo "=============================================="

    INFERENCE_START=$(date +%s)


    if [ -f "${INFERENCE_CHECKPOINT}" ]; then

        echo ""
        echo "*** Lot ${BATCH_ID} ja s'ha inferit anteriorment. Saltant funció d'inferència.***"


    else

        "${PYTHON}" "${INFERENCE_SCRIPT}" \
            --in_path "${BATCH_OUT_PATH}" \
            --output_dir "${PREDICTION_PATH}/${MODEL_NAME}/batch_${BATCH_ID}"\
            --model_checkpoint "${MODEL_CHECKPOINT}" \
            --device "${DEVICE}" \
            --n_workers "${N_WORKERS}" \
            --n_sampled_p "${N_POINTS}" \
            --dataset_name "${DATASET_NAME}"

        # This is reached only if inference
        # exits successfully.
        touch "${INFERENCE_CHECKPOINT}"

        INFERENCE_END=$(date +%s)

        INFERENCE_TIME_SEC=$((INFERENCE_END - INFERENCE_START))

        INFERENCE_TIME_MIN=$(awk "BEGIN {printf \"%.2f\", ${INFERENCE_TIME_SEC}/60}")

                
        echo ""
        echo "*** Inferència del lot ${BATCH_ID} finalitzada. Temps: ${INFERENCE_TIME_MIN} min ***"


    fi

    #########################################
    # BATCH COMPLETED
    #########################################

    #########################################
    # GUARDAR TEMPS DEL LOT
    #########################################

    echo "${BATCH_ID},${N_FILES},${PREPROCESS_TIME_MIN},${INFERENCE_TIME_MIN}" >> "${TIME_LOG}"

    echo ""
    echo "=============================================="
    echo "LOT ${BATCH_ID} COMPLETAT"
    echo "=============================================="
    echo "Temps preprocessament: ${PREPROCESS_TIME_MIN} minuts"
    echo "Temps inferència:      ${INFERENCE_TIME_MIN} minuts"
    echo "Temps total:           $(awk "BEGIN {printf \"%.2f\", (${PREPROCESS_TIME_SEC}+${INFERENCE_TIME_SEC})/60}") minuts"
    echo "=============================================="

done

#############################################
# PIPELINE COMPLETED
#############################################

echo ""
echo "=============================================="
echo " INFERÈNCIA FINALITZADA"
echo "=============================================="
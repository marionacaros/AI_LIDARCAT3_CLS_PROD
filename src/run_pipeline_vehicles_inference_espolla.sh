#!/bin/bash
#
# ==============================================================================
# Autor/a:      Mariona Carós (ICGC)
# Contacte:     mariona.caros@icgc.cat
# Descripció:   Pipeline d'inferència per al model de vehicles.
# ==============================================================================
#
# DESCRIPCIÓ
# -----------
# Aquest script executa el pipeline de processament i inferència de dades LiDAR
# a partir de llistes de blocs.
#
# Cada lot correspon a un fitxer de text que conté la llista de fitxers LAS a
# processar. Les llistes es troben al directori:
#
#   doc_txt/llistes_inferencia/
#
# i segueixen la nomenclatura:
#
#   blocs_per_inferir_01.txt
#   blocs_per_inferir_02.txt
#   blocs_per_inferir_03.txt
#   ...
#
# Per a cada fitxer de text el pipeline executa:
#
#   1. PREPROCESSAMENT
#      - Llegeix la llista de fitxers LAS del lot.
#      - Divideix els fitxers en subnúvols de punts.
#      - Calcula les característiques necessàries (HAG, NDVI, etc.).
#      - Desa els fitxers preprocessats (.pt) en un directori específic del lot.
#
#   2. INFERÈNCIA
#      - Carrega els fitxers preprocessats del lot.
#      - Executa el model de segmentació.
#      - Desa els resultats en un directori específic del model i del lot.
#
# El pipeline permet reprendre l'execució després d'una interrupció gràcies als
# fitxers de checkpoint generats després de completar cada etapa.
#
# També és possible començar l'execució des d'un fitxer de text concret,
# evitant processar els lots anteriors modificant la variable START_BATCH_FILE.
#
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

# opció de començar des d'un fitxer concret (exemple: blocs_per_inferir_02.txt), Si és buit començarà pel primer.
START_BATCH_FILE="blocs_per_inferir_06.txt"

PYTHON="/home/m.caros/anaconda3/envs/zarr_new/bin/python"

PREPROCESS_SCRIPT="src/proc_vehicles.py"

INFERENCE_SCRIPT="src/infer_vehicles_vectorized.py"

IN_PATH="/mnt/lidar_BK/LAZ_L3v1_Backup"

LISTS_DIR="doc_txt/llistes_inferencia"

OUT_PATH="/mnt/QPcotLIDev01/LiDAR/DL_preproc/INFER_Lv3_25x25_s5_filtratUrba30m_f64"
# OUT_PATH="/dades/LIDAR/INFER_Lv3_25x25_s5_filtratUrba30m_f64" # NOMÉS BATCH 5 EN LOCAL -> MODIFICAR A LA RUTA CORRECTA DE PREPROCESSAT

PREDICTION_PATH="/mnt/QPcotLIDev01/LiDAR/DL_predictions/INFER_LIDARCAT/vehicles"

CHECKPOINT_DIR="src/checkpoints_pipeline"

DATASET_NAME="LIDARCAT3"
N_POINTS=4096
W_SIZE=25
STRIDE=20 # overlap 5m
CPUS=16
MAX_N_PTS=400000

MODEL_CHECKPOINT_1="src/checkpoints/best_vehicles/0702-1439all.pth"
MODEL_NAME_1="$(basename "${MODEL_CHECKPOINT_1}" .pth)"

MODEL_CHECKPOINT_2="src/checkpoints/best_vehicles/0607-0940znorm_e230.pth"
MODEL_NAME_2="$(basename "${MODEL_CHECKPOINT_2}" .pth)"

DEVICE="cuda"
N_WORKERS=8
MODEL_BATCH_SIZE=16

# Estils de text i colors per al terminal
NC='\e[0m'               # Reset (Sense color)
BOLD='\e[1m'             # Negreta
UNDERLINE='\e[4m'        # Subratllat
CYAN='\e[36m'            # Cian (Títols)
YELLOW='\e[33m'          # Groc (Dades)
RED='\e[31m'             # Vermell (Errors)


# ==============================================================================
# FITXER DE LOG DE TEMPS
# ==============================================================================

TIME_LOG="${CHECKPOINT_DIR}/pipeline_vehicles_times.csv"

# Crear el fitxer amb la capçalera si encara no existeix
if [ ! -f "${TIME_LOG}" ]; then
    echo "batch,preprocess_time_min,inference_time_min,model" > "${TIME_LOG}"
fi

# ==============================================================================
# CONTROL D'ESPAI EN DISC
# ==============================================================================

# Llindars d'espai lliure
# Mostrar avís quan quedin menys de 500 GB
WARNING_SPACE_GB=500

# Aturar el pipeline quan quedin menys de 100 GB
CRITICAL_SPACE_GB=100

check_disk_space() {

    # Obtenir l'espai lliure en GB del sistema de fitxers on es troba OUT_PATH
    AVAILABLE_GB=$(df -BG "${OUT_PATH}" | awk 'NR==2 {gsub("G","",$4); print $4}')

    echo ""
    echo -e "----------------------------------------------"
    echo -e "Comprovacio d'espai lliure al disc: ${YELLOW}${AVAILABLE_GB} GB"

    # Aturar si l'espai és críticament baix
    if [ "${AVAILABLE_GB}" -lt "${CRITICAL_SPACE_GB}" ]; then

        echo ""
        echo -e "${RED}!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
        echo "ERROR: ESPAI INSUFICIENT AL DISC"
        echo "Espai lliure: ${AVAILABLE_GB} GB"
        echo "Llindar crític: ${CRITICAL_SPACE_GB} GB"
        echo "Pipeline aturat."
        echo -e "${RED}!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!${NC}"
        echo ""

        exit 1

    # Mostrar avís si queda poc espai
    elif [ "${AVAILABLE_GB}" -lt "${WARNING_SPACE_GB}" ]; then

        echo ""
        echo -e "${YELLOW}!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!${NC}"
        echo "AVÍS: QUEDA POC ESPAI AL DISC"
        echo "Espai lliure: ${AVAILABLE_GB} GB"
        echo "Llindar d'avís: ${WARNING_SPACE_GB} GB"
        echo -e "${YELLOW}!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!${NC}"
        echo ""

    else

        echo -e "${YELLOW}Espai disponible suficient.${NC}"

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

mapfile -t BATCH_FILES < <(find "${LISTS_DIR}" -maxdepth 1 -name "*.txt" | sort)

N_BATCHES=${#BATCH_FILES[@]} 


# --- 1. CAPÇALERA D'INICI ---
echo -e "\n${CYAN}**********************************************************************${NC}"
echo -e "${BOLD}  INICIANT INFERÈNCIA DEL MODEL DE VEHICLES${NC}"
echo -e "${CYAN}**********************************************************************${NC}"
sleep 1

# --- 2. INFORMACIÓ DE L'AUTOR/A ---
echo -e "\n${CYAN}Script desenvolupat per : Mariona Carós"
echo -e "Per reportar errors     : ${UNDERLINE}mariona.caros@icgc.cat"
echo -e "${CYAN}----------------------------------------------------------------------${NC}"

# --- 3. VARIABLES D'ENTORN ---
echo ""
echo -e "${BOLD}Configuració de l'entorn:${NC}"

echo -e "  Directori d'entrada  : ${YELLOW}${IN_PATH}${NC}"
echo -e "  Directori de proc.   : ${YELLOW}${OUT_PATH}${NC}"
echo -e "  Directori de prediccions  : ${YELLOW}${PREDICTION_PATH}${NC}"
echo -e "  Nombre de lots       : ${YELLOW}${N_BATCHES:-[No definit]}${NC}"
echo -e "  Model 01             : ${YELLOW}${MODEL_NAME_1:-[No definit]}${NC}"
echo -e "  Model 02             : ${YELLOW}${MODEL_NAME_2:-[No definit]}${NC}"
echo -e "  Num. CPUS            : ${YELLOW}${CPUS}${NC}"
echo -e "  Num. workers         : ${YELLOW}${N_WORKERS}${NC}"
echo -e "  Batch size           : ${YELLOW}${MODEL_BATCH_SIZE}${NC}"

#############################################
# MAIN PIPELINE
#############################################

# començar des del primer lot per defecte
START_INDEX=0

if [ -n "${START_BATCH_FILE}" ]; then

    FOUND=false

    for i in "${!BATCH_FILES[@]}"; do

        if [ "$(basename "${BATCH_FILES[$i]}")" = "${START_BATCH_FILE}" ]; then
            START_INDEX=$i
            FOUND=true
            break
        fi

    done

    if [ "$FOUND" = false ]; then
        echo -e "${RED}ERROR: No s'ha trobat ${START_BATCH_FILE}"
        exit 1
    fi

fi

for ((i=START_INDEX; i<N_BATCHES; i++)); do

    FILE_LIST="${BATCH_FILES[$i]}"

    BATCH_ID=$((i+1))
    BATCH_OUT_PATH="${OUT_PATH}/batch_${BATCH_ID}"

    PREPROCESS_TIME_SEC=0
    PREPROCESS_TIME_MIN="0.00"
    INFERENCE_TIME_SEC=0
    INFERENCE_TIME_MIN="0.00"

    PREPROCESS_CHECKPOINT="${CHECKPOINT_DIR}/batch_${BATCH_ID}_vehicles_preprocess.done"

    INFERENCE_CHECKPOINT_1="${CHECKPOINT_DIR}/batch_${BATCH_ID}_vehicles_inference_1.done"
    INFERENCE_CHECKPOINT_2="${CHECKPOINT_DIR}/batch_${BATCH_ID}_vehicles_inference_2.done"

    TILE_INDEX=0

    # Comprovar si el lot marcat és el que s'està processant i establir l'índex de tile corresponent
    # if [ "${BATCH_ID}" -eq 3 ]; then
    #     TILE_INDEX=1854
    # else
    #     TILE_INDEX=0
    # fi


    #########################################
    # COMPROVAR ESPAI ABANS DEL PREPROCESSAMENT
    #########################################

    check_disk_space

    echo ""
    echo -e "${CYAN}==============================================${NC}"
    echo -e " PREPROCESSAT EN 25x25m DE LOT ${BATCH_ID} / ${N_BATCHES}${NC}"
    echo -e "${CYAN}==============================================${NC}"
    echo -e " Fitxer de blocs   : $(basename "${FILE_LIST}")"
    echo -e " Output            : ${BATCH_OUT_PATH}"
    echo ""

    #########################################
    # PREPROCESSING
    #########################################
    
    PREPROCESS_START=$(date +%s)

    if [ -f "${PREPROCESS_CHECKPOINT}" ]; then

        echo  -e "${YELLOW}*** Lot ${BATCH_ID} ja s'ha processat anteriorment. Saltant funció de preprocessament.***${NC}"

    # else

    #     mkdir -p "${BATCH_OUT_PATH}"

    #     "${PYTHON}" "${PREPROCESS_SCRIPT}" \
    #         --in_path "${IN_PATH}" \
    #         --out_path "${BATCH_OUT_PATH}" \
    #         --dataset_name "${DATASET_NAME}" \
    #         --w_size "${W_SIZE}" \
    #         --stride "${STRIDE}" \
    #         --cpus "${CPUS}" \
    #         --file_list "${FILE_LIST}" \
    #         --store_double

    #     # This is reached only if preprocessing exits successfully.
    #     touch "${PREPROCESS_CHECKPOINT}"

    #     PREPROCESS_END=$(date +%s)
    #     PREPROCESS_TIME_SEC=$((PREPROCESS_END - PREPROCESS_START))
    #     PREPROCESS_TIME_MIN=$(awk "BEGIN {printf \"%.2f\", ${PREPROCESS_TIME_SEC}/60}")
        
    #     echo ""
    #     echo  -e "${YELLOW}*** Preprocessament del lot ${BATCH_ID} finalitzat. Temps: ${PREPROCESS_TIME_MIN} min ***"

    fi

    #########################################
    # INFERENCE
    #########################################
    echo -e "${CYAN}\n==============================================${NC}"
    echo -e " INFERÈNCIA DE CLASSES DE LOT ${BATCH_ID} / ${N_BATCHES}${NC}"
    echo -e "${CYAN}==============================================${NC}"

    INFERENCE_START=$(date +%s)

    if [ -f "${INFERENCE_CHECKPOINT_1}" ]; then

        echo ""
        echo -e "${YELLOW}*** Lot ${BATCH_ID} ja s'ha inferit anteriorment. Saltant funció d'inferència model 01 ${MODEL_NAME_1}.***${NC}"

        echo ""
    
    else

        "${PYTHON}" "${INFERENCE_SCRIPT}" \
            --in_path "${BATCH_OUT_PATH}" \
            --output_dir "${PREDICTION_PATH}/${MODEL_NAME_1}/batch_${BATCH_ID}"\
            --model_checkpoint "${MODEL_CHECKPOINT_1}" \
            --device "${DEVICE}" \
            --n_workers "${N_WORKERS}" \
            --n_sampled_p "${N_POINTS}" \
            --dataset_name "${DATASET_NAME}" \
            --batch_size "${MODEL_BATCH_SIZE}"\
            --start_tile_index "${TILE_INDEX}" \

        touch "${INFERENCE_CHECKPOINT_1}"

        INFERENCE_END=$(date +%s)
        INFERENCE_TIME_SEC=$((INFERENCE_END - INFERENCE_START))
        INFERENCE_TIME_MIN=$(awk "BEGIN {printf \"%.2f\", ${INFERENCE_TIME_SEC}/60}")
                
        echo ""
        echo -e "${YELLOW}*** Inferència model 01 ${MODEL_NAME_1} del lot ${BATCH_ID} finalitzada. Temps: ${INFERENCE_TIME_MIN} min ***${NC}"
        
        # GUARDAR TEMPS DEL LOT
        echo "${BATCH_ID},${PREPROCESS_TIME_MIN},${INFERENCE_TIME_MIN},${MODEL_NAME_1}" >> "${TIME_LOG}"
    fi

    ################################ INFERÈNCIA AMB MODEL 02 #################################################

    if [ -f "${INFERENCE_CHECKPOINT_2}" ]; then

        echo ""
        echo -e "${YELLOW}*** Lot ${BATCH_ID} ja s'ha inferit anteriorment. Saltant funció d'inferència model 02 ${MODEL_NAME_2}.***${NC}"
    else

        INFERENCE_START=$(date +%s)

        "${PYTHON}" "${INFERENCE_SCRIPT}" \
            --in_path "${BATCH_OUT_PATH}" \
            --output_dir "${PREDICTION_PATH}/${MODEL_NAME_2}/batch_${BATCH_ID}"\
            --model_checkpoint "${MODEL_CHECKPOINT_2}" \
            --device "${DEVICE}" \
            --n_workers "${N_WORKERS}" \
            --n_sampled_p "${N_POINTS}" \
            --dataset_name "${DATASET_NAME}" \
            --batch_size "${MODEL_BATCH_SIZE}"\
            --start_tile_index "${TILE_INDEX}" \

        touch "${INFERENCE_CHECKPOINT_2}"

        INFERENCE_END=$(date +%s)
        INFERENCE_TIME_SEC=$((INFERENCE_END - INFERENCE_START))
        INFERENCE_TIME_MIN=$(awk "BEGIN {printf \"%.2f\", ${INFERENCE_TIME_SEC}/60}")
                
        echo ""
        echo  -e "${YELLOW}*** Inferència model 02 ${MODEL_NAME_2} del lot ${BATCH_ID} finalitzada. Temps model 02: ${INFERENCE_TIME_MIN} min ***${NC}"
        
        # GUARDAR TEMPS DEL LOT
        echo  "${BATCH_ID},${PREPROCESS_TIME_MIN},${INFERENCE_TIME_MIN},${MODEL_NAME_2}" >> "${TIME_LOG}"
    fi

    #########################################
    # LOT CLASSIFICAT
    #########################################

    echo ""
    echo "=============================================="
    echo "LOT ${BATCH_ID} COMPLETAT"
    echo "=============================================="
    echo "Temps preprocessament: ${PREPROCESS_TIME_MIN} minuts"
    echo "Temps inferència:      ${INFERENCE_TIME_MIN} minuts"
    echo "Temps total:           $(awk "BEGIN {printf \"%.2f\", (${PREPROCESS_TIME_SEC}+${INFERENCE_TIME_SEC})/60}") minuts"
    echo "=============================================="

    # Comprovar break per processar només un lot
    # echo -e "${YELLOW}*** Break FI LOT ${BATCH_ID} ***${NC}"
    # break  # Si vols processar només un lot, descomenta aquesta línia per sortir del bucle després del primer lot.

done

#############################################
# PIPELINE COMPLETED
#############################################

echo ""
echo "=============================================="
echo " INFERÈNCIA FINALITZADA "
echo "=============================================="

#!/bin/bash
# ==============================================================================
# Autor/a:      Mariona Carós (ICGC)
# Contacte:     mariona.caros@icgc.cat
# Descripció:   Pipeline d'inferència per al model de torres, línies i molins.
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
# evitant processar els lots anteriors (variable START_BATCH_FILE), i
# reprendre la inferència d'un lot a partir d'un bloc concret (variable
# TILE_INDEX, dins del bucle principal).
#
# El número de lot (BATCH_ID) és la posició del fitxer de text dins de la
# llista ordenada alfabèticament (el primer fitxer és el lot 1), no el número
# que apareix al nom del fitxer. Afegir o esborrar llistes canvia la
# numeració dels lots i, per tant, la correspondència amb els checkpoints.
#
#
# CHECKPOINTING / PUNTS DE CONTROL
# ---------------------------------
# El pipeline utilitza fitxers de checkpoint per permetre reprendre
# l'execució després d'una interrupció o d'un error.
#
# Es creen dos checkpoints per a cada lot:
#
#   batch_X_towers_preprocess.done
#       Indica que el preprocessament del lot X s'ha completat correctament.
#
#   batch_X_towers_inference.done
#       Indica que la inferència del lot X s'ha completat correctament.
#
# Els checkpoints es desen a CHECKPOINT_DIR i només es creen quan el script
# de Python corresponent finalitza correctament. Les etapes que ja tenen
# checkpoint se salten; per repetir-ne una cal esborrar el fitxer .done.
#
# El temps de cada lot es registra a CHECKPOINT_DIR/pipeline_towers_times.csv.
#
#
# ESTRUCTURA DELS DIRECTORIS
# ---------------------------
# Núvols de punts preprocessats:
#
#   OUT_PATH/
#       INFER_Lv3_80x80_s14_p8k_f64-batch_1/
#           *.pt
#       INFER_Lv3_80x80_s14_p8k_f64-batch_2/
#           *.pt
#       ...
#       INFER_Lv3_80x80_s14_p8k_f64-batch_N/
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
#           batch_N/
#               *.las
#               results_counts_*.csv
#
# Només es genera un fitxer .las per als blocs on s'han detectat objectes.
# Si el fitxer results_counts_*.csv ja existeix, se'n crea una versió nova
# (_v2, _v3, ...) en lloc de sobreescriure'l.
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
START_BATCH_FILE=""

PYTHON="/home/m.caros/anaconda3/envs/prod_pytorch10/bin/python" # Torregrossa
# PYTHON="/home/m.caros/anaconda3/envs/zarr_new/bin/python" # Espolla

PREPROCESS_SCRIPT="src/proc_towers_no_ground.py"

INFERENCE_SCRIPT="src/infer_towers_votes_vectorized.py"

IN_PATH="/mnt/lidar_BK/LAZ_L3v1_Backup"

LISTS_DIR="/home/m.caros/work/AI_LIDARCAT3_CLS_PROD/doc_txt/llistes_inferencia"

# OUT_PATH="/mnt/QPcotLIDev01/LiDAR/DL_preproc/INFER_Lv3_80x80_s14_p8k_f64"
OUT_PATH="/mnt/OBLIQUA02_F_LIDAR/LIDAR_IA/INFER_Lv3_80x80_s14_p8k_f64" # batch 12 and 13 here

PREDICTION_PATH="/mnt/QPcotLIDev01/LiDAR/DL_predictions/INFER_LIDARCAT/torres_linies_molins"

CHECKPOINT_DIR="src/checkpoints_pipeline"

DATASET_NAME="LIDARCAT3"
N_POINTS=8000
W_SIZE=80
STRIDE=65.714
CPUS=10
MAX_N_PTS=400000

MODEL_CHECKPOINT="src/checkpoints/best_towers/0716-0955_tow_e297_iou76.pth"
MODEL_NAME="$(basename "${MODEL_CHECKPOINT}" .pth)"
DEVICE="cuda"
N_WORKERS=2

# Estils de text i colors per al terminal
NC='\e[0m'               # Reset (Sense color)
BOLD='\e[1m'             # Negreta
UNDERLINE='\e[4m'        # Subratllat
CYAN='\e[36m'            # Cian (Títols)
YELLOW='\e[33m'          # Groc (Dades)
RED='\e[31m'             # Vermell (Errors)
GREEN='\e[32m'           # Verd (Missatges d'èxit)


# ==============================================================================
# FITXER DE LOG DE TEMPS
# ==============================================================================

TIME_LOG="${CHECKPOINT_DIR}/pipeline_towers_times.csv"

# Crear el fitxer amb la capçalera si encara no existeix
if [ ! -f "${TIME_LOG}" ]; then
    echo "batch,preprocess_time_min,inference_time_min" > "${TIME_LOG}"
fi

# ==============================================================================
# CONTROL DE ESPAI EN DISC
# ==============================================================================

# Llindars d'espai lliure
# Mostrar avís quan quedin menys de 500 GB
WARNING_SPACE_GB=500

# Aturar el pipeline quan quedin menys de 200 GB
CRITICAL_SPACE_GB=200

check_disk_space() {

    # Obtenir l'espai lliure en GB del sistema de fitxers
    # on es troba OUT_PATH
    AVAILABLE_GB=$(df -BG "${OUT_PATH}" | awk 'NR==2 {gsub("G","",$4); print $4}')

    echo ""
    echo "----------------------------------------------"
    echo -e "Comprovacio d'espai lliure al disc: ${YELLOW}${AVAILABLE_GB} GB"

     # Aturar si l'espai és críticament baix
    if [ "${AVAILABLE_GB}" -lt "${CRITICAL_SPACE_GB}" ]; then

        echo ""
        echo -e "${RED}!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!${NC}"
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
echo " INICIANT INFERÈNCIA DEL MODEL DE TORRES, LÍNIES I MOLINS"
echo -e "${CYAN}**********************************************************************${NC}"
sleep 1

# --- 2. INFORMACIÓ DE L'AUTOR/A ---
echo -e "\n${CYAN}Script desenvolupat per Mariona Carós (Juliol 2026)${NC}"
echo -e "${CYAN}----------------------------------------------------------------------${NC}"

# --- 3. VARIABLES D'ENTORN ---
echo ""
echo -e "${BOLD}Configuració de l'entorn:${NC}"

echo -e " Directori d'entrada   : ${YELLOW}${IN_PATH}${NC}"
echo -e " Nombre de lots        : ${YELLOW}${N_BATCHES}${NC}"
echo -e " Model                 : ${YELLOW}${MODEL_NAME}${NC}"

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
        echo "ERROR: No s'ha trobat ${START_BATCH_FILE}"
        exit 1
    fi

fi

for ((i=START_INDEX; i<N_BATCHES; i++)); do

    FILE_LIST="${BATCH_FILES[$i]}"

    BATCH_ID=$((i+1))
    BATCH_OUT_PATH="${OUT_PATH}/INFER_Lv3_80x80_s14_p8k_f64-batch_${BATCH_ID}"

    PREPROCESS_TIME_SEC=0
    PREPROCESS_TIME_MIN="0.00"
    INFERENCE_TIME_SEC=0
    INFERENCE_TIME_MIN="0.00"

    PREPROCESS_CHECKPOINT="${CHECKPOINT_DIR}/batch_${BATCH_ID}_towers_preprocess.done"
    INFERENCE_CHECKPOINT="${CHECKPOINT_DIR}/batch_${BATCH_ID}_towers_inference.done"

    # Índex del primer bloc (tile) del lot a partir del qual s'executa la
    # inferència. Per defecte (0) s'infereixen tots els blocs del lot.
    TILE_INDEX=0

    # REPRENDRE LA INFERÈNCIA DES D'UN BLOC CONCRET (opcional)
    # Si la inferència d'un lot s'ha interromput a mitges, descomenteu el bloc
    # següent per no tornar a inferir els blocs que ja estan fets:
    #   - Substituïu 11 pel número del lot (BATCH_ID) que cal reprendre.
    #   - Substituïu 2159 per l'índex del bloc des del qual cal continuar.
    # Els blocs del lot s'ordenen alfabèticament i TILE_INDEX es passa a
    # l'script d'inferència com a --start_tile_index. Durant la inferència es
    # mostra "<bloc> i/n_tiles" per a cada bloc amb deteccions; l'índex i es
    # compta des del TILE_INDEX inicial, per tant el nou valor és el TILE_INDEX
    # anterior + l'índex i de l'últim bloc mostrat.
    # La resta de lots continuen començant pel primer bloc (TILE_INDEX=0).
    # Un cop acabat el lot, torneu a comentar el bloc.
    #
    # if [ "${BATCH_ID}" -eq 11 ]; then
    #     TILE_INDEX=2159
    # else
    #     TILE_INDEX=0
    # fi

    #########################################
    # COMPROVAR ESPAI ABANS DEL PREPROCESSAMENT
    #########################################

    check_disk_space

    echo ""
    echo -e "${CYAN}==============================================${NC}"
    echo -e " PREPROCESSAT EN 80x80m DE LOT ${BATCH_ID} / ${N_BATCHES}${NC}"
    echo -e "${CYAN}==============================================${NC}"
    echo -e "Fitxer de blocs   : $(basename "${FILE_LIST}")"
    echo -e "Output            : ${BATCH_OUT_PATH}"
    echo ""

    #########################################
    # PREPROCESSING
    #########################################
    
    PREPROCESS_START=$(date +%s)

    if [ -f "${PREPROCESS_CHECKPOINT}" ]; then

        echo -e "${YELLOW}*** Lot ${BATCH_ID} ja s'ha processat anteriorment. Saltant funció de preprocessament.***${NC}"

    else

        # Ensure a stale success marker cannot survive a failed preprocessing run.
        rm -f "${PREPROCESS_CHECKPOINT}"

        mkdir -p "${BATCH_OUT_PATH}"

        if "${PYTHON}" "${PREPROCESS_SCRIPT}" \
            --in_path "${IN_PATH}" \
            --out_path "${BATCH_OUT_PATH}" \
            --dataset_name "${DATASET_NAME}" \
            --n_points "${N_POINTS}" \
            --w_size "${W_SIZE}" \
            --stride "${STRIDE}" \
            --cpus "${CPUS}" \
            --max_n_pts "${MAX_N_PTS}" \
            --file_list "${FILE_LIST}" \
            --store_double; then

            touch "${PREPROCESS_CHECKPOINT}"

            PREPROCESS_END=$(date +%s)
            PREPROCESS_TIME_SEC=$((PREPROCESS_END - PREPROCESS_START))
            PREPROCESS_TIME_MIN=$(awk "BEGIN {printf \"%.2f\", ${PREPROCESS_TIME_SEC}/60}")
            
            echo ""
            echo -e "${GREEN}*** Preprocessament del lot ${BATCH_ID} finalitzat. Temps: ${PREPROCESS_TIME_MIN} min ***${NC}"

        else
            echo -e "${RED}*** Error de preprocessament del lot ${BATCH_ID}. El checkpoint no s'ha creat. ***${NC}"
            exit 1
        fi

    fi

    #########################################
    # INFERENCE
    #########################################
    echo ""
    echo -e "${CYAN}==============================================${NC}"
    echo " INFERÈNCIA DE CLASSES DE LOT ${BATCH_ID} / ${N_BATCHES}"
    echo -e "${CYAN}==============================================${NC}"

    INFERENCE_START=$(date +%s)

    if [ -f "${INFERENCE_CHECKPOINT}" ]; then

        echo -e "${YELLOW}*** Lot ${BATCH_ID} ja s'ha inferit anteriorment. Saltant funció d'inferència.***${NC}"

    else

        if "${PYTHON}" "${INFERENCE_SCRIPT}" \
            --in_path "${BATCH_OUT_PATH}" \
            --output_dir "${PREDICTION_PATH}/${MODEL_NAME}/batch_${BATCH_ID}" \
            --model_checkpoint "${MODEL_CHECKPOINT}" \
            --device "${DEVICE}" \
            --n_workers "${N_WORKERS}" \
            --n_sampled_p "${N_POINTS}" \
            --dataset_name "${DATASET_NAME}" \
            --start_tile_index "${TILE_INDEX}"; then

            touch "${INFERENCE_CHECKPOINT}"

            INFERENCE_END=$(date +%s)
            INFERENCE_TIME_SEC=$((INFERENCE_END - INFERENCE_START))
            INFERENCE_TIME_MIN=$(awk "BEGIN {printf \"%.2f\", ${INFERENCE_TIME_SEC}/60}")

            echo ""
            echo -e "${GREEN}*** Inferència del lot ${BATCH_ID} finalitzada. Temps: ${INFERENCE_TIME_MIN} min ***${NC}"

        else
            echo -e "${RED}*** Inferència del lot ${BATCH_ID} fallida. El checkpoint no s'ha creat. ***${NC}"
            exit 1
        fi

    fi

    #########################################
    # BATCH COMPLETED
    #########################################

    #########################################
    # GUARDAR TEMPS DEL LOT
    #########################################

    echo "${BATCH_ID},${PREPROCESS_TIME_MIN},${INFERENCE_TIME_MIN}" >> "${TIME_LOG}"

    echo ""
    echo -e "${GREEN}==============================================${NC}"
    echo -e "${GREEN}LOT ${BATCH_ID} COMPLETAT${NC}"
    echo -e "${GREEN}==============================================${NC}"
    echo "Temps preprocessament: ${PREPROCESS_TIME_MIN} minuts"
    echo "Temps inferència:      ${INFERENCE_TIME_MIN} minuts"
    echo "Temps total:           $(awk "BEGIN {printf \"%.2f\", (${PREPROCESS_TIME_SEC}+${INFERENCE_TIME_SEC})/60}") minuts"
    echo -e "${GREEN}==============================================${NC}"

done

#############################################
# PIPELINE COMPLETED
#############################################

echo ""
echo "=============================================="
echo " INFERÈNCIA FINALITZADA"
echo "=============================================="
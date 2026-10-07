
WEIGHING_METHOD = 'custom'
N_CLASSES = 5
N_FEATURES = 5
N_FEATURES_TOWERS = 3
COLOR_DROPOUT = 0.2
HAG_LOG_ALPHA = 20

"""     VEHICLES Segmentation labels:
        0  Terreny
        1  Vehicles
        2  Edificis_damunt
        3  Façanes
        4  Altres
      
"""

# --- test settings towers segmentation ---
N_SAMPLES = 32 # KNN samplings of a point cloud
VOTES = 5

MAX_ID = 500_000_000
MIN_PTS_STORE = 50
MIN_PTS_TOWER = 50
MIN_PTS_LINE = 25
MIN_PTS_WINDTURBINE=500
MIN_UNCERTAIN_PTS = 10
MAX_DENSE_PC_POINTS = 512_000 # 64 samplings x 8000 pts = max batch size in one forward pass

# --- test settings vehicles segmentation ---
MIN_PTS_VEHICLE = 20



# -------------------------------------------------- DALES --------------------------------------------------
SAMPLES_X_CLASS_DALES = [
    186 * 10 ** 6,  #  other
    178 * 10 ** 6,  #  ground
    0.28 * 10 ** 6, #  poles
    0.8 * 10 ** 6,  #  power lines
]

SAMPLES_X_CLASS_DALES_ALL = [
    178 * 10 ** 6,  #  ground
    1 * 10 ** 6,  #  poles
    1 * 10 ** 6, #  power lines
    121 * 10 ** 6,  #  vegetation
    58 * 10 ** 6,    #  buildings
    1 * 10 ** 6,    # cars and trucks
]

# SAMPLES_X_CLASS_DALES = [
#     178 * 10 ** 6,  #  ground
#     0.8 * 10 ** 6,  #  power lines
#     0.28 * 10 ** 6, #  poles
#     121 * 10 ** 6,  #  vegetation
#     2 * 10 ** 6,    #  fences
#     57 * 10 ** 6,   #  buildings
#     6 * 10 ** 6,    # cars
# ]
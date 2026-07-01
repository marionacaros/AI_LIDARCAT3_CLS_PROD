import os
import concurrent.futures

# Ruta al directori de Qumulo (ajustar si cal)
DATA_DIR = "/mnt/QPcotLIDev01/LiDAR/DL_preproc/towers_LIDARCAT3-edicioTorres_80x80_s10_p8k_f32/"
# Nombre de processos concurrents (pujar si no falla per forçar l'estrès)
NUM_WORKERS = 32 

def read_file(filepath):
    try:
        # Obrim el fitxer i en llegim un fragment per forçar trànsit de xarxa
        with open(filepath, 'rb') as f:
            data = f.read(2048) 
        return True
    except Exception as e:
        return f"Error obrint {filepath}: {e}"

def stress_test_qumulo():
    print(f"Llegint llista de fitxers de {DATA_DIR}...")
    try:
        files = [os.path.join(DATA_DIR, f) for f in os.listdir(DATA_DIR) if f.endswith('.pt')]
    except Exception as e:
        print(f"Error accedint al directori inicial: {e}")
        return

    print(f"Iniciant test d'estrès concurrent amb {len(files)} fitxers i {NUM_WORKERS} workers...")
    
    # Execució en paral·lel per saturar el mount
    with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        results = list(executor.map(read_file, files))
    
    errors = [r for r in results if r is not True]
    
    if errors:
        print(f"\nFATAL: S'han trobat {len(errors)} errors de connexió.")
        for err in errors[:5]: # Mostrem només els primers per no saturar la pantalla
            print(err)
    else:
        print("\nTest finalitzat sense errors. Si us plau, incrementeu NUM_WORKERS per forçar la caiguda.")

if __name__ == '__main__':
    stress_test_qumulo()
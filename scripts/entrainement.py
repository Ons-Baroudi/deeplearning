import time
from datetime import datetime

from pathlib import Path
from ultralytics import YOLO

RACINE = Path(__file__).resolve().parent.parent       # dossier deeplearning
DATA = RACINE / "data.yaml"
EPOCHS = 10

def main():
    model = YOLO("yolov8n.pt")             # petit modèle pré-entraîné (téléchargé au 1er lancement)

    debut = datetime.now()
    print(f"=== Début de l'entraînement : {debut:%d/%m/%Y %H:%M:%S} ===", flush=True)
    t0 = time.perf_counter()
    
    model.train(
        data=str(DATA),
        epochs=EPOCHS,                         # 1 pour tester, 50 ensuite
        imgsz=320,
        batch=8,
        classes=[5],
        project=str(RACINE / "runs"),
        name="finetuning_mug",
    )

    duree = time.perf_counter() - t0
    heures, reste = divmod(int(duree), 3600)
    minutes, secondes = divmod(reste, 60)
    message = (f"Début : {debut:%d/%m/%Y %H:%M:%S} | epochs : {EPOCHS} | "
               f"durée : {heures} h {minutes} min {secondes} s")

    print("=== Entraînement terminé ===")
    print(message)

    # on ajoute une ligne à chaque entraînement, sans effacer les précédentes
    with open(RACINE / "temps_entrainement.txt", "a", encoding="utf-8") as f:
        f.write(message + "\n")

if __name__ == "__main__":                # nécessaire sous Windows
    main()
from pathlib import Path
from ultralytics import YOLO

RACINE = Path(__file__).resolve().parent.parent       # dossier deeplearning
DATA = RACINE / "env_yolo" / "data.yaml"

def main():
    model = YOLO("yolo11n.pt")            # petit modèle pré-entraîné (téléchargé au 1er lancement)
    model.train(
        data=str(DATA),
        epochs=1,                         # 1 pour tester, 50 ensuite
        imgsz=640,
        batch=8,
        project=str(RACINE / "runs"),
        name="mug",
    )

if __name__ == "__main__":                # nécessaire sous Windows
    main()
from pathlib import Path
import cv2
from ultralytics import YOLO

RACINE = Path(__file__).resolve().parent.parent
ENTRAINEMENT = "finetuning_mug"     # ou "from_scratch_mug" pour comparer
MODELE = RACINE / "runs" / ENTRAINEMENT / "weights" / "best.pt"
SOURCE = 0          # 0 = webcam ; ou str(RACINE / "ma_video.mp4")
SEUIL = 0.25        # confiance minimale

def main():
    if not MODELE.exists():
        raise SystemExit(f"Modèle introuvable : {MODELE}\nDécompresse resultats.zip dans le dossier deeplearning.")
    model = YOLO(str(MODELE))
    cap = cv2.VideoCapture(SOURCE)
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir la source : {SOURCE}")

    cv2.namedWindow("Detection", cv2.WINDOW_NORMAL)
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        resultat = model.predict(frame, conf=SEUIL, verbose=False)[0]
        image = resultat.plot()          # boîtes, classes et scores
        cv2.imshow("Detection", image)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
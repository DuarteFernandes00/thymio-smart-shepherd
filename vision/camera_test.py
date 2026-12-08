import cv2
from config import CAMERA_URL

cap = cv2.VideoCapture(CAMERA_URL)

# Fail fast if the configured camera stream cannot be opened.
if not cap.isOpened():
    print(f"Erro ao abrir a câmara em {CAMERA_URL}")
    exit(1)

print("Câmara ligada. Carrega em 'q' para sair.")

while True:
    ok, frame = cap.read()
    if not ok:
        print("Perdeu-se o sinal da câmara.")
        break

    cv2.imshow("Arena - DroidCam", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
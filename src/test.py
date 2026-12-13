import cv2
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "image.jpg"

img = cv2.imread(path)
if img is None:
    sys.exit(f"could not read {path}")

scale = 4
img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

cv2.imshow("preview", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
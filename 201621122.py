import cv2
import torch
import numpy as np
import torchvision
from torchvision.transforms import functional as F
import time
from math import atan2, cos, sin, sqrt, pi

# Load COCO class labels
COCO_INSTANCE_CATEGORY_NAMES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack', 'umbrella', 'N/A',
    'N/A', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'N/A', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
    'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog',
    'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'N/A',
    'dining table', 'N/A', 'N/A', 'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote',
    'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'N/A', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
    'hair drier', 'toothbrush'
]

# Setup CUDA if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load pre-trained Mask R-CNN
model = torchvision.models.detection.maskrcnn_resnet50_fpn(pretrained=True)
model.to(device)
model.eval()

# Draw principal axis
def draw_axis(img, p, q, color, scale):
    angle = atan2(p[1] - q[1], p[0] - q[0])
    hypotenuse = sqrt((p[1] - q[1])**2 + (p[0] - q[0])**2)
    q = (int(p[0] - scale * hypotenuse * cos(angle)),
         int(p[1] - scale * hypotenuse * sin(angle)))
    cv2.line(img, (int(p[0]), int(p[1])), q, color, 2, cv2.LINE_AA)

    # create arrow hooks
    for a in [pi / 4, -pi / 4]:
        hook = (int(q[0] + 9 * cos(angle + a)), int(q[1] + 9 * sin(angle + a)))
        cv2.line(img, hook, q, color, 2, cv2.LINE_AA)

def get_orientation(mask, img):
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    for c in contours:
        if cv2.contourArea(c) < 100:
            continue
        data_pts = np.array(c).reshape(-1, 2).astype(np.float64)
        mean, eigenvectors, eigenvalues = cv2.PCACompute2(data_pts, mean=None)
        cntr = tuple(np.round(mean[0]).astype(int))

        cv2.circle(img, cntr, 3, (255, 0, 255), 2)
        p1 = (cntr[0] + 0.02 * eigenvectors[0, 0] * eigenvalues[0, 0],
              cntr[1] + 0.02 * eigenvectors[0, 1] * eigenvalues[0, 0])
        p2 = (cntr[0] - 0.02 * eigenvectors[1, 0] * eigenvalues[1, 0],
              cntr[1] - 0.02 * eigenvectors[1, 1] * eigenvalues[1, 0])
        draw_axis(img, cntr, p1, (0, 255, 0), 1)
        draw_axis(img, cntr, p2, (255, 255, 0), 1)

# Start webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

frame_count = 0
start_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_tensor = F.to_tensor(frame_rgb).unsqueeze(0).to(device)

    frame_count += 1
    elapsed_time = time.time() - start_time
    fps = frame_count / elapsed_time

    with torch.no_grad():
        predictions = model(img_tensor)

    pred = predictions[0]
    for i in range(len(pred['boxes'])):
        score = pred['scores'][i].item()
        if score < 0.5:
            continue

        box = pred['boxes'][i].detach().cpu().numpy().astype(int)
        class_id = int(pred['labels'][i])
        label = COCO_INSTANCE_CATEGORY_NAMES[class_id]
        conf_text = f"{label}: {score:.2f}"

        mask = pred['masks'][i, 0].mul(255).byte().cpu().numpy()
        mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
        _, mask_bin = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

        # Draw bounding box and label
        cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
        cv2.putText(frame, conf_text, (box[0], box[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # Overlay mask
        colored_mask = np.zeros_like(frame)
        colored_mask[:, :, 1] = mask_bin  # green channel
        frame = cv2.addWeighted(frame, 1.0, colored_mask, 0.5, 0)

        # Calculate principal axes
        get_orientation(mask_bin, frame)

    cv2.putText(frame, f"FPS: {fps:.2f}", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    cv2.imshow("Mask R-CNN with PCA", frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

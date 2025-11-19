import cv2
import os
import json
import sqlite3
from datetime import datetime
from ultralytics import YOLO

# =========================
# CONFIG & SETUP
# =========================

LOG_DIR = "logs"
SNAPSHOT_DIR = "outputs/snapshots"
CONFIG_DIR = "config"
ZONES_PATH = os.path.join(CONFIG_DIR, "zones.json")
MODEL_PATH = "yolov8n.pt"  # replace with your custom weights later if needed

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(SNAPSHOT_DIR, exist_ok=True)
os.makedirs(CONFIG_DIR, exist_ok=True)


def load_model(model_path: str, target_class_name: str = "dog"):
    """Load YOLO model and get target class id."""
    model = YOLO(model_path)

    class_id = None
    for idx, name in model.names.items():
        if name == target_class_name:
            class_id = idx
            break

    if class_id is None:
        raise ValueError(
            f"'{target_class_name}' class not found in model.names. "
            f"Available classes: {model.names}"
        )

    print(f"[INFO] Using model '{model_path}' with {target_class_name} class id = {class_id}")
    return model, class_id


def init_db(db_path: str):
    conn = sqlite3.connect(db_path, check_same_thread=False)
    c = conn.cursor()
    c.execute(
        """CREATE TABLE IF NOT EXISTS logs (
            timestamp TEXT,
            zone TEXT,
            speed REAL,
            snapshot_path TEXT
        )"""
    )
    conn.commit()
    return conn, c


def create_default_zones(frame_width: int, frame_height: int):
    """
    Create 3 horizontal bands:
    - Top: Safe
    - Middle: Warning
    - Bottom: Restricted (closest area, most important)
    """
    h = frame_height
    w = frame_width

    band_h = h // 3

    zones = [
        {
            "name": "Safe",
            "coords": [0, 0, w, band_h],
            "color": [0, 255, 0],  # green
        },
        {
            "name": "Warning",
            "coords": [0, band_h, w, 2 * band_h],
            "color": [0, 255, 255],  # yellow
        },
        {
            "name": "Restricted",
            "coords": [0, 2 * band_h, w, h],
            "color": [0, 0, 255],  # red
        },
    ]
    return zones


def load_or_create_zones(zones_path: str, frame_width: int, frame_height: int):
    if os.path.exists(zones_path):
        with open(zones_path, "r") as f:
            zones = json.load(f)
        print(f"[INFO] Loaded zones from {zones_path}")
    else:
        zones = create_default_zones(frame_width, frame_height)
        with open(zones_path, "w") as f:
            json.dump(zones, f, indent=4)
        print(f"[INFO] Created default zones at {zones_path}")
    return zones


def main():
    # -------------------------
    # 1) Video capture
    # -------------------------
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Could not read from camera.")
        cap.release()
        return

    frame_height, frame_width = frame.shape[:2]
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    # -------------------------
    # 2) Load model & zones & DB
    # -------------------------
    model, DOG_CLASS_ID = load_model(MODEL_PATH, target_class_name="dog")
    zones = load_or_create_zones(ZONES_PATH, frame_width, frame_height)
    conn, c = init_db(os.path.join(LOG_DIR, "detections.db"))

    object_tracker = {}  # track_id -> (cx, cy, time)
    snapshot_counter = 0

    print("[INFO] Press Q to exit.")
    print("[INFO] Watching for DOGS entering zones...")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Empty frame from camera, stopping.")
                break

            # -------------------------
            # 3) Run YOLO tracking
            # -------------------------
            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=[DOG_CLASS_ID],  # only track dogs
                conf=0.35,
                verbose=False,
            )

            if not results or results[0].boxes is None:
                annotated_frame = frame.copy()
            else:
                annotated_frame = results[0].plot()

            # -------------------------
            # 4) Handle detections
            # -------------------------
            if results and results[0].boxes is not None:
                for r in results:
                    if r.boxes.id is None:
                        continue

                    for box, cls_id, track_id in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.id):
                        if int(cls_id) != DOG_CLASS_ID:
                            continue  # safety check

                        x1, y1, x2, y2 = map(int, box)
                        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                        track_id = int(track_id.item())

                        # -------------------------
                        # 5) Check zones
                        # -------------------------
                        for zone in zones:
                            zx1, zy1, zx2, zy2 = zone["coords"]
                            if zx1 <= cx <= zx2 and zy1 <= cy <= zy2:
                                now = datetime.now()
                                now_str = now.strftime("%Y-%m-%d %H:%M:%S")
                                zone_name = zone["name"]

                                # -------------------------
                                # 6) Speed estimation
                                # -------------------------
                                speed = 0.0
                                if track_id in object_tracker:
                                    prev_cx, prev_cy, prev_time = object_tracker[track_id]
                                    dist = ((cx - prev_cx) ** 2 + (cy - prev_cy) ** 2) ** 0.5
                                    time_elapsed = (now - prev_time).total_seconds() or 1e-6
                                    speed = (dist / time_elapsed) * (fps / 100.0)

                                object_tracker[track_id] = (cx, cy, now)

                                # -------------------------
                                # 7) Snapshot if Restricted
                                # -------------------------
                                snap_path = ""
                                if zone_name == "Restricted":
                                    snapshot_counter += 1
                                    snap_path = os.path.join(
                                        SNAPSHOT_DIR, f"dog_{snapshot_counter}.jpg"
                                    )
                                    cropped = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                                    if cropped.size > 0:
                                        cv2.imwrite(snap_path, cropped)

                                # -------------------------
                                # 8) Log to SQLite
                                # -------------------------
                                c.execute(
                                    "INSERT INTO logs (timestamp, zone, speed, snapshot_path) "
                                    "VALUES (?, ?, ?, ?)",
                                    (now_str, zone_name, round(speed, 2), snap_path),
                                )
                                conn.commit()

                                # -------------------------
                                # 9) Alerts
                                # -------------------------
                                if zone_name == "Restricted":
                                    print("[ALERT] Dog entered RESTRICTED zone!")
                                else:
                                    print(f"[INFO] Dog detected in zone: {zone_name}")

                                # we found the zone, no need to check other zones for this object
                                break

            # -------------------------
            # 10) Draw zones on frame
            # -------------------------
            for zone in zones:
                zx1, zy1, zx2, zy2 = zone["coords"]
                color = zone["color"]
                cv2.rectangle(annotated_frame, (zx1, zy1), (zx2, zy2), color, 2)
                cv2.putText(
                    annotated_frame,
                    zone["name"],
                    (zx1 + 5, max(zy1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                )

            cv2.imshow("AI Dog Surveillance", annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        conn.close()
        print("[INFO] Shutdown complete.")


if __name__ == "__main__":
    main()

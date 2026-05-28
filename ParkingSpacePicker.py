import cv2
import pickle
import os
import numpy as np
import time

# =========================
# RTSP
# =========================
RTSP_URL = "rtsp://admin:L2E1141F@192.168.18.155:554/cam/realmonitor?channel=1&subtype=0"

POINT_RADIUS = 8

# =========================
# LOAD
# =========================
posList = []

if os.path.exists("carParkPos"):

    with open("carParkPos", "rb") as f:

        posList = pickle.load(f)

# =========================
# OPEN RTSP
# =========================
def open_rtsp():

    cap = cv2.VideoCapture(
        RTSP_URL,
        cv2.CAP_FFMPEG
    )

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    return cap

cap = open_rtsp()

# =========================
# DRAG STATE
# =========================
selected_point = None
selected_polygon = None

drag_offset = (0,0)

# =========================
# SAVE
# =========================
def save():

    with open("carParkPos", "wb") as f:

        pickle.dump(posList, f)

    print("Saved")

# =========================
# MOUSE
# =========================
def mouseClick(event, x, y, flags, params):

    global selected_point
    global selected_polygon
    global drag_offset

    # =========================
    # DOUBLE CLICK = ADD
    # =========================
    if event == cv2.EVENT_LBUTTONDBLCLK:

        w = 120
        h = 60

        pts = [
            [x, y],
            [x+w, y],
            [x+w, y+h],
            [x, y+h]
        ]

        posList.append(pts)

        save()

    # =========================
    # LEFT CLICK
    # =========================
    elif event == cv2.EVENT_LBUTTONDOWN:

        # =========================
        # CHECK POINT FIRST
        # =========================
        for i, poly in enumerate(posList):

            for j, pt in enumerate(poly):

                px, py = pt

                dist = np.sqrt(
                    (x-px)**2 + (y-py)**2
                )

                if dist < POINT_RADIUS + 5:

                    selected_point = (i, j)

                    return

        # =========================
        # CHECK POLYGON BODY
        # =========================
        for i, poly in enumerate(posList):

            pts = np.array(poly, np.int32)

            inside = cv2.pointPolygonTest(
                pts,
                (x,y),
                False
            )

            if inside >= 0:

                selected_polygon = i

                # center polygon
                cx = int(np.mean(pts[:,0]))
                cy = int(np.mean(pts[:,1]))

                drag_offset = (
                    x - cx,
                    y - cy
                )

                return

    # =========================
    # DRAG
    # =========================
    elif event == cv2.EVENT_MOUSEMOVE:

        # =========================
        # DRAG POINT
        # =========================
        if selected_point is not None:

            i, j = selected_point

            posList[i][j] = [x, y]

        # =========================
        # DRAG POLYGON
        # =========================
        elif selected_polygon is not None:

            i = selected_polygon

            pts = np.array(posList[i])

            cx = int(np.mean(pts[:,0]))
            cy = int(np.mean(pts[:,1]))

            dx = x - cx - drag_offset[0]
            dy = y - cy - drag_offset[1]

            for k in range(len(posList[i])):

                posList[i][k][0] += dx
                posList[i][k][1] += dy

    # =========================
    # RELEASE
    # =========================
    elif event == cv2.EVENT_LBUTTONUP:

        if (
            selected_point is not None or
            selected_polygon is not None
        ):

            save()

        selected_point = None
        selected_polygon = None

    # =========================
    # RIGHT CLICK DELETE
    # =========================
    elif event == cv2.EVENT_RBUTTONDOWN:

        for i, poly in enumerate(posList):

            pts = np.array(poly, np.int32)

            inside = cv2.pointPolygonTest(
                pts,
                (x,y),
                False
            )

            if inside >= 0:

                posList.pop(i)

                save()

                return

# =========================
# WINDOW
# =========================
cv2.namedWindow(
    "Polygon Parking Picker"
)

cv2.setMouseCallback(
    "Polygon Parking Picker",
    mouseClick
)

# =========================
# LOOP
# =========================
while True:

    if cap is None or not cap.isOpened():

        print("Reconnect...")

        time.sleep(2)

        cap = open_rtsp()

        continue

    cap.grab()

    ret, img = cap.read()

    if not ret:

        cap.release()

        cap = None

        continue

    img = cv2.resize(
        img,
        (1280,720)
    )

    # =========================
    # DRAW
    # =========================
    for poly in posList:

        pts = np.array(poly, np.int32)

        cv2.polylines(
            img,
            [pts],
            True,
            (0,0,255),
            2
        )

        # points
        for p in poly:

            cv2.circle(
                img,
                tuple(p),
                POINT_RADIUS,
                (0,255,0),
                -1
            )

    # =========================
    # TEXT
    # =========================
    text = "Double Click:Add | Drag Point:Resize | Drag Body:Move | Right Click:Delete"

    cv2.rectangle(
        img,
        (5,5),
        (1050,35),
        (0,0,0),
        -1
    )

    cv2.putText(
        img,
        text,
        (10,25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0,255,0),
        2
    )

    cv2.imshow(
        "Polygon Parking Picker",
        img
    )

    key = cv2.waitKey(1) & 0xFF

    if key == 27 or key == ord('q'):

        break

# =========================
# CLEANUP
# =========================
if cap:

    cap.release()

cv2.destroyAllWindows()
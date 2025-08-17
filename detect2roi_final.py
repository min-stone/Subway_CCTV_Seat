# detect2roi_final.py
import os, sys, json
import numpy as np
import cv2
from ultralytics import YOLO

# --- Firestore ---
import firebase_admin
from firebase_admin import credentials, firestore
#from firebase_admin import firestore as _fs

# ====== 설정 ======
MODEL_PATH = 'yolov8n-pose.pt'
ROI_JSON   = 'seat_roi.json'
SERVICE_KEY = 'hahaha-79a4a-firebase-adminsdk-fbsvc-259d08c49e.json'   # 경로 다르면 수정
# ==================

# --- Firebase 초기화 ---
def init_firestore():
    cred = credentials.Certificate(SERVICE_KEY)
    try:
        firebase_admin.initialize_app(cred)
    except ValueError:
        pass  # 이미 초기화됨
    return firestore.client()

db = init_firestore()

# --- 루트 seats 컬렉션 사용 ---
def seats_collection():
    return db.collection("seats")

# 좌석번호 -> 해당 문서 레퍼런스 캐시 (랜덤ID 문서를 seatNumber로 찾아 저장)
_SEAT_DOC_CACHE = {}

def build_seat_doc_cache():
    """(default)/seats 컬렉션에서 seatNumber로 문서를 찾아 캐시에 올림"""
    _SEAT_DOC_CACHE.clear()
    for doc in seats_collection().stream():
        data = doc.to_dict() or {}
        sn = data.get("seatNumber")
        if sn is not None:
            _SEAT_DOC_CACHE[str(sn)] = doc.reference

def write_occupancy_to_firestore(occ: dict):
    """
    occ: {"10": True, "12": False, ...}
    1) seatNumber == sid 인 문서를 찾으면 그 문서를 업데이트
    2) 없으면 새로 생성(문서ID를 seatNumber로)  # ← 랜덤ID 유지하려면 아래 주석 B안 사용
    """
    col = seats_collection()
    batch = db.batch()

    for sid, taken in occ.items():
        key = str(sid)

        # 1) 캐시에서 먼저 찾기
        ref = _SEAT_DOC_CACHE.get(key)

        # 2) 캐시에 없으면 쿼리로 단발성 조회
        if ref is None:
            q = col.where("seatNumber", "==", int(sid)).limit(1).stream()
            found = next(q, None)
            if found is not None:
                ref = found.reference
                _SEAT_DOC_CACHE[key] = ref

        # 3) 그래도 없으면 새로 생성
        if ref is None:
            # (A) 문서ID = 좌석번호(권장: 이후 접근/업데이트 쉬움)
            ref = col.document(key)
            _SEAT_DOC_CACHE[key] = ref

            # (B) 랜덤ID로 계속 가고 싶다면 위 2줄 대신 아래 사용:
            # new_ref = col.add({"seatNumber": int(sid)})[1]  # (writeResult, ref) 반환
            # ref = new_ref
            # _SEAT_DOC_CACHE[key] = ref

        # 업데이트(merge)
        batch.set(ref, {
            "seatNumber": int(sid),
            "reserved": bool(taken),           # YOLO 결과를 reserved에 반영 (요청 구조 유지)
            "reservedBy": None,                # 비전 결과이므로 예약자 없음
            #"isPriority": firestore.DELETE_FIELD if False else _fs.FieldPath().to_api_repr(),  # 유지
            "updatedAt": firestore.SERVER_TIMESTAMP
        }, merge=True)

    batch.commit()

# ====== 비전 로직 ======
# ROI 로드
with open(ROI_JSON, "r", encoding="utf-8") as f:
    _roi_raw = json.load(f)
rois = {k: np.array(v, np.int32) for k, v in _roi_raw.items()}

def poly_centroid(poly: np.ndarray):
    M = cv2.moments(poly)
    if abs(M['m00']) < 1e-6:
        return tuple(poly.mean(axis=0).astype(int))
    cx = int(M['m10'] / M['m00']); cy = int(M['m01'] / M['m00'])
    return (cx, cy)

seat_centers = {sid: poly_centroid(poly) for sid, poly in rois.items()}

def point_in_poly(pt, poly):
    return cv2.pointPolygonTest(poly, pt, False) >= 0

def bbox_iou_xyxy(a, b):
    ax1,ay1,ax2,ay2 = a; bx1,by1,bx2,by2 = b
    ix1, iy1 = max(ax1,bx1), max(ay1,by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2-ix1), max(0, iy2-iy1)
    inter = iw * ih
    if inter <= 0: return 0.0
    area_a = (ax2-ax1)*(ay2-ay1)
    area_b = (bx2-bx1)*(by2-by1)   # ← 오타 수정
    return inter / (area_a + area_b - inter + 1e-6)

def compute_occupancy(img, model, conf=0.3):
    H, W = img.shape[:2]
    res = model(img, conf=conf, verbose=False)[0]

    boxes_xyxy = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.empty((0,4))
    use_pose   = (res.keypoints is not None) and (res.keypoints.xy is not None)

    anchor_points = []
    if use_pose:
        kps = res.keypoints.xy.cpu().numpy()  # [N,17,2]
        for i, xyxy in enumerate(boxes_xyxy):
            if i >= len(kps):
                x1,y1,x2,y2 = xyxy
                anchor_points.append((int((x1+x2)/2), int(y2)))
                continue
            left_hip  = kps[i, 11]
            right_hip = kps[i, 12]
            if np.all(left_hip > 0) and np.all(right_hip > 0):
                ax = int((left_hip[0] + right_hip[0]) / 2)
                ay = int((left_hip[1] + right_hip[1]) / 2)
                anchor_points.append((ax, ay))
            else:
                x1,y1,x2,y2 = xyxy
                anchor_points.append((int((x1+x2)/2), int(y2)))
    else:
        for xyxy in boxes_xyxy:
            x1,y1,x2,y2 = xyxy
            anchor_points.append((int((x1+x2)/2), int(y2)))

    assigned_seat = {}
    taken_seats   = set()

    # 1차 매칭
    for i, (ax, ay) in enumerate(anchor_points):
        candidates = [sid for sid, poly in rois.items() if point_in_poly((ax, ay), poly)]
        if len(candidates) == 1:
            if candidates[0] not in taken_seats:
                assigned_seat[i] = candidates[0]; taken_seats.add(candidates[0])
        elif len(candidates) > 1:
            best = None; best_d = 1e9
            for sid in candidates:
                cx, cy = seat_centers[sid]
                d = (ax-cx)**2 + (ay-cy)**2
                if sid not in taken_seats and d < best_d:
                    best_d = d; best = sid
            if best is not None:
                assigned_seat[i] = best; taken_seats.add(best)

    # 2차 보완
    th_pix = max(H, W) * 0.06
    t_iou  = 0.02
    for i, (ax, ay) in enumerate(anchor_points):
        if i in assigned_seat:
            continue
        order = sorted(rois.keys(), key=lambda sid: (ax-seat_centers[sid][0])**2 + (ay-seat_centers[sid][1])**2)
        for sid in order:
            if sid in taken_seats:
                continue
            cx, cy = seat_centers[sid]
            d = ((ax-cx)**2 + (ay-cy)**2) ** 0.5
            if d > th_pix:
                continue
            x1,y1,x2,y2 = boxes_xyxy[i]
            rx, ry, rw, rh = cv2.boundingRect(rois[sid])
            iou = bbox_iou_xyxy([x1,y1,x2,y2], [rx,ry,rx+rw,ry+rh])
            if iou >= t_iou:
                assigned_seat[i] = sid; taken_seats.add(sid); break

    occupied = {sid: False for sid in rois.keys()}
    for _, sid in assigned_seat.items():
        occupied[sid] = True
    return occupied

def is_image(path):
    ext = os.path.splitext(path)[1].lower()
    return ext in ['.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff']

def main():
    if len(sys.argv) < 2:
        print('사용법: python detect2roi_final.py <이미지|영상 경로 또는 0>')
        sys.exit(1)

    # seats 캐시 1회 구축(성능용)
    build_seat_doc_cache()

    src = sys.argv[1]
    model = YOLO(MODEL_PATH)

    # 웹캠
    if src == '0':
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print('웹캠을 열 수 없습니다.')
            sys.exit(1)
        fno = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            fno += 1
            occ = compute_occupancy(frame, model)
            print(json.dumps({"frame": fno, "seats": occ}, ensure_ascii=False))
            write_occupancy_to_firestore(occ)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        return

    # 파일 입력
    if is_image(src):
        img = cv2.imread(src)
        if img is None:
            print('이미지를 열 수 없습니다.')
            sys.exit(1)
        occ = compute_occupancy(img, model)
        print(json.dumps(occ, ensure_ascii=False))
        write_occupancy_to_firestore(occ)
    else:
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            print('영상을 열 수 없습니다.')
            sys.exit(1)
        fno = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            fno += 1
            occ = compute_occupancy(frame, model)
            print(json.dumps({"frame": fno, "seats": occ}, ensure_ascii=False))
            write_occupancy_to_firestore(occ)
        cap.release()

if __name__ == '__main__':
    main()

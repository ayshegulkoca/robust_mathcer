import os
import sys
import time
import cv2
import numpy as np

from PyQt6.QtCore import Qt, QTimer, QSize
from PyQt6.QtGui import QImage, QPixmap, QIcon, QFontDatabase
from PyQt6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QFileDialog,
    QVBoxLayout, QHBoxLayout, QCheckBox, QTextEdit, QMessageBox,
    QListWidget, QListWidgetItem, QSpinBox, QGroupBox, QFormLayout
)


# ----------------------------
# Preprocessing
# ----------------------------
def preprocess(gray):
    den = cv2.fastNlMeansDenoising(gray, h=7, templateWindowSize=7, searchWindowSize=21)
    den = cv2.GaussianBlur(den, (3, 3), 0)
    return den


# ----------------------------
# Harris (mask + draw)
# ----------------------------
def harris_response(gray, blockSize=2, ksize=3, k=0.04):
    g = np.float32(gray)
    h = cv2.cornerHarris(g, blockSize=blockSize, ksize=ksize, k=k)
    return cv2.dilate(h, None)


def harris_mask(gray, thresh_rel=0.01):
    h = harris_response(gray)
    thr = thresh_rel * h.max() if h.size else 0
    return (h > thr).astype(np.uint8)


def draw_harris_points(vis_bgr, gray, thresh_rel=0.01, color=(0, 255, 255), max_points=1200):
    h = harris_response(gray)
    thr = thresh_rel * h.max() if h.size else 0
    ys, xs = np.where(h > thr)
    if len(xs) == 0:
        return
    if len(xs) > max_points:
        idx = np.linspace(0, len(xs) - 1, max_points).astype(int)
        xs, ys = xs[idx], ys[idx]
    for (x, y) in zip(xs, ys):
        cv2.circle(vis_bgr, (int(x), int(y)), 1, color, -1)


def filter_keypoints_with_mask(kps, desc, mask, radius=3):
    if desc is None or len(kps) == 0:
        return [], None

    keep_kps, keep_desc = [], []
    H, W = mask.shape[:2]

    for i, kp in enumerate(kps):
        x, y = int(round(kp.pt[0])), int(round(kp.pt[1]))
        if x < 0 or y < 0 or x >= W or y >= H:
            continue
        x0, x1 = max(0, x - radius), min(W - 1, x + radius)
        y0, y1 = max(0, y - radius), min(H - 1, y + radius)
        if mask[y0:y1 + 1, x0:x1 + 1].any():
            keep_kps.append(kp)
            keep_desc.append(desc[i])

    if len(keep_kps) == 0:
        return [], None
    return keep_kps, np.asarray(keep_desc)


# ----------------------------
# Geometry sanity check
# ----------------------------
def poly_is_reasonable(poly_4x1x2, frame_w, frame_h,
                       min_area_frac=0.002, max_area_frac=0.90, margin=40):
    if poly_4x1x2 is None:
        return False
    pts = poly_4x1x2.reshape(-1, 2).astype(np.float32)
    if pts.shape[0] != 4:
        return False
    if not cv2.isContourConvex(pts.reshape(-1, 1, 2)):
        return False

    area = float(cv2.contourArea(pts))
    frame_area = float(frame_w * frame_h)
    if area <= 1.0:
        return False
    if area < min_area_frac * frame_area or area > max_area_frac * frame_area:
        return False

    x_ok = np.all((pts[:, 0] >= -margin) & (pts[:, 0] <= frame_w + margin))
    y_ok = np.all((pts[:, 1] >= -margin) & (pts[:, 1] <= frame_h + margin))
    return bool(x_ok and y_ok)


def poly_to_bbox(poly_4x1x2, frame_w, frame_h):
    pts = poly_4x1x2.reshape(-1, 2)
    x0 = int(np.clip(np.min(pts[:, 0]), 0, frame_w - 1))
    y0 = int(np.clip(np.min(pts[:, 1]), 0, frame_h - 1))
    x1 = int(np.clip(np.max(pts[:, 0]), 0, frame_w - 1))
    y1 = int(np.clip(np.max(pts[:, 1]), 0, frame_h - 1))
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


# ----------------------------
# SIFT detect + match + homography
# ----------------------------
def detect_object_sift(flann, sift, t_kps, t_desc, frame_gray,
                       ratio_thresh=0.78, min_inliers=12, use_harris=False):
    if t_desc is None or t_kps is None or len(t_kps) < 8:
        return None, None, None, {"good": 0, "inliers": 0, "fkps": 0}

    if use_harris:
        fmask = harris_mask(frame_gray, thresh_rel=0.01)
        fkps, fdesc = sift.detectAndCompute(frame_gray, None)
        fkps, fdesc = filter_keypoints_with_mask(fkps, fdesc, fmask)
    else:
        fkps, fdesc = sift.detectAndCompute(frame_gray, None)

    if fdesc is None or len(fkps) < 8:
        return None, None, None, {"good": 0, "inliers": 0, "fkps": len(fkps)}

    matches = flann.knnMatch(t_desc, fdesc, k=2)

    good = []
    for mn in matches:
        if len(mn) != 2:
            continue
        m, n = mn
        if m.distance < ratio_thresh * n.distance:
            good.append(m)

    if len(good) < 10:
        return None, None, None, {"good": len(good), "inliers": 0, "fkps": len(fkps)}

    src = np.float32([t_kps[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([fkps[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if H is None or inlier_mask is None:
        return None, None, None, {"good": len(good), "inliers": 0, "fkps": len(fkps)}

    inlier_mask = inlier_mask.reshape(-1).astype(bool)
    inliers = int(np.sum(inlier_mask))
    if inliers < min_inliers:
        return None, None, None, {"good": len(good), "inliers": inliers, "fkps": len(fkps)}

    src_in = src[inlier_mask].reshape(-1, 2)
    dst_in = dst[inlier_mask].reshape(-1, 2)
    return H, src_in, dst_in, {"good": len(good), "inliers": inliers, "fkps": len(fkps)}


# ----------------------------
# Optical Flow tracking
# ----------------------------
def track_points(prev_gray, curr_gray, prev_frame_pts):
    p0 = prev_frame_pts.reshape(-1, 1, 2).astype(np.float32)

    p1, st, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, curr_gray, p0, None,
        winSize=(31, 31), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    )
    if p1 is None or st is None:
        return None, None, 0.0

    st = st.reshape(-1).astype(bool)
    p0 = p0.reshape(-1, 2)
    p1 = p1.reshape(-1, 2)

    p0b, st2, _ = cv2.calcOpticalFlowPyrLK(
        curr_gray, prev_gray, p1.reshape(-1, 1, 2), None,
        winSize=(31, 31), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    )
    if p0b is None or st2 is None:
        return None, None, 0.0

    st2 = st2.reshape(-1).astype(bool)
    p0b = p0b.reshape(-1, 2)

    fb_err = np.linalg.norm(p0 - p0b, axis=1)
    good = st & st2 & (fb_err < 2.5)
    score = float(np.mean(good)) if len(good) else 0.0
    return p1, good, score


def update_homography(template_pts, frame_pts, good_mask, min_h=18):
    t = template_pts[good_mask].reshape(-1, 1, 2).astype(np.float32)
    f = frame_pts[good_mask].reshape(-1, 1, 2).astype(np.float32)
    if len(t) < min_h:
        return None, None, None, 0

    H, inl = cv2.findHomography(t, f, cv2.RANSAC, 3.5)
    if H is None or inl is None:
        return None, None, None, 0

    inl = inl.reshape(-1).astype(bool)
    inliers = int(np.sum(inl))
    if inliers < min_h:
        return None, None, None, inliers

    new_t = t.reshape(-1, 2)[inl]
    new_f = f.reshape(-1, 2)[inl]
    return H, new_t, new_f, inliers


def reseed_points_in_box(gray, bbox, max_pts=220):
    """
    Reseed tracking points inside the current box using goodFeaturesToTrack.
    This helps tracking keep following when the object walks away (scale change),
    blur increases, or SIFT points die out.
    """
    x0, y0, x1, y1 = bbox
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return None

    pts = cv2.goodFeaturesToTrack(
        roi,
        maxCorners=max_pts,
        qualityLevel=0.01,
        minDistance=6,
        blockSize=7,
        useHarrisDetector=False
    )
    if pts is None:
        return None
    pts = pts.reshape(-1, 2)
    pts[:, 0] += x0
    pts[:, 1] += y0
    return pts.astype(np.float32)


# ----------------------------
# Object extraction from video (motion-based)
# ----------------------------
def extract_objects_from_video(video_path, out_dir,
                               sample_every_n_frames=10,
                               max_saves=80,
                               min_area=2500,
                               pad=10):
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open video.")

    mog = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=16, detectShadows=False)

    saved_paths = []
    frame_i = 0
    last_boxes = []

    def too_similar(new_box):
        x, y, w, h = new_box
        ax1, ay1, ax2, ay2 = x, y, x + w, y + h
        for (bx, by, bw, bh) in last_boxes[-30:]:
            bx1, by1, bx2, by2 = bx, by, bx + bw, by + bh
            inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
            inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
            iw, ih = max(0, inter_x2 - inter_x1), max(0, inter_y2 - inter_y1)
            inter = iw * ih
            union = w * h + bw * bh - inter
            iou = inter / union if union > 0 else 0
            if iou > 0.65:
                return True
        return False

    while True and len(saved_paths) < max_saves:
        ok, frame = cap.read()
        if not ok:
            break

        frame_i += 1
        if frame_i % sample_every_n_frames != 0:
            continue

        fg = mog.apply(frame)
        fg = cv2.medianBlur(fg, 5)
        fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)[1]
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
        fg = cv2.morphologyEx(fg, cv2.MORPH_DILATE, np.ones((5, 5), np.uint8), iterations=2)

        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue

        H, W = frame.shape[:2]
        cnts = sorted(cnts, key=cv2.contourArea, reverse=True)

        best_box = None
        best_crop = None

        for c in cnts:
            area = cv2.contourArea(c)
            if area < min_area:
                break

            x, y, w, h = cv2.boundingRect(c)
            if w < 40 or h < 40:
                continue

            x0 = max(0, x - pad)
            y0 = max(0, y - pad)
            x1 = min(W, x + w + pad)
            y1 = min(H, y + h + pad)
            box = (x0, y0, x1 - x0, y1 - y0)

            if too_similar(box):
                continue

            crop = frame[y0:y1, x0:x1]
            if crop.size == 0:
                continue

            best_box = box
            best_crop = crop
            break

        if best_crop is None:
            continue

        ts = int(time.time() * 1000)
        out_path = os.path.join(out_dir, f"obj_{frame_i:06d}_{ts}.png")
        cv2.imwrite(out_path, best_crop)
        saved_paths.append(out_path)
        last_boxes.append(best_box)

    cap.release()
    return saved_paths


# ----------------------------
# Qt App
# ----------------------------
class App(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Video → Extract → Pick → Track (Optical Flow primary, SIFT on quality drop)")
        self.resize(1200, 900)

        # Bigger UI font
        app = QApplication.instance()
        if app is not None:
            f = app.font()
            f.setPointSize(12)
            app.setFont(f)

        self.video_label = QLabel(
            "1) Select a video.\n"
            "2) Click Extract Objects.\n"
            "3) Pick an extracted object image.\n"
            "4) Click Start Tracking."
        )
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("background:#111; color:#ddd; border:1px solid #333; font-size: 14px;")
        self.video_label.setMinimumHeight(560)

        self.gallery = QListWidget()
        self.gallery.setIconSize(QSize(140, 140))
        self.gallery.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.gallery.setViewMode(QListWidget.ViewMode.IconMode)
        self.gallery.setMovement(QListWidget.Movement.Static)
        self.gallery.setSpacing(12)

        self.btn_video = QPushButton("Select Video")
        self.btn_extract = QPushButton("Extract Objects (save images)")
        self.btn_start = QPushButton("Start Tracking Selected Object")
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setEnabled(False)

        for b in [self.btn_video, self.btn_extract, self.btn_start, self.btn_stop]:
            b.setStyleSheet("font-size: 14px; padding: 6px 10px;")

        self.cb_show_sift = QCheckBox("Show SIFT keypoints")
        self.cb_show_sift.setChecked(False)

        self.cb_use_harris_for_sift = QCheckBox("Use Harris filter for SIFT")
        self.cb_use_harris_for_sift.setChecked(False)

        self.cb_show_harris = QCheckBox("Show Harris corners (debug)")
        self.cb_show_harris.setChecked(False)

        for cb in [self.cb_show_sift, self.cb_use_harris_for_sift, self.cb_show_harris]:
            cb.setStyleSheet("font-size: 13px;")

        g = QGroupBox("Extraction Settings (from video)")
        g.setStyleSheet("font-size: 13px;")
        form = QFormLayout()

        self.sp_every = QSpinBox()
        self.sp_every.setRange(1, 120)
        self.sp_every.setValue(10)
        self.sp_every.setStyleSheet("font-size: 13px; padding: 2px;")

        self.sp_max = QSpinBox()
        self.sp_max.setRange(5, 500)
        self.sp_max.setValue(80)
        self.sp_max.setStyleSheet("font-size: 13px; padding: 2px;")

        self.sp_minarea = QSpinBox()
        self.sp_minarea.setRange(200, 200000)
        self.sp_minarea.setValue(2500)
        self.sp_minarea.setStyleSheet("font-size: 13px; padding: 2px;")

        form.addRow("Sample every N frames:", self.sp_every)
        form.addRow("Max saved images:", self.sp_max)
        form.addRow("Min moving area:", self.sp_minarea)
        g.setLayout(form)

        self.info = QTextEdit()
        self.info.setReadOnly(True)
        fixed = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        fixed.setPointSize(12)
        self.info.setFont(fixed)
        self.info.setStyleSheet("background:#0b0b0b; color:#eaeaea; border:1px solid #333;")
        self.info.setMinimumHeight(260)

        top = QHBoxLayout()
        top.addWidget(self.btn_video)
        top.addWidget(self.btn_extract)
        top.addSpacing(12)
        top.addWidget(self.btn_start)
        top.addWidget(self.btn_stop)
        top.addStretch(1)
        top.addWidget(self.cb_use_harris_for_sift)
        top.addWidget(self.cb_show_sift)
        top.addWidget(self.cb_show_harris)

        left = QVBoxLayout()
        left.addWidget(self.video_label, stretch=1)
        left.addWidget(self.info)

        right = QVBoxLayout()
        lbl = QLabel("Extracted Object Images (click one):")
        lbl.setStyleSheet("font-size: 14px;")
        right.addWidget(lbl)
        right.addWidget(self.gallery, stretch=1)
        right.addWidget(g)

        main = QVBoxLayout()
        main.addLayout(top)
        mid = QHBoxLayout()
        mid.addLayout(left, stretch=3)
        mid.addLayout(right, stretch=2)
        main.addLayout(mid)
        self.setLayout(main)

        self.btn_video.clicked.connect(self.pick_video)
        self.btn_extract.clicked.connect(self.extract_objects)
        self.btn_start.clicked.connect(self.start_tracking)
        self.btn_stop.clicked.connect(self.stop_tracking)
        self.gallery.itemSelectionChanged.connect(self.on_gallery_select)

        # State
        self.video_path = None
        self.objects_dir = None
        self.selected_template_path = None

        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.tick)

        # CV
        try:
            self.sift = cv2.SIFT_create()
        except Exception:
            QMessageBox.critical(self, "Error", "SIFT not available. Install: pip install opencv-contrib-python")
            raise

        self.flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=90))

        self.t_kps = None
        self.t_desc = None
        self.template_corners = None

        self.prev_gray = None
        self.locked_poly = None

        # Track points (optical flow)
        self.track_template_pts = None  # Nx2 template coords (only valid when seeded from SIFT)
        self.track_frame_pts = None     # Nx2 frame coords

        self.frame_i = 0
        self.mode = "IDLE"
        self.uncertain = True
        self.lost_frames = 0

        # Tracking policy knobs
        self.min_fb_score_ok = 0.55
        self.min_good_tracked_pts = 18
        self.min_track_update_inliers = 14

        self.min_inliers_detect = 12
        self.ratio_thresh = 0.78

        self.redetect_cooldown_frames = 2
        self._redetect_cooldown = 0

        # Reseed policy
        self.reseed_if_pts_below = 35
        self.reseed_max_pts = 260

        self.set_info(self.explain_text())

    def explain_text(self):
        return (
            "What this system does:\n"
            "1) Select a video.\n"
            "2) Extract Objects: saves pictures of moving objects from the video.\n"
            "3) Click one saved picture. This becomes the TEMPLATE (object to track).\n"
            "4) Start Tracking: draws a box around that object in the video.\n"
            "\n"
            "How it works:\n"
            "- Preprocess: each frame is cleaned (denoise + blur) to reduce noise.\n"
            "- SIFT: finds strong points on the template and on the video frame.\n"
            "  It matches those points to locate the same object again.\n"
            "- RANSAC: removes wrong matches and keeps only the matches that agree.\n"
            "- Homography: a transform that maps the template picture onto the video frame.\n"
            "  We use it to move the 4 template corners and draw the box in the right place.\n"
            "- Optical Flow: follows the object smoothly frame-to-frame after it is found.\n"
            "- If tracking becomes weak, we use SIFT again to re-find the object.\n"
            "\n"
            "Box color:\n"
            "- Green: confident.\n"
            "- Yellow: unsure / trying to re-find.\n"
            "- Red text SEARCHING: object not found.\n"
        )

    def set_info(self, text):
        self.info.setPlainText(text)

    def append_info(self, text):
        self.info.append(text)

    def pick_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Video", "",
            "Videos (*.mp4 *.avi *.mov *.mkv);;All Files (*)"
        )
        if path:
            self.video_path = path
            base = os.path.splitext(os.path.basename(path))[0]
            self.objects_dir = os.path.join(os.path.dirname(path), f"{base}_extracted_objects")
            self.append_info(f"Video selected:\n  {path}\nOutput folder:\n  {self.objects_dir}\n")

    def extract_objects(self):
        if not self.video_path:
            QMessageBox.warning(self, "Missing video", "Please select a video first.")
            return

        self.gallery.clear()
        os.makedirs(self.objects_dir, exist_ok=True)

        try:
            paths = extract_objects_from_video(
                self.video_path,
                self.objects_dir,
                sample_every_n_frames=int(self.sp_every.value()),
                max_saves=int(self.sp_max.value()),
                min_area=int(self.sp_minarea.value()),
                pad=10
            )
        except Exception as e:
            QMessageBox.critical(self, "Extraction error", str(e))
            return

        if not paths:
            QMessageBox.information(
                self,
                "No objects found",
                "No moving-object crops were extracted. Try lowering 'Min moving area' or sample more frames."
            )
            return

        for p in paths:
            item = QListWidgetItem()
            item.setText(os.path.basename(p))
            item.setToolTip(p)
            item.setIcon(QIcon(p))
            self.gallery.addItem(item)

        self.append_info(f"Extracted {len(paths)} object images.\nClick one to select it for tracking.\n")

    def on_gallery_select(self):
        items = self.gallery.selectedItems()
        if not items:
            self.selected_template_path = None
            return
        self.selected_template_path = items[0].toolTip()
        self.append_info(f"Selected object image:\n  {self.selected_template_path}\n")

    def load_template_features(self, template_path):
        img = cv2.imread(template_path, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("Could not read selected object image.")

        tgray = preprocess(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        tmask = harris_mask(tgray, thresh_rel=0.01)

        kps, desc = self.sift.detectAndCompute(tgray, None)
        kps, desc = filter_keypoints_with_mask(kps, desc, tmask)

        if desc is None or len(kps) < 10:
            raise RuntimeError("Not enough features in selected object crop. Pick a crop with more texture.")

        hT, wT = tgray.shape[:2]
        self.template_corners = np.float32([[0, 0], [wT, 0], [wT, hT], [0, hT]]).reshape(-1, 1, 2)
        self.t_kps, self.t_desc = kps, desc

    def start_tracking(self):
        if not self.video_path:
            QMessageBox.warning(self, "Missing video", "Please select a video.")
            return
        if not self.selected_template_path:
            QMessageBox.warning(self, "Missing selection", "Please click an extracted object image to track.")
            return

        try:
            self.load_template_features(self.selected_template_path)
        except Exception as e:
            QMessageBox.critical(self, "Template error", str(e))
            return

        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            QMessageBox.critical(self, "Video error", "Could not open video.")
            return

        self.prev_gray = None
        self.locked_poly = None
        self.track_template_pts = None
        self.track_frame_pts = None

        self.frame_i = 0
        self.mode = "SEARCHING"
        self.uncertain = True
        self.lost_frames = 0
        self._redetect_cooldown = 0

        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.timer.start(15)
        self.append_info("Tracking started.\n")

    def stop_tracking(self):
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.append_info("Tracking stopped.\n")

    def _try_redetect(self, gray, fw, fh, use_harris):
        Hd, src_in, dst_in, detect_stats = detect_object_sift(
            self.flann, self.sift, self.t_kps, self.t_desc, gray,
            ratio_thresh=self.ratio_thresh,
            min_inliers=self.min_inliers_detect,
            use_harris=use_harris
        )
        if Hd is None:
            return False, detect_stats

        cand = cv2.perspectiveTransform(self.template_corners, Hd)
        if not poly_is_reasonable(cand, fw, fh):
            return False, detect_stats

        self.locked_poly = cand
        self.track_template_pts = src_in.copy()
        self.track_frame_pts = dst_in.copy()
        self.mode = "DETECT"
        self.uncertain = False
        self.lost_frames = 0
        return True, detect_stats

    def tick(self):
        if self.cap is None:
            return

        ok, frame = self.cap.read()
        if not ok:
            self.stop_tracking()
            return

        self.frame_i += 1
        gray = preprocess(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        vis = frame.copy()
        fh, fw = gray.shape[:2]

        use_harris = self.cb_use_harris_for_sift.isChecked()

        if self._redetect_cooldown > 0:
            self._redetect_cooldown -= 1

        if self.cb_show_harris.isChecked():
            draw_harris_points(vis, gray, thresh_rel=0.01, color=(0, 255, 255), max_points=1200)

        if self.cb_show_sift.isChecked():
            if use_harris:
                fmask = harris_mask(gray, thresh_rel=0.01)
                fkps, fdesc = self.sift.detectAndCompute(gray, None)
                fkps_f, _ = filter_keypoints_with_mask(fkps, fdesc, fmask)
                cv2.drawKeypoints(vis, fkps_f, vis, color=(0, 0, 255),
                                  flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
            else:
                fkps = self.sift.detect(gray, None)
                cv2.drawKeypoints(vis, fkps, vis, color=(255, 0, 0),
                                  flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

        detect_stats = {"good": 0, "inliers": 0, "fkps": 0}
        track_stats = {"goodPts": 0, "inliers": 0, "fb": 0.0}
        updated = False
        tracking_ok = False

        # ----------------------------
        # 1) PRIMARY: Optical flow every frame (follow object)
        # ----------------------------
        if self.prev_gray is not None and self.track_frame_pts is not None and len(self.track_frame_pts) >= 6:
            p1, good_mask, fb_score = track_points(self.prev_gray, gray, self.track_frame_pts)
            if p1 is not None and good_mask is not None:
                good_count = int(np.sum(good_mask))
                track_stats["goodPts"] = good_count
                track_stats["fb"] = float(fb_score)

                # If we still have template<->frame correspondences (seeded from SIFT),
                # we can update the box robustly via homography.
                if self.track_template_pts is not None and len(self.track_template_pts) == len(self.track_frame_pts):
                    tracking_ok = (fb_score >= self.min_fb_score_ok) and (good_count >= self.min_good_tracked_pts)

                    if tracking_ok:
                        Ht, new_t, new_f, inliers = update_homography(
                            self.track_template_pts, p1, good_mask, min_h=self.min_track_update_inliers
                        )
                        track_stats["inliers"] = int(inliers)

                        if Ht is not None:
                            cand = cv2.perspectiveTransform(self.template_corners, Ht)
                            if poly_is_reasonable(cand, fw, fh):
                                self.locked_poly = cand
                                self.track_template_pts = new_t
                                self.track_frame_pts = new_f
                                self.mode = "TRACK"
                                self.uncertain = False
                                updated = True
                            else:
                                tracking_ok = False
                        else:
                            tracking_ok = False
                else:
                    # Tracking-only mode: we can still keep following by moving the box with median flow.
                    # This is less accurate for rotation/scale, so it's marked uncertain.
                    if self.locked_poly is not None and good_count >= 10:
                        prev_pts = self.track_frame_pts.reshape(-1, 2)
                        curr_pts = p1.reshape(-1, 2)
                        flow = (curr_pts - prev_pts)[good_mask]
                        if len(flow) >= 8:
                            dx, dy = np.median(flow[:, 0]), np.median(flow[:, 1])
                            shifted = self.locked_poly.copy()
                            shifted[:, 0, 0] += dx
                            shifted[:, 0, 1] += dy
                            if poly_is_reasonable(shifted, fw, fh):
                                self.locked_poly = shifted
                                self.track_frame_pts = curr_pts[good_mask].copy()
                                self.mode = "TRACK_UNCERTAIN"
                                self.uncertain = True
                                updated = True
                                tracking_ok = True

        # ----------------------------
        # 2) Reseed points if they get too low (helps follow when walking away)
        # ----------------------------
        if self.locked_poly is not None:
            need_reseed = (self.track_frame_pts is None) or (len(self.track_frame_pts) < self.reseed_if_pts_below)
            if need_reseed:
                bbox = poly_to_bbox(self.locked_poly, fw, fh)
                if bbox is not None:
                    new_pts = reseed_points_in_box(gray, bbox, max_pts=self.reseed_max_pts)
                    if new_pts is not None and len(new_pts) >= 20:
                        self.track_frame_pts = new_pts
                        # These points are NOT template-corresponded, so we are in tracking-only mode
                        self.track_template_pts = None
                        self.mode = "RESEED"
                        self.uncertain = True

        # ----------------------------
        # 3) Re-detect ONLY when tracking quality drops (or we have no box)
        # ----------------------------
        need_redetect = (self.locked_poly is None) or (not tracking_ok)
        if need_redetect and self._redetect_cooldown == 0:
            got, detect_stats = self._try_redetect(gray, fw, fh, use_harris)
            updated = updated or got
            if not got:
                self._redetect_cooldown = self.redetect_cooldown_frames

        # ----------------------------
        # 4) Confidence color + lost handling
        # ----------------------------
        if updated:
            self.lost_frames = 0
        else:
            self.lost_frames += 1
            if self.locked_poly is not None:
                self.mode = "HOLD_UNCERTAIN"
                self.uncertain = True
            else:
                self.mode = "SEARCHING"
                self.uncertain = True

        if self.locked_poly is not None:
            color = (0, 255, 0) if not self.uncertain else (0, 255, 255)  # green / yellow
            cv2.polylines(vis, [np.int32(self.locked_poly)], True, color, 3, cv2.LINE_AA)
        else:
            cv2.putText(vis, "SEARCHING", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3, cv2.LINE_AA)

        self.set_info(
            self.explain_text()
            + "\n\nStatus:\n"
            + f"Mode: {self.mode} | Uncertain: {self.uncertain} | LostFrames: {self.lost_frames}\n"
            + f"Track: goodPts={track_stats['goodPts']} inliers={track_stats['inliers']} fbScore={track_stats['fb']:.2f}\n"
            + f"Detect: good={detect_stats['good']} inliers={detect_stats['inliers']} fkps={detect_stats['fkps']}\n"
            + f"ReDetect cooldown: {self._redetect_cooldown}\n"
        )

        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(qimg).scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        ))

        self.prev_gray = gray


def main():
    app = QApplication(sys.argv)
    w = App()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

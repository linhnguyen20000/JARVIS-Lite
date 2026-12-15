"""Face detection, recognition and the people database for JARVIS-Lite.

Uses OpenCV's built-in YuNet (detector) and SFace (recognizer) ONNX models, so
no extra packages are needed beyond opencv-python and numpy. People and their
face embeddings are stored in a local SQLite file (people.db).
"""
import os
import sqlite3
import threading

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")
DETECTOR_PATH = os.path.join(MODEL_DIR, "face_detection_yunet_2023mar.onnx")
RECOGNIZER_PATH = os.path.join(MODEL_DIR, "face_recognition_sface_2021dec.onnx")
DB_PATH = os.environ.get("FACE_DB_PATH", os.path.join(HERE, "people.db"))

DETECT_SCORE = 0.8       # minimum detector confidence to count as a face
MATCH_THRESHOLD = 0.363  # cosine similarity needed to call it the same person (SFace default)

MISSING_MODELS_HELP = (
    "Missing face model file(s). Put these two files in the 'models' folder next to face_service.py: "
    "face_detection_yunet_2023mar.onnx and face_recognition_sface_2021dec.onnx "
    "(from the OpenCV Zoo: models/face_detection_yunet and models/face_recognition_sface)."
)


class FaceService:
    def __init__(self, db_path=DB_PATH):
        for path in (DETECTOR_PATH, RECOGNIZER_PATH):
            if not os.path.exists(path):
                raise FileNotFoundError(f"{MISSING_MODELS_HELP} (not found: {path})")

        self.db_path = db_path
        self.detector = cv2.FaceDetectorYN.create(
            DETECTOR_PATH, "", (320, 320), DETECT_SCORE, 0.3, 5000
        )
        self.recognizer = cv2.FaceRecognizerSF.create(RECOGNIZER_PATH, "")
        self._lock = threading.Lock()
        self._db_mtime = None
        self._init_db()
        self._reload_gallery()

    # ------------------------------------------------------------------ database
    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_db(self):
        with self._connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS people ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "name TEXT UNIQUE NOT NULL, "
                "info TEXT NOT NULL DEFAULT '')"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS embeddings ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE, "
                "vec BLOB NOT NULL)"
            )

    def _file_mtime(self):
        try:
            return os.path.getmtime(self.db_path)
        except OSError:
            return None

    def _reload_gallery(self):
        """Load every stored embedding into one matrix for fast matching."""
        with self._connect() as conn:
            people = {pid: (name, info) for pid, name, info in
                      conn.execute("SELECT id, name, info FROM people")}
            rows = conn.execute("SELECT person_id, vec FROM embeddings").fetchall()

        self._people = people
        self._owner_ids = np.array([r[0] for r in rows], dtype=np.int64)
        if rows:
            self._gallery = np.vstack(
                [np.frombuffer(r[1], dtype=np.float32) for r in rows]
            )
        else:
            self._gallery = np.zeros((0, 128), dtype=np.float32)
        self._db_mtime = self._file_mtime()

    def _refresh_if_changed(self):
        # Lets the server pick up people enrolled from the command line without a restart.
        if self._file_mtime() != self._db_mtime:
            self._reload_gallery()

    def list_people(self):
        with self._connect() as conn:
            return [
                {"name": name, "info": info, "photos": count}
                for name, info, count in conn.execute(
                    "SELECT p.name, p.info, COUNT(e.id) FROM people p "
                    "LEFT JOIN embeddings e ON e.person_id = p.id "
                    "GROUP BY p.id ORDER BY p.name"
                )
            ]

    def set_info(self, name, info):
        """Replace the text shown for an existing person. Returns False if not found."""
        with self._connect() as conn:
            changed = conn.execute(
                "UPDATE people SET info = ? WHERE name = ?", (info, name)
            ).rowcount > 0
        self._reload_gallery()
        return changed

    def delete_person(self, name):
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM people WHERE name = ?", (name,))
            deleted = cur.rowcount > 0
        self._reload_gallery()
        return deleted

    # ------------------------------------------------------------------ vision
    def detect(self, img):
        """Return an array of detected faces (one row each), possibly empty."""
        h, w = img.shape[:2]
        with self._lock:
            self.detector.setInputSize((w, h))
            _, faces = self.detector.detect(img)
        return np.zeros((0, 15), dtype=np.float32) if faces is None else faces

    def _embed(self, img, face_row):
        aligned = self.recognizer.alignCrop(img, face_row)
        feat = self.recognizer.feature(aligned).flatten().astype(np.float32)
        norm = np.linalg.norm(feat)
        return feat / norm if norm > 0 else feat

    # ------------------------------------------------------------------ enroll / identify
    def enroll(self, name, info, img):
        """Add one photo of a person. Uses the largest face if several are visible."""
        faces = self.detect(img)
        if len(faces) == 0:
            raise ValueError("No face found in the photo.")
        face = max(faces, key=lambda f: f[2] * f[3])
        vec = self._embed(img, face)

        with self._connect() as conn:
            conn.execute(
                "INSERT INTO people (name, info) VALUES (?, ?) "
                "ON CONFLICT(name) DO UPDATE SET info = CASE WHEN excluded.info != '' "
                "THEN excluded.info ELSE people.info END",
                (name, info or ""),
            )
            person_id = conn.execute(
                "SELECT id FROM people WHERE name = ?", (name,)
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO embeddings (person_id, vec) VALUES (?, ?)",
                (person_id, vec.tobytes()),
            )
        self._reload_gallery()
        return len(faces)

    def identify(self, img):
        """Detect every face in the image and match each against the database."""
        self._refresh_if_changed()
        faces = self.detect(img)
        results = []
        for face in faces:
            x, y, w, h = [int(round(v)) for v in face[:4]]
            entry = {
                "box": [x, y, w, h],
                "detect_score": float(face[14]),
                "known": False,
                "name": "Unknown",
                "info": "",
                "score": 0.0,
            }
            if len(self._gallery) > 0:
                vec = self._embed(img, face)
                sims = self._gallery @ vec
                best_per_person = {}
                for pid, s in zip(self._owner_ids, sims):
                    if s > best_per_person.get(int(pid), -1.0):
                        best_per_person[int(pid)] = float(s)
                pid, score = max(best_per_person.items(), key=lambda kv: kv[1])
                entry["score"] = round(score, 4)
                # closest person even when below the threshold (used for threshold tuning)
                entry["best_name"] = self._people[pid][0]
                if score >= MATCH_THRESHOLD:
                    name, info = self._people[pid]
                    entry.update(known=True, name=name, info=info)
            results.append(entry)
        return results
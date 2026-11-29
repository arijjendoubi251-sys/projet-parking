"""
Parking Intelligent - Reconnaissance des plaques tunisiennes
Fichier unique : ouvrir dans Thonny puis F5.

Installation (Thonny > Tools > Manage packages) :
    opencv-python, rapidocr-onnxruntime, pillow, numpy
"""
import re
import sqlite3
import time
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox, simpledialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

try:
    import pytesseract
except Exception:
    pytesseract = None
try:
    from rapidocr_onnxruntime import RapidOCR
except Exception:
    RapidOCR = None

# ============================================================================
# CONFIGURATION
# ============================================================================
SOURCE_ENTREE = 0       # index camera, ou chemin d'une video (ex: "entree.mp4")
SOURCE_SORTIE = 0       # mettre 1 si vous avez une 2eme camera
CAPACITE = 30
DETECT_EVERY = 6        # detecter la voiture toutes les N images
AUTO_INTERVAL_SEC = 2.5 # frequence de verification en mode automatique
COOLDOWN_SEC = 6.0      # delai minimum entre 2 pointages de la meme plaque
VIEW_W, VIEW_H = 480, 300
DB_PATH = "parking.db"
FMT = "%Y-%m-%d %H:%M:%S"


def normaliser_plaque(texte):
    if not texte:
        return None
    nettoye = re.sub(r"\s+", " ", texte.strip().upper())
    return nettoye or None


# ============================================================================
# BASE DE DONNEES (Fonctionnalite 3)
# ============================================================================
def _conn():
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def init_db():
    with _conn() as c:
        c.execute(
            """CREATE TABLE IF NOT EXISTS pointages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plaque TEXT NOT NULL,
                entree TEXT NOT NULL,
                sortie TEXT,
                duree_sec INTEGER
            )"""
        )


def format_duree(sec):
    if sec is None:
        return ""
    h, m = divmod(sec // 60, 60)
    return f"{h}h {m:02d}min" if h else f"{m} min"


def entrer(plaque):
    plaque = normaliser_plaque(plaque)
    if not plaque:
        return False, "Plaque invalide."
    with _conn() as c:
        deja = c.execute(
            "SELECT id FROM pointages WHERE LOWER(plaque)=LOWER(?) AND sortie IS NULL",
            (plaque,),
        ).fetchone()
        if deja:
            return False, f"{plaque} est deja enregistre dans le parking."
        c.execute(
            "INSERT INTO pointages (plaque, entree) VALUES (?, ?)",
            (plaque, datetime.now().strftime(FMT)),
        )
    return True, f"Entree enregistree : {plaque}"


def sortir(plaque):
    plaque = normaliser_plaque(plaque)
    if not plaque:
        return False, "Plaque invalide."
    with _conn() as c:
        row = c.execute(
            "SELECT id, entree FROM pointages WHERE LOWER(plaque)=LOWER(?) AND sortie IS NULL "
            "ORDER BY id DESC LIMIT 1",
            (plaque,),
        ).fetchone()
        if not row:
            return False, f"Aucune entree trouvee pour {plaque}."
        now = datetime.now()
        duree = int((now - datetime.strptime(row["entree"], FMT)).total_seconds())
        c.execute(
            "UPDATE pointages SET sortie=?, duree_sec=? WHERE id=?",
            (now.strftime(FMT), duree, row["id"]),
        )
    return True, f"Sortie enregistree : {plaque} (duree {format_duree(duree)})"


def lister(recherche="", date=""):
    sql = "SELECT * FROM pointages WHERE LOWER(plaque) LIKE LOWER(?)"
    params = [f"%{recherche.strip()}%"]
    if date.strip():
        sql += " AND entree LIKE ?"
        params.append(f"{date.strip()}%")
    sql += " ORDER BY id DESC"
    with _conn() as c:
        return c.execute(sql, params).fetchall()


def stats():
    today = datetime.now().strftime("%Y-%m-%d")
    with _conn() as c:
        e = c.execute("SELECT COUNT(*) FROM pointages WHERE entree LIKE ?", (today + "%",)).fetchone()[0]
        s = c.execute("SELECT COUNT(*) FROM pointages WHERE sortie LIKE ?", (today + "%",)).fetchone()[0]
        p = c.execute("SELECT COUNT(*) FROM pointages WHERE sortie IS NULL").fetchone()[0]
    return e, s, max(CAPACITE - p, 0)


# ============================================================================
# DETECTION DE LA VOITURE (Fonctionnalite 1)
# ============================================================================
class CarDetector:
    def __init__(self):
        self.cascade = None
        if hasattr(cv2, "CascadeClassifier"):
            self.cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_russian_plate_number.xml"
            )

    def _find_plate(self, gray):
        if self.cascade is not None and not self.cascade.empty():
            p = self.cascade.detectMultiScale(gray, 1.1, 4, minSize=(60, 20))
            if len(p) > 0:
                return tuple(max(p, key=lambda r: r[2] * r[3]))
        blur = cv2.bilateralFilter(gray, 11, 17, 17)
        edges = cv2.Canny(blur, 30, 200)
        cnts, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        H, W = gray.shape
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:40]:
            x, y, w, h = cv2.boundingRect(c)
            if h and 2.0 < w / h < 6.0 and 0.05 * W < w < 0.5 * W and y > 0.3 * H:
                return (x, y, w, h)
        return None

    def detect(self, frame):
        """Retourne (x1, y1, x2, y2) de la zone vehicule estimee, ou None."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        plate = self._find_plate(gray)
        if plate is None:
            return None
        x, y, w, h = plate
        H, W = frame.shape[:2]
        cx = x + w // 2
        x1, x2 = max(cx - 2 * w, 0), min(cx + 2 * w, W)
        y1, y2 = max(y - 3 * h, 0), min(y + 2 * h, H)
        return (int(x1), int(y1), int(x2), int(y2))


# ============================================================================
# LECTURE DE LA PLAQUE (Fonctionnalite 2)
# Plaque tunisienne : [1-4 chiffres] تونس [1-3 chiffres]  ->  "1234 TUN 567"
# ============================================================================
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


class PlateReader:
    def __init__(self):
        self.rapid = RapidOCR() if RapidOCR is not None else None
        if self.rapid is None:
            if pytesseract is None:
                raise RuntimeError(
                    "Aucun OCR installe. Installez 'rapidocr-onnxruntime' "
                    "(Tools > Manage packages)."
                )
            pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

    def locate(self, car_img):
        gray = cv2.cvtColor(car_img, cv2.COLOR_BGR2GRAY)
        if hasattr(cv2, "CascadeClassifier"):
            cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_russian_plate_number.xml"
            )
            if not cascade.empty():
                found = cascade.detectMultiScale(gray, 1.1, 4, minSize=(60, 20))
                if len(found) > 0:
                    x, y, w, h = max(found, key=lambda p: p[2] * p[3])
                    return car_img[y : y + h, x : x + w]
        blur = cv2.bilateralFilter(gray, 11, 17, 17)
        edges = cv2.Canny(blur, 30, 200)
        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        h, w = gray.shape
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:40]:
            x, y, cw, ch = cv2.boundingRect(c)
            if ch == 0:
                continue
            ratio = cw / ch
            if 2.0 < ratio < 6.0 and 0.12 * w < cw < 0.7 * w and y > 0.4 * h:
                return car_img[y : y + ch, x : x + cw]
        x, y, cw, ch = int(0.2 * w), int(0.6 * h), int(0.6 * w), int(0.3 * h)
        return car_img[y : y + ch, x : x + cw]

    @staticmethod
    def preprocess(plate_img):
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return th

    def _rapid_runs(self, img):
        """OCR RapidOCR : retourne [(position_x, groupe_de_chiffres), ...]."""
        if max(img.shape[:2]) < 600:
            img = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        result, _ = self.rapid(img)
        found, pref = [], []
        for box, txt, _score in (result or []):
            runs = [
                (box[0][0] + k * 0.001, r)
                for k, r in enumerate(re.findall(r"\d+", txt))
            ]
            found += runs
            if runs and "تونس" in txt:
                pref = runs
        return pref or found

    def read(self, car_img):
        """Retourne le numero normalise (ex: '1234 TUN 567') ou None."""
        plate = self.locate(car_img)
        if plate.size == 0:
            return None
        proc = self.preprocess(plate)
        found = []
        if self.rapid is not None:
            found = self._rapid_runs(plate)
            if len(found) < 2:
                found = self._rapid_runs(car_img)
        else:
            cfg = "--psm 11 -c tessedit_char_whitelist=0123456789"
            d = pytesseract.image_to_data(
                proc, config=cfg, output_type=pytesseract.Output.DICT
            )
            for i, txt in enumerate(d["text"]):
                digits = "".join(ch for ch in txt if ch.isdigit())
                if digits:
                    found.append((d["left"][i], digits))
        found.sort()
        groups = [g for _, g in found]
        if len(groups) >= 2:
            # Format tunisien : [1-4 chiffres] تونس [1-3 chiffres]
            left, right = groups[0][:4], groups[-1][:3]
        elif len(groups) == 1 and len(groups[0]) >= 4:
            left, right = groups[0][:-3][:4], groups[0][-3:]
        else:
            return None
        if not left or not right:
            return None
        return normaliser_plaque(f"{left} TUN {right}")


detector = None
reader = None


def load_models():
    global detector, reader
    if detector is None:
        detector = CarDetector()
        reader = PlateReader()


# ============================================================================
# INTERFACE
# ============================================================================
class CameraPanel:
    _caps = {}

    def __init__(self, parent, titre, source, status_cb, auto_cb=None):
        self.source = source
        self.status_cb = status_cb
        self.auto_cb = auto_cb
        self.cap, self.static, self.frame = None, None, None
        self.box, self.plaque, self.count = None, None, 0
        self.last_auto_check = 0.0
        self.recent_plates = {}
        self.auto_var = tk.BooleanVar(value=False)
        self.tkimg = None

        self.frame_widget = tk.Frame(parent, bg="white", bd=1, relief="solid")
        tk.Label(
            self.frame_widget,
            text=titre,
            bg="#0b3d91",
            fg="white",
            font=("Segoe UI", 11, "bold"),
            anchor="w",
            padx=8,
        ).pack(fill="x")

        self.view = tk.Label(self.frame_widget, bg="black")
        self.view.pack()

        self.buttons = tk.Frame(self.frame_widget, bg="white")
        self.buttons.pack(fill="x", pady=(6, 2), padx=4)

        self.auto_bar = tk.Frame(self.frame_widget, bg="white")
        self.auto_bar.pack(fill="x", pady=(0, 6), padx=4)
        tk.Checkbutton(
            self.auto_bar,
            text="Pointage auto",
            variable=self.auto_var,
            bg="white",
            font=("Segoe UI", 9, "bold"),
            command=self._on_auto_toggle,
        ).pack(side="left")

        blank = ImageTk.PhotoImage(Image.new("RGB", (VIEW_W, VIEW_H), "black"))
        self.view.config(image=blank)
        self.view.image = blank

    def _on_auto_toggle(self):
        if self.auto_var.get() and self.frame is None:
            self.start()
        etat = "active" if self.auto_var.get() else "desactive"
        self.status_cb(f"Mode pointage auto {etat}.")

    def start(self):
        self.static = None
        if self.cap is None or not self.cap.isOpened():
            shared = CameraPanel._caps.get(self.source)
            if shared is not None and shared.isOpened():
                self.cap = shared
            else:
                self.cap = cv2.VideoCapture(self.source)
                CameraPanel._caps[self.source] = self.cap
            if not self.cap.isOpened():
                messagebox.showerror(
                    "Camera", f"Impossible d'ouvrir la source {self.source}"
                )
                self.cap = None

    def load_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.jpg *.jpeg *.png")]
        )
        if path:
            img = cv2.imread(path)
            if img is None:
                messagebox.showerror("Image", "Impossible de lire cette image.")
                return
            self.static = img
            self.box, self.plaque = None, None
            self.last_auto_check = 0.0

    def tick(self):
        if self.static is not None:
            frame = self.static.copy()
        elif self.cap is not None and self.cap.isOpened():
            ok, frame = self.cap.read()
            if not ok:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                return
        else:
            return

        self.frame = frame.copy()
        self.count += 1
        if detector and self.count % DETECT_EVERY == 0:
            self.box = detector.detect(frame)

        if self.box:
            x1, y1, x2, y2 = self.box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 3)
            if self.plaque:
                cv2.putText(
                    frame,
                    f"Plaque: {self.plaque}",
                    (x1, max(y2 + 28, 30)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2,
                )

        img = cv2.cvtColor(
            cv2.resize(frame, (VIEW_W, VIEW_H)), cv2.COLOR_BGR2RGB
        )
        self.tkimg = ImageTk.PhotoImage(Image.fromarray(img))
        self.view.config(image=self.tkimg)

        if self.auto_var.get() and self.auto_cb is not None:
            now = time.monotonic()
            if now - self.last_auto_check >= AUTO_INTERVAL_SEC:
                self.last_auto_check = now
                plaque = self.capture_and_read(silent_no_car=True)
                if plaque:
                    last_seen = self.recent_plates.get(plaque, 0.0)
                    if now - last_seen >= COOLDOWN_SEC:
                        self.recent_plates[plaque] = now
                        self.auto_cb(plaque)

    def capture_and_read(self, silent_no_car=False):
        if self.frame is None:
            if not silent_no_car:
                self.status_cb(
                    "Aucune image : demarrez la camera ou chargez une image."
                )
            return None
        load_models()
        box = detector.detect(self.frame)
        if box is None:
            self.box = None
            if not silent_no_car:
                self.status_cb("Aucune voiture detectee.")
            return None
        self.box = box
        x1, y1, x2, y2 = box
        plaque = reader.read(self.frame[y1:y2, x1:x2])
        self.plaque = plaque
        if plaque is None:
            if not silent_no_car:
                self.status_cb("Voiture detectee mais plaque illisible.")
        else:
            self.status_cb(f"Plaque detectee : {plaque}")
        return plaque

    @classmethod
    def release_all(cls):
        for cap in cls._caps.values():
            try:
                if cap is not None and cap.isOpened():
                    cap.release()
            except Exception:
                pass
        cls._caps.clear()


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Parking Intelligent - Monitoring / Gestion du Parking")
        self.geometry("1150x780")
        self.configure(bg="#eef3fb")
        init_db()
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        tk.Label(
            self,
            text="Monitoring / Gestion du Parking",
            bg="#eef3fb",
            font=("Segoe UI", 16, "bold"),
        ).pack(anchor="w", padx=15, pady=8)

        top = tk.Frame(self, bg="#eef3fb")
        top.pack(fill="x", padx=15)

        self.cam_in = CameraPanel(
            top,
            "Camera Entree",
            SOURCE_ENTREE,
            self.set_status,
            auto_cb=self._auto_entree,
        )
        self.cam_out = CameraPanel(
            top,
            "Camera Sortie",
            SOURCE_SORTIE,
            self.set_status,
            auto_cb=self._auto_sortie,
        )
        self.cam_in.frame_widget.grid(row=0, column=0, padx=5)
        self.cam_out.frame_widget.grid(row=0, column=1, padx=5)

        for cam, txt, color, action in (
            (self.cam_in, "Pointer Entree", "#2e9e3e", self.pointer_entree),
            (self.cam_out, "Pointer Sortie", "#d62f2f", self.pointer_sortie),
        ):
            tk.Button(
                cam.buttons,
                text="Demarrer",
                command=cam.start,
                bg="#1a56db",
                fg="white",
            ).pack(side="left", padx=4)
            tk.Button(
                cam.buttons, text="Image", command=cam.load_image
            ).pack(side="left", padx=4)
            tk.Button(
                cam.buttons,
                text="Capturer",
                command=cam.capture_and_read,
            ).pack(side="left", padx=4)
            tk.Button(
                cam.buttons,
                text=txt,
                command=action,
                bg=color,
                fg="white",
            ).pack(side="left", padx=4)

        res = tk.Frame(
            top, bg="white", bd=1, relief="solid", padx=15, pady=10
        )
        res.grid(row=0, column=2, padx=8, sticky="n")
        tk.Label(
            res, text="Resume du Parking", bg="white", font=("Segoe UI", 11, "bold")
        ).pack()
        self.v_in, self.v_out, self.v_free = (
            tk.StringVar(),
            tk.StringVar(),
            tk.StringVar(),
        )
        for lbl, var in (
            ("Entrees (aujourd'hui)", self.v_in),
            ("Sorties (aujourd'hui)", self.v_out),
            ("Places Disponibles", self.v_free),
        ):
            tk.Label(res, text=lbl, bg="white").pack(pady=(10, 0))
            tk.Label(
                res, textvariable=var, bg="white", font=("Segoe UI", 18, "bold")
            ).pack()

        bar = tk.Frame(self, bg="#eef3fb")
        bar.pack(fill="x", padx=15, pady=(12, 0))
        tk.Label(
            bar,
            text="Historique des Pointages",
            bg="#eef3fb",
            font=("Segoe UI", 12, "bold"),
        ).pack(side="left")
        self.search, self.date_f = tk.StringVar(), tk.StringVar()
        tk.Entry(bar, textvariable=self.date_f, width=12).pack(
            side="right", padx=4
        )
        tk.Label(bar, text="Date (AAAA-MM-JJ):", bg="#eef3fb").pack(side="right")
        tk.Entry(bar, textvariable=self.search, width=18).pack(
            side="right", padx=8
        )
        tk.Label(bar, text="Plaque:", bg="#eef3fb").pack(side="right")
        self.search.trace_add("write", lambda *_: self.refresh())
        self.date_f.trace_add("write", lambda *_: self.refresh())

        cols = ("#", "Date", "Immatriculation", "Entree", "Sortie", "Duree", "Statut")
        self.table = ttk.Treeview(self, columns=cols, show="headings", height=8)
        for c in cols:
            self.table.heading(c, text=c)
            self.table.column(
                c, width=60 if c == "#" else 140, anchor="center"
            )
        self.table.pack(fill="both", expand=True, padx=15, pady=6)

        self.status = tk.StringVar(value="Pret.")
        tk.Label(
            self, textvariable=self.status, anchor="w", bg="#dde6f5"
        ).pack(fill="x", side="bottom")

        self.refresh()
        self.loop()

    def on_close(self):
        CameraPanel.release_all()
        self.destroy()

    def report_callback_exception(self, exc, val, tb):
        messagebox.showerror("Erreur", f"{exc.__name__}: {val}")

    def set_status(self, msg):
        self.status.set(f"[{datetime.now():%H:%M:%S}] {msg}")

    def loop(self):
        self.cam_in.tick()
        self.cam_out.tick()
        self.after(30, self.loop)

    def _auto_entree(self, plaque):
        ok, msg = entrer(plaque)
        if ok:
            self.set_status(f"[AUTO] {msg}")
            self.refresh()

    def _auto_sortie(self, plaque):
        ok, msg = sortir(plaque)
        if ok:
            self.set_status(f"[AUTO] {msg}")
            self.refresh()

    def _plaque_confirmee(self, cam):
        plaque = cam.capture_and_read()
        if plaque is None:
            messagebox.showinfo("Pointage", self.status.get())
            return None
        rep = simpledialog.askstring(
            "Plaque detectee",
            "Verifiez / corrigez la plaque :",
            initialvalue=plaque,
        )
        return normaliser_plaque(rep)

    def pointer_entree(self):
        plaque = self._plaque_confirmee(self.cam_in)
        if plaque:
            _, msg = entrer(plaque)
            self.set_status(msg)
            self.refresh()

    def pointer_sortie(self):
        plaque = self._plaque_confirmee(self.cam_out)
        if plaque:
            _, msg = sortir(plaque)
            self.set_status(msg)
            self.refresh()

    def refresh(self):
        for i in self.table.get_children():
            self.table.delete(i)
        for r in lister(self.search.get(), self.date_f.get()):
            date, h_in = r["entree"].split(" ")
            h_out = r["sortie"].split(" ")[1] if r["sortie"] else "-"
            statut = "Termine" if r["sortie"] else "En cours"
            self.table.insert(
                "",
                "end",
                values=(
                    r["id"],
                    date,
                    r["plaque"],
                    h_in,
                    h_out,
                    format_duree(r["duree_sec"]),
                    statut,
                ),
            )
        e, s, libres = stats()
        self.v_in.set(str(e))
        self.v_out.set(str(s))
        self.v_free.set(f"{libres} / {CAPACITE}")


if __name__ == "__main__":
    App().mainloop()
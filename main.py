# -*- coding: utf-8 -*-
"""
EYE MOUSE v5 - Multi-schermo con calibrazione visiva a 5 punti.

La calibrazione mostra un mirino DIRETTAMENTE sullo schermo da calibrare
(a tutto schermo) cosi' l'utente guarda davvero quel punto.
5 punti: 4 angoli + centro.
"""
import cv2
import numpy as np
import mediapipe as mp
import pyautogui
from collections import deque
import functools, threading, time, json, os, sys

pyautogui.FAILSAFE = False   # disabilitato: il clip per monitor previene gli angoli
pyautogui.PAUSE    = 0

# -----------------------------------------------
#  PARAMETRI
# -----------------------------------------------
KALMAN_Q        = 1e-4
KALMAN_R        = 1e-2
BLINK_FRAMES    = 3
BLINK_THR_RATIO = 0.65
DOUBLE_BLINK_MS = 400
ROI_PAD         = 60
SWITCH_HYSTERESIS = 6     # frame ~100ms
CAL_SAMPLES     = 60      # frame per punto di calibrazione
CAL_COUNTDOWN   = 90      # frame di attesa prima della raccolta (1.5s) — tempo per posizionarsi

# Landmark
NOSE_TIP        = 1
L_IRIS          = 468;  R_IRIS = 473
L_V1_T, L_V1_B = 159, 145
L_V2_T, L_V2_B = 158, 153
L_H_L,  L_H_R  = 33,  133
EYE_LANDMARKS   = [33,133,159,145,158,153,362,263,386,374,385,380,468,473]

# 5 punti di calibrazione come frazioni (x, y) dello schermo
# Il mirino appare qui sullo schermo da calibrare
CAL_POINTS = [
    (0.5,  0.5),   # 0 - centro
    (0.1,  0.1),   # 1 - alto sinistra
    (0.9,  0.1),   # 2 - alto destra
    (0.1,  0.9),   # 3 - basso sinistra
    (0.9,  0.9),   # 4 - basso destra
]
CAL_POINT_NAMES = ["centro", "alto-sx", "alto-dx", "basso-sx", "basso-dx"]

# -----------------------------------------------
#  RILEVAMENTO SCHERMI
# -----------------------------------------------
def _detect_monitors():
    try:
        from screeninfo import get_monitors
        mons = sorted(get_monitors(), key=lambda m: m.y)
        print("[OK] Schermi (screeninfo):")
        for m in mons: print(f"     {m.name}  {m.width}x{m.height}  @({m.x},{m.y})")
        return mons
    except ImportError:
        pass
    try:
        import ctypes, ctypes.wintypes
        raw = []
        def _cb(hM, hD, pR, _):
            r = pR.contents
            raw.append((r.left, r.top, r.right-r.left, r.bottom-r.top)); return 1
        PFN = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_ulong, ctypes.c_ulong,
                                  ctypes.POINTER(ctypes.wintypes.RECT), ctypes.c_double)
        ctypes.windll.user32.EnumDisplayMonitors(None, None, PFN(_cb), 0)
        raw = sorted(raw, key=lambda m: m[1])
        print(f"[OK] Schermi (ctypes): {raw}")
        class M:
            def __init__(self,x,y,w,h,n): self.x=x;self.y=y;self.width=w;self.height=h;self.name=n
        return [M(*r, f"Monitor-{i}") for i,r in enumerate(raw)]
    except Exception as e:
        print(f"[!] ctypes: {e}")
    sw,sh = pyautogui.size()
    class M:
        def __init__(self,x,y,w,h,n): self.x=x;self.y=y;self.width=w;self.height=h;self.name=n
    print("[!] Fallback: schermo diviso. Installa screeninfo.")
    return [M(0,0,sw,sh//2,"Monitor-top"), M(0,sh//2,sw,sh//2,"Laptop-bottom")]

_mons      = _detect_monitors()
MON_TOP    = _mons[0]
MON_BOTTOM = _mons[1] if len(_mons) >= 2 else _mons[0]

# -----------------------------------------------
#  PROFILI
# -----------------------------------------------
PROFILE_DIR   = os.path.dirname(os.path.abspath(__file__))
PROFILE_PATHS = {
    "top":    os.path.join(PROFILE_DIR, "eye_mouse_profile_top.json"),
    "bottom": os.path.join(PROFILE_DIR, "eye_mouse_profile_bottom.json"),
}

def load_profile(sid):
    p = PROFILE_PATHS[sid]
    if os.path.exists(p):
        try:
            with open(p) as f: data = json.load(f)
            print(f"[OK] Profilo '{sid}' caricato.")
            return data
        except Exception as e: print(f"[!] Profilo '{sid}': {e}")
    return None

def save_profile(sid, sc):
    data = {k: sc[k] for k in
            ["cal_eye_x","cal_eye_y","cal_screen_x","cal_screen_y",
             "ear_open","nose_thr"]}
    data["saved_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    try:
        with open(PROFILE_PATHS[sid], "w") as f: json.dump(data, f, indent=2)
        print(f"[OK] Profilo '{sid}' salvato.")
    except Exception as e: print(f"[!] Salvataggio '{sid}': {e}")

def delete_profile(sid):
    p = PROFILE_PATHS[sid]
    if os.path.exists(p): os.remove(p); print(f"[OK] '{sid}' eliminato.")
    else: print(f"[!] Nessun profilo '{sid}'.")

# -----------------------------------------------
#  MEDIAPIPE
# -----------------------------------------------
mp_face   = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(max_num_faces=1, refine_landmarks=True,
                              min_detection_confidence=0.6,
                              min_tracking_confidence=0.6)

# -----------------------------------------------
#  KALMAN
# -----------------------------------------------
class KalmanMouse:
    def __init__(self):
        self.kf = cv2.KalmanFilter(4,2)
        dt=1.0
        self.kf.transitionMatrix  = np.array([[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]],np.float32)
        self.kf.measurementMatrix = np.array([[1,0,0,0],[0,1,0,0]],np.float32)
        q=KALMAN_Q
        self.kf.processNoiseCov   = np.eye(4,dtype=np.float32)*q
        self.kf.processNoiseCov[2,2]=q*10; self.kf.processNoiseCov[3,3]=q*10
        self.kf.measurementNoiseCov=np.eye(2,dtype=np.float32)*KALMAN_R
        self.kf.errorCovPost=np.eye(4,dtype=np.float32)
        self.initialized=False
    def update(self,x,y):
        m=np.array([[np.float32(x)],[np.float32(y)]])
        if not self.initialized:
            self.kf.statePre=np.array([[x],[y],[0],[0]],np.float32)
            self.kf.statePost=np.array([[x],[y],[0],[0]],np.float32)
            self.initialized=True
        self.kf.predict(); e=self.kf.correct(m)
        return float(e[0,0]),float(e[1,0])
    def reset(self): self.initialized=False

# -----------------------------------------------
#  THREAD ELABORAZIONE
# -----------------------------------------------
class ProcessingThread(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.queue=deque(maxlen=2); self.result=None
        self.lock=threading.Lock(); self.running=True
    def push(self,f): self.queue.append(f)
    def get(self):
        with self.lock: return self.result
    def stop(self): self.running=False
    def run(self):
        last_roi=None
        while self.running:
            if not self.queue: time.sleep(0.001); continue
            frame=self.queue.pop()
            ih_f,iw_f=frame.shape[:2]
            res=None; roi_offset=(0,0); iw=iw_f; ih=ih_f
            if last_roi:
                x1,y1,x2,y2=last_roi
                crop=frame[y1:y2,x1:x2]
                if crop.size>0:
                    rc=face_mesh.process(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))
                    if rc.multi_face_landmarks:
                        res=rc; roi_offset=(x1,y1); iw=x2-x1; ih=y2-y1
            if res is None or not res.multi_face_landmarks:
                res=face_mesh.process(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                roi_offset=(0,0); iw=iw_f; ih=ih_f; last_roi=None
            if res and res.multi_face_landmarks:
                lm=res.multi_face_landmarks[0].landmark
                xs=[lm[i].x*iw+roi_offset[0] for i in EYE_LANDMARKS]
                ys=[lm[i].y*ih+roi_offset[1] for i in EYE_LANDMARKS]
                x1=max(0,int(min(xs))-ROI_PAD); y1=max(0,int(min(ys))-ROI_PAD)
                x2=min(iw_f,int(max(xs))+ROI_PAD); y2=min(ih_f,int(max(ys))+ROI_PAD)
                last_roi=(x1,y1,x2,y2)
                def lx(i): return (lm[i].x*iw+roi_offset[0])/iw_f
                def ly(i): return (lm[i].y*ih+roi_offset[1])/ih_f
                raw_x=(lx(L_IRIS)+lx(R_IRIS))/2; raw_y=(ly(L_IRIS)+ly(R_IRIS))/2
                nose_y=ly(NOSE_TIP)
                A=abs(ly(L_V1_T)-ly(L_V1_B)); B=abs(ly(L_V2_T)-ly(L_V2_B))
                C=abs(lx(L_H_L)-lx(L_H_R))
                ear=(A+B)/(2*C) if C>1e-6 else 1.0
                pts={L_IRIS:(int(lx(L_IRIS)*iw_f),int(ly(L_IRIS)*ih_f)),
                     R_IRIS:(int(lx(R_IRIS)*iw_f),int(ly(R_IRIS)*ih_f))}
                with self.lock: self.result=(raw_x,raw_y,ear,nose_y,pts)
            else:
                with self.lock: self.result=None
                last_roi=None

# -----------------------------------------------
#  FINESTRA DI CALIBRAZIONE (sullo schermo target)
# -----------------------------------------------
class CalibrationOverlay:
    """
    Finestra nera a tutto schermo sul monitor da calibrare.
    Mostra il mirino nel punto corretto e una barra di progresso.
    """
    WIN = "EyeMouse_CAL_OVERLAY"

    def __init__(self, mon):
        self.mon = mon
        self.w   = mon.width
        self.h   = mon.height
        self.visible = False

    def show(self):
        if not self.visible:
            cv2.namedWindow(self.WIN, cv2.WINDOW_NORMAL)
            cv2.moveWindow(self.WIN, self.mon.x, self.mon.y)
            cv2.setWindowProperty(self.WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            self.visible = True

    def hide(self):
        if self.visible:
            cv2.destroyWindow(self.WIN)
            self.visible = False

    def draw(self, point_idx, phase, progress):
        """
        point_idx : indice in CAL_POINTS
        phase     : 'countdown' | 'collecting'
        progress  : 0.0-1.0
        """
        img = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        fx, fy = CAL_POINTS[point_idx]
        px = int(fx * self.w)
        py = int(fy * self.h)

        # Cerchi animati attorno al mirino
        r_outer = 40 + int(10 * np.sin(time.time()*4))
        cv2.circle(img, (px,py), r_outer, (40,40,40), 2)
        cv2.circle(img, (px,py), 20, (0,180,255), 2)
        cv2.circle(img, (px,py),  4, (0,220,255), -1)
        cv2.drawMarker(img, (px,py), (0,255,255), cv2.MARKER_CROSS, 30, 1)

        # Numero punto e nome
        name = CAL_POINT_NAMES[point_idx]
        cv2.putText(img, f"{point_idx+1}/{len(CAL_POINTS)}  {name}",
                    (px-80, py-55), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180,180,180), 2)

        # Barra progresso sotto il mirino
        bar_w = 200; bar_x = px - bar_w//2; bar_y = py + 50
        cv2.rectangle(img, (bar_x,bar_y),(bar_x+bar_w,bar_y+14),(60,60,60),-1)
        fill = int(progress * bar_w)
        color = (0,140,255) if phase=='countdown' else (0,255,140)
        cv2.rectangle(img, (bar_x,bar_y),(bar_x+fill,bar_y+14),color,-1)

        label = "Preparati..." if phase=='countdown' else "Raccolta"
        cv2.putText(img, label, (bar_x, bar_y+32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160,160,160), 1)

        # Istruzione in basso
        cv2.putText(img, "Tieni lo sguardo fisso sul mirino",
                    (self.w//2-200, self.h-30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100,100,100), 1)

        cv2.imshow(self.WIN, img)
        cv2.waitKey(1)

# -----------------------------------------------
#  STATO PER SCHERMO
# -----------------------------------------------
def make_screen_state():
    return {
        "calibrated":   False,
        # calibrazione: lista di coppie (eye_x, eye_y) per ogni punto
        # e le corrispondenti coordinate schermo
        "cal_eye_x":    [],   # eye_x misurati per ogni punto
        "cal_eye_y":    [],   # eye_y misurati per ogni punto
        "cal_screen_x": [],   # screen_x target per ogni punto
        "cal_screen_y": [],   # screen_y target per ogni punto
        # matrice di trasformazione affine (calcolata dopo calibrazione)
        "affine_M":     None,
        # blink
        "ear_open":     0.28,
        "ear_thr":      0.18,
        # switch
        "nose_thr":     0.42,
        # kalman
        "kalman":       KalmanMouse(),
    }

SCREENS = {"top": make_screen_state(), "bottom": make_screen_state()}

def _build_affine(sc):
    """
    Invece della trasformazione affine classica (instabile con range oculari piccoli),
    calcola separatamente:
      - centro oculare (media dei 5 punti ponderata per distanza dal centro schermo)
      - scale_x: pixels schermo per unita' eye_x  (dai punti sx/dx)
      - scale_y: pixels schermo per unita' eye_y  (dai punti alto/basso)
    Questo e' robusto anche quando il range oculare e' piccolo (0.03 unita').
    """
    ex = np.array(sc["cal_eye_x"])
    ey = np.array(sc["cal_eye_y"])
    sx = np.array(sc["cal_screen_x"], dtype=np.float64)
    sy = np.array(sc["cal_screen_y"], dtype=np.float64)

    # Centro: punto con screen piu' vicino al centro del monitor
    # (indice 0 per convenzione = punto centro della calibrazione)
    cx_eye = ex[0];  cy_eye = ey[0]
    cx_scr = sx[0];  cy_scr = sy[0]

    # Scale X: regressione lineare tra delta_eye_x e delta_screen_x
    dex = ex - cx_eye;  dsx = sx - cx_scr
    dey = ey - cy_eye;  dsy = sy - cy_scr

    # Evita divisione per zero se range e' troppo piccolo
    # Usa solo punti con |delta_eye| > soglia
    MIN_EYE_RANGE = 0.005

    valid_x = np.abs(dex) > MIN_EYE_RANGE
    valid_y = np.abs(dey) > MIN_EYE_RANGE

    if valid_x.sum() >= 2:
        scale_x = float(np.median(dsx[valid_x] / dex[valid_x]))
    else:
        # Fallback: stima dal range totale
        rx = np.ptp(ex) if np.ptp(ex) > MIN_EYE_RANGE else 0.04
        scale_x = np.ptp(sx) / rx
        print(f"[WARN] Range X troppo piccolo ({np.ptp(ex):.4f}), uso scale_x={scale_x:.0f}")

    if valid_y.sum() >= 2:
        scale_y = float(np.median(dsy[valid_y] / dey[valid_y]))
    else:
        ry = np.ptp(ey) if np.ptp(ey) > MIN_EYE_RANGE else 0.04
        scale_y = np.ptp(sy) / ry
        print(f"[WARN] Range Y troppo piccolo ({np.ptp(ey):.4f}), uso scale_y={scale_y:.0f}")

    sc["affine_M"] = {
        "cx_eye": cx_eye, "cy_eye": cy_eye,
        "cx_scr": cx_scr, "cy_scr": cy_scr,
        "scale_x": scale_x, "scale_y": scale_y,
    }
    print(f"  Mappatura: centro_eye=({cx_eye:.4f},{cy_eye:.4f})"
          f"  scale=({scale_x:.0f},{scale_y:.0f}) px/unit")

def eye_to_screen(ex, ey, sid):
    sc  = SCREENS[sid]
    mon = MON_TOP if sid=="top" else MON_BOTTOM
    M   = sc["affine_M"]
    if M is None:
        return float(mon.x + mon.width/2), float(mon.y + mon.height/2)

    sx = M["cx_scr"] + (ex - M["cx_eye"]) * M["scale_x"]
    sy = M["cy_scr"] + (ey - M["cy_eye"]) * M["scale_y"]

    # Clip rigoroso dentro il monitor attivo
    sx = float(np.clip(sx, mon.x, mon.x + mon.width  - 1))
    sy = float(np.clip(sy, mon.y, mon.y + mon.height - 1))
    return sx, sy

def _apply_profile(sid, data):
    sc = SCREENS[sid]
    sc["cal_eye_x"]    = data.get("cal_eye_x", [])
    sc["cal_eye_y"]    = data.get("cal_eye_y", [])
    sc["cal_screen_x"] = data.get("cal_screen_x", [])
    sc["cal_screen_y"] = data.get("cal_screen_y", [])
    sc["ear_open"]     = data.get("ear_open", 0.28)
    sc["ear_thr"]      = sc["ear_open"] * BLINK_THR_RATIO
    sc["nose_thr"]     = data.get("nose_thr", 0.42)
    if len(sc["cal_eye_x"]) >= 3:
        _build_affine(sc)
        sc["calibrated"] = True
    sc["kalman"].reset()

for _sid in ("top","bottom"):
    _p = load_profile(_sid)
    if _p: _apply_profile(_sid, _p)

# -----------------------------------------------
#  SWITCH SCHERMO
# -----------------------------------------------
G = {
    "active_screen":  "bottom",
    "switch_counter": 0,
    "pending_screen": None,
    "blink_cnt":      0,
    "click_cool":     0,
    "last_blink_t":   0.0,
    # stato calibrazione
    "cal_sid":        None,    # schermo in calibrazione
    "cal_pt_idx":     0,       # punto corrente
    "cal_phase":      None,    # 'countdown'|'collecting'|None
    "cal_frame_cnt":  0,
    "cal_buf_x":      [],
    "cal_buf_y":      [],
    "cal_ear_buf":    [],
    "cal_nose_buf":   [],
    "overlay":        None,
}

def update_screen_switch(nose_y):
    thr = (SCREENS["top"]["nose_thr"] + SCREENS["bottom"]["nose_thr"]) / 2
    wanted = "top" if nose_y < thr else "bottom"
    if wanted != G["active_screen"]:
        if G["pending_screen"] == wanted:
            G["switch_counter"] += 1
            if G["switch_counter"] >= SWITCH_HYSTERESIS:
                G["active_screen"]  = wanted
                G["switch_counter"] = 0
                G["pending_screen"] = None
                SCREENS[wanted]["kalman"].reset()
                lbl = "MONITOR (sopra)" if wanted=="top" else "LAPTOP (sotto)"
                print(f">> Schermo: {lbl}")
        else:
            G["pending_screen"]  = wanted
            G["switch_counter"]  = 1
    else:
        G["pending_screen"]  = None
        G["switch_counter"]  = 0

# -----------------------------------------------
#  CALIBRAZIONE
# -----------------------------------------------
def start_calibration(sid):
    mon = MON_TOP if sid=="top" else MON_BOTTOM
    sc  = SCREENS[sid]
    # Reset stato calibrazione
    sc["cal_eye_x"]=[]; sc["cal_eye_y"]=[]
    sc["cal_screen_x"]=[]; sc["cal_screen_y"]=[]
    sc["calibrated"]=False; sc["affine_M"]=None
    G["cal_sid"]      = sid
    G["cal_pt_idx"]   = 0
    G["cal_phase"]    = "countdown"
    G["cal_frame_cnt"]= 0
    G["cal_buf_x"]    = []; G["cal_buf_y"] = []
    G["cal_ear_buf"]  = []; G["cal_nose_buf"] = []
    # Crea overlay sul monitor target
    G["overlay"] = CalibrationOverlay(mon)
    G["overlay"].show()
    lbl = "MONITOR" if sid=="top" else "LAPTOP"
    print(f"\n>> Calibrazione {lbl} avviata.")
    print(f"   Guarda il mirino che appare sullo schermo {lbl}.")
    print(f"   La raccolta parte automaticamente dopo il conto alla rovescia.")
    print(f"   Stai fermo durante la raccolta (barra verde).")

def cal_tick(raw_x, raw_y, ear, nose_y):
    """Chiamata ogni frame durante la calibrazione."""
    sid  = G["cal_sid"]
    if sid is None: return
    sc   = SCREENS[sid]
    mon  = MON_TOP if sid=="top" else MON_BOTTOM
    pt   = G["cal_pt_idx"]
    fx,fy= CAL_POINTS[pt]
    G["cal_frame_cnt"] += 1

    if G["cal_phase"] == "countdown":
        progress = G["cal_frame_cnt"] / CAL_COUNTDOWN
        G["overlay"].draw(pt, "countdown", progress)
        if G["cal_frame_cnt"] >= CAL_COUNTDOWN:
            G["cal_phase"]     = "collecting"
            G["cal_frame_cnt"] = 0
            G["cal_buf_x"]     = []; G["cal_buf_y"] = []
            G["cal_ear_buf"]   = []; G["cal_nose_buf"] = []

    elif G["cal_phase"] == "collecting":
        G["cal_buf_x"].append(raw_x); G["cal_buf_y"].append(raw_y)
        G["cal_ear_buf"].append(ear)
        if nose_y is not None: G["cal_nose_buf"].append(nose_y)
        progress = len(G["cal_buf_x"]) / CAL_SAMPLES
        G["overlay"].draw(pt, "collecting", progress)

        if len(G["cal_buf_x"]) >= CAL_SAMPLES:
            # Salva media del punto
            ex_ = float(np.mean(G["cal_buf_x"]))
            ey_ = float(np.mean(G["cal_buf_y"]))
            ear_= float(np.mean(G["cal_ear_buf"]))
            nos_= float(np.mean(G["cal_nose_buf"])) if G["cal_nose_buf"] else sc["nose_thr"]
            # Coordinate schermo corrispondenti
            sx_ = mon.x + fx * mon.width
            sy_ = mon.y + fy * mon.height
            sc["cal_eye_x"].append(ex_); sc["cal_eye_y"].append(ey_)
            sc["cal_screen_x"].append(sx_); sc["cal_screen_y"].append(sy_)
            sc["ear_buf_accum"] = sc.get("ear_buf_accum",[]) + [ear_]
            sc["nose_buf_accum"]= sc.get("nose_buf_accum",[]) + [nos_]
            print(f"  [pt {pt+1}/{len(CAL_POINTS)}] {CAL_POINT_NAMES[pt]}:"
                  f" eye=({ex_:.4f},{ey_:.4f})  screen=({int(sx_)},{int(sy_)})")

            G["cal_pt_idx"] += 1
            if G["cal_pt_idx"] >= len(CAL_POINTS):
                # Calibrazione completa
                sc["ear_open"] = float(np.mean(sc.get("ear_buf_accum",[]))) if sc.get("ear_buf_accum") else 0.28
                sc["ear_thr"]  = sc["ear_open"] * BLINK_THR_RATIO
                sc["nose_thr"] = float(np.mean(sc.get("nose_buf_accum",[]))) if sc.get("nose_buf_accum") else 0.42
                sc.pop("ear_buf_accum",None); sc.pop("nose_buf_accum",None)
                _build_affine(sc)
                sc["calibrated"] = True
                sc["kalman"].reset()
                G["cal_sid"]   = None
                G["cal_phase"] = None
                G["overlay"].hide()
                G["overlay"]   = None
                lbl = "MONITOR" if sid=="top" else "LAPTOP"
                print(f"\n[OK] {lbl} calibrato con {len(sc['cal_eye_x'])} punti!")
                print(f"     nose_thr={sc['nose_thr']:.4f}  EAR={sc['ear_open']:.3f}")
                print(f"     Premi [S] per salvare.")
            else:
                # Prossimo punto
                G["cal_phase"]     = "countdown"
                G["cal_frame_cnt"] = 0
                G["cal_buf_x"]=[]; G["cal_buf_y"]=[]
                next_name = CAL_POINT_NAMES[G["cal_pt_idx"]]
                print(f"  Prossimo punto: {next_name} ...")

def abort_calibration():
    if G["overlay"]: G["overlay"].hide()
    G["cal_sid"]=None; G["cal_phase"]=None; G["overlay"]=None
    print(">> Calibrazione annullata.")

# -----------------------------------------------
#  MAIN
# -----------------------------------------------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 60)

WIN_NAME = "Eye Mouse v5  [1]=cal.laptop [2]=cal.monitor [ESC]=annulla [S]=salva [Q]=esci"

proc = ProcessingThread()
proc.start()

print("\n" + "="*62)
print("  EYE MOUSE v5 - Multi-schermo / Calibrazione 5 punti visiva")
print("="*62)
print(f"  Monitor (sopra): {MON_TOP.name}  {MON_TOP.width}x{MON_TOP.height}  @({MON_TOP.x},{MON_TOP.y})")
print(f"  Laptop  (sotto): {MON_BOTTOM.name}  {MON_BOTTOM.width}x{MON_BOTTOM.height}  @({MON_BOTTOM.x},{MON_BOTTOM.y})")
print()
print("  [1]  calibra LAPTOP  (mirino appare sul laptop)")
print("  [2]  calibra MONITOR (mirino appare sul monitor)")
print("  [ESC] annulla calibrazione in corso")
print("  [S]  salva profili  |  [D] elimina  |  [R] reset  |  [Q] esci")
print()

both = SCREENS["top"]["calibrated"] and SCREENS["bottom"]["calibrated"]
if both:   print(">> Profili caricati. Pronto al tracking.")
elif SCREENS["bottom"]["calibrated"]: print(">> Laptop OK. Premi [2] per monitor.")
elif SCREENS["top"]["calibrated"]:    print(">> Monitor OK. Premi [1] per laptop.")
else:      print(">> Premi [1] per calibrare LAPTOP, poi [2] per MONITOR.")

cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)

while cap.isOpened():
    if cv2.getWindowProperty(WIN_NAME, cv2.WND_PROP_VISIBLE) < 1:
        break
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame,1)
    ih,iw = frame.shape[:2]

    proc.push(frame.copy())
    result = proc.get()

    raw_x=raw_y=nose_y=None; ear=1.0; lm_pts={}

    if result:
        raw_x,raw_y,ear,nose_y,lm_pts = result
        sc_active = SCREENS[G["active_screen"]]

        # ---- CALIBRAZIONE ----
        if G["cal_sid"] is not None:
            cal_tick(raw_x, raw_y, ear, nose_y)
        else:
            # ---- SWITCH ----
            both_cal = SCREENS["top"]["calibrated"] and SCREENS["bottom"]["calibrated"]
            if both_cal and nose_y is not None:
                update_screen_switch(nose_y)

            # ---- BLINK ----
            if ear < sc_active["ear_thr"]:
                G["blink_cnt"] += 1
            else:
                if G["blink_cnt"]>=BLINK_FRAMES and sc_active["calibrated"] and G["click_cool"]==0:
                    now=time.time(); dt=(now-G["last_blink_t"])*1000
                    if dt<DOUBLE_BLINK_MS:
                        pyautogui.rightClick()
                        cv2.putText(frame,"RIGHT CLICK",(iw//2-60,55),cv2.FONT_HERSHEY_SIMPLEX,1.0,(255,80,0),3)
                        print("[click destro]")
                    else:
                        pyautogui.click()
                        cv2.putText(frame,"CLICK",(iw//2-35,55),cv2.FONT_HERSHEY_SIMPLEX,1.1,(0,80,255),3)
                    G["last_blink_t"]=now; G["click_cool"]=25
                G["blink_cnt"]=0
            if G["click_cool"]>0: G["click_cool"]-=1

            # ---- TRACKING ----
            active = G["active_screen"]
            if SCREENS[active]["calibrated"]:
                tx,ty = eye_to_screen(raw_x, raw_y, active)
                kx,ky = SCREENS[active]["kalman"].update(tx, ty)
                pyautogui.moveTo(int(kx), int(ky))

        # Iris dots
        for idx,pt in lm_pts.items():
            cv2.circle(frame, pt, 4, (0,255,80) if idx==L_IRIS else (0,180,255), -1)

    # ---- UI webcam ----
    active = G["active_screen"]
    lbl_s  = "MONITOR [sopra]" if active=="top" else "LAPTOP [sotto]"
    col_s  = (0,200,255) if active=="top" else (0,255,100)

    if G["cal_sid"]:
        lbl_c = "MONITOR" if G["cal_sid"]=="top" else "LAPTOP"
        pt    = G["cal_pt_idx"] if G["cal_pt_idx"] < len(CAL_POINTS) else len(CAL_POINTS)-1
        phase = G["cal_phase"] or ""
        cv2.putText(frame, f"CAL {lbl_c}: punto {G['cal_pt_idx']+1}/{len(CAL_POINTS)} [{phase}]",
                    (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,255,200), 2)
        cv2.putText(frame, "Guarda il mirino sullo schermo target",
                    (10,ih-18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,220,180), 1)
    else:
        cv2.putText(frame, f"SCHERMO: {lbl_s}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, col_s, 2)
        if G["switch_counter"]>0:
            pct=G["switch_counter"]/SWITCH_HYSTERESIS; bw=int(pct*120)
            cv2.rectangle(frame,(iw-130,8),(iw-8,24),(40,40,40),-1)
            cv2.rectangle(frame,(iw-130,8),(iw-130+bw,24),(0,220,255),-1)
            arr="^" if G["pending_screen"]=="top" else "v"
            cv2.putText(frame,f"switch{arr}",(iw-128,20),cv2.FONT_HERSHEY_SIMPLEX,0.38,(200,200,200),1)

    st = lambda s: "OK" if SCREENS[s]["calibrated"] else "--"
    cv2.putText(frame,f"top:{st('top')}  bot:{st('bottom')}",
                (10,58),cv2.FONT_HERSHEY_SIMPLEX,0.38,(160,160,160),1)
    if raw_x is not None and nose_y is not None:
        thr_mid=(SCREENS["top"]["nose_thr"]+SCREENS["bottom"]["nose_thr"])/2
        cv2.putText(frame,f"nose:{nose_y:.3f}(mid:{thr_mid:.3f}) ear:{ear:.2f}",
                    (10,74),cv2.FONT_HERSHEY_SIMPLEX,0.34,(140,140,140),1)

    cv2.imshow(WIN_NAME, frame)
    key = cv2.waitKey(1) & 0xFF

    if   key==ord('q'): break
    elif key==27:       abort_calibration()   # ESC
    elif key==ord('1'):
        if G["cal_sid"]: print("   Calibrazione gia' in corso. [ESC] per annullare.")
        elif raw_x is None: print("[!] Nessun viso rilevato!")
        else: start_calibration("bottom")
    elif key==ord('2'):
        if G["cal_sid"]: print("   Calibrazione gia' in corso. [ESC] per annullare.")
        elif raw_x is None: print("[!] Nessun viso rilevato!")
        else: start_calibration("top")
    elif key==ord('s'):
        saved=0
        for sid in ("top","bottom"):
            if SCREENS[sid]["calibrated"]:
                save_profile(sid,SCREENS[sid]); saved+=1
        if saved==0: print("[!] Nessun profilo da salvare.")
    elif key==ord('d'):
        delete_profile("top"); delete_profile("bottom")
    elif key==ord('r'):
        abort_calibration()
        for sid in ("top","bottom"):
            sc=SCREENS[sid]
            sc.update({"calibrated":False,"cal_eye_x":[],"cal_eye_y":[],
                       "cal_screen_x":[],"cal_screen_y":[],"affine_M":None})
            sc["kalman"].reset()
        G.update({"active_screen":"bottom","switch_counter":0,"pending_screen":None})
        print(">> Reset. Premi [1] per ricalibrare il laptop.")

proc.stop()
proc.join(timeout=2.0)
cap.release()
cv2.destroyAllWindows()
print(">> Eye Mouse chiuso.")
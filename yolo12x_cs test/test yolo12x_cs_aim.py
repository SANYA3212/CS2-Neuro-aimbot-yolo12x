# -*- coding: utf-8 -*-
"""
CS2 Overlay + YOLO (PyQt6, GPU):
- Круг A = зона детекции; Круг B = зона наведения. Детекция идёт только внутри выбранных кругов.
- Наведение на голову (y = y1 + head_ratio*(h)) только по целям внутри круга B.
- Зажми Z (hold/toggle на выбор) -> плавное наведение (S-кривая + сглаживание + квантование, без рывков).
- Индикация: FPS, Box count, Aim(Z) ON/OFF, LED ACTIVE/EVENT, лог хука (vk/sc, DOWN/UP, age, счётчики).
- Настройки сохраняются в JSON (cs2_overlay_settings.json).
- Совместимость wintypes (ULONG_PTR/LRESULT/WPARAM/LPARAM/MSG), PyQt6 enums (Qt.PenStyle.NoPen и т.д.).
"""

import os, sys, time, math, json, threading, platform, ctypes
import ctypes.wintypes as wt
from typing import List, Tuple

import numpy as np
import mss
import cv2
from pynput import mouse
from ultralytics import YOLO

from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSlider,
    QCheckBox, QPushButton, QComboBox
)
from PyQt6.QtGui import QPainter, QPen, QBrush, QFont, QCursor, QColor
from PyQt6.QtCore import Qt, QTimer, QPoint

# ===================== ПУТИ / КОНСТАНТЫ =====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SETTINGS_FILE = os.path.join(BASE_DIR, "cs2_overlay_settings.json")
USER_ABS_MODEL = None  # (опционально) например: r"D:\\models\\yolo12x_cs2.pt"

def resolve_model_path():
    local = os.path.join(BASE_DIR, "weights", "yolo12x_cs2.pt")
    if os.path.isfile(local):
        return local
    if USER_ABS_MODEL and os.path.isfile(USER_ABS_MODEL):
        return USER_ABS_MODEL
    return local

# Цвета
LINE_W = 3
FILL_ALPHA = 60
COLOR_T       = QColor(255, 215, 0)
COLOR_CT      = QColor(0, 160, 255)
COLOR_FOV_A   = QColor(255, 0, 0)
COLOR_FOV_B   = QColor(0, 220, 100)
COLOR_TARGET  = QColor(255, 80, 80)
COLOR_LED_ON  = QColor(30, 200, 70)
COLOR_LED_OFF = QColor(220, 40, 40)
COLOR_LED_PULSE = QColor(255, 210, 40)

DEFAULTS = {
    # модель
    "conf_thr": 0.40,
    "iou_thr": 0.45,
    "imgsz": 640,

    # FOV
    "fov_radius_a": 320,
    "fov_radius_b": 180,
    "detect_mode": "A+B",      # "A" | "B" | "A+B"
    "show_fov_a": True,
    "show_fov_b": True,

    # кадры
    "fps_limit": 60,
    "capture_mult": 3,         # захват быстрее в X раз

    # aim
    "aim_enabled": True,
    "aim_sens": 0.35,          # множитель скорости
    "aim_speed": 16,           # ограничение px/tick
    "head_ratio": 0.25,        # цель по высоте бокса (голова)
    "invert_y": False,
    "deadzone": 6,             # мёртвая зона

    # ввод мыши
    "input_method": "wininput_rel",  # "wininput_rel" | "win_setpos" | "pynput"

    # клавиатура
    "kb_use_sc": True,         # ловить Z по scanCode (физическая клавиша)
    "kb_hold": True            # режим триггера: удержание или переключатель
}

# ===================== Совместимость wintypes =====================
if platform.architecture()[0] == "64bit":
    ULONG_PTR = ctypes.c_ulonglong
    LONG_PTR  = ctypes.c_longlong
    UINT_PTR  = ctypes.c_ulonglong
else:
    ULONG_PTR = ctypes.c_ulong
    LONG_PTR  = ctypes.c_long
    UINT_PTR  = ctypes.c_uint

try:
    LRESULT = wt.LRESULT
except AttributeError:
    LRESULT = LONG_PTR

try:
    WPARAM = wt.WPARAM
except AttributeError:
    WPARAM = UINT_PTR

try:
    LPARAM = wt.LPARAM
except AttributeError:
    LPARAM = LONG_PTR

try:
    DWORD = wt.DWORD
except AttributeError:
    DWORD = ctypes.c_ulong

class POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

try:
    MSG = wt.MSG
except AttributeError:
    class MSG(ctypes.Structure):
        _fields_ = [
            ("hwnd", ctypes.c_void_p),
            ("message", ctypes.c_uint),
            ("wParam", WPARAM),
            ("lParam", LPARAM),
            ("time", DWORD),
            ("pt", POINT),
        ]

# ===================== JSON =====================
def load_json_settings():
    cfg = DEFAULTS.copy()
    try:
        if os.path.exists(SETTINGS_FILE):
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            for k in cfg:
                if k in data:
                    cfg[k] = data[k]
    except Exception:
        pass
    return cfg

def save_json_settings(cfg: dict):
    try:
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

# ===================== Ввод мыши (WinAPI) =====================
class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ULONG_PTR),
    ]

class INPUT(ctypes.Structure):
    class _U(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT)]
    _anonymous_ = ("u",)
    _fields_ = [("type", ctypes.c_ulong), ("u", _U)]

class WinIO:
    SendInput = ctypes.windll.user32.SendInput
    SetCursorPos = ctypes.windll.user32.SetCursorPos
    GetCursorPos = ctypes.windll.user32.GetCursorPos
    GetAsyncKeyState = ctypes.windll.user32.GetAsyncKeyState
    INPUT_MOUSE = 0
    MOUSEEVENTF_MOVE = 0x0001

    def move_rel(self, dx: int, dy: int):
        inp = INPUT()
        inp.type = self.INPUT_MOUSE
        inp.mi = MOUSEINPUT(dx, dy, 0, self.MOUSEEVENTF_MOVE, 0, 0)
        self.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))

    def set_pos(self, x: int, y: int):
        self.SetCursorPos(int(x), int(y))

    def async_vk_down(self, vk_code: int) -> bool:
        try:
            state = self.GetAsyncKeyState(int(vk_code))
            return bool(state & 0x8000)
        except Exception:
            return False

# ===================== Глобальный хук клавиатуры =====================
WH_KEYBOARD_LL = 13
WM_KEYDOWN     = 0x0100
WM_KEYUP       = 0x0101
WM_SYSKEYDOWN  = 0x0104
WM_SYSKEYUP    = 0x0105

class KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("vkCode",   DWORD),
        ("scanCode", DWORD),
        ("flags",    DWORD),
        ("time",     DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]

LowLevelKeyboardProc = ctypes.WINFUNCTYPE(
    LRESULT, ctypes.c_int, WPARAM, LPARAM
)

class KeyboardHook:
    """
    - use_scancode=True -> целимся по физической Z (scanCode=0x2C)
    - hold_mode=True    -> наведение активно пока Z зажата; False -> toggle
    Индикаторы: last_event, vk/sc, возраст события, счётчики.
    """
    def __init__(self, target_vk=0x5A, target_sc=0x2C, hold_mode=True, use_scancode=True):
        self.user32 = ctypes.windll.user32
        self.kernel32 = ctypes.windll.kernel32
        self.hook_id = None
        self.target_vk = int(target_vk)
        self.target_sc = int(target_sc)
        self.hold_mode = bool(hold_mode)
        self.use_scancode = bool(use_scancode)
        self._down = False
        self._toggle = False
        self._last_down_ts = 0.0

        # Диагностика
        self.last_event = "INIT"
        self.last_vk = 0
        self.last_sc = 0
        self.last_event_ts = 0.0
        self.press_count = 0
        self.release_count = 0
        self.blink_ts = 0.0  # вспышка индикатора при событии

        @LowLevelKeyboardProc
        def _proc(nCode, wParam, lParam):
            if nCode == 0:
                kb = ctypes.cast(lParam, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
                vk = kb.vkCode
                sc = kb.scanCode
                is_target = (sc == self.target_sc) if self.use_scancode else (vk == self.target_vk)

                if is_target:
                    now = time.time()
                    self.last_vk = int(vk)
                    self.last_sc = int(sc)
                    self.last_event_ts = now

                    if wParam in (WM_KEYDOWN, WM_SYSKEYDOWN):
                        self.last_event = "DOWN"
                        self.blink_ts = now
                        self.press_count += 1
                        if self.hold_mode:
                            self._down = True
                        else:
                            # защита от дребезга
                            if now - self._last_down_ts > 0.12:
                                self._toggle = not self._toggle
                                self._last_down_ts = now
                    elif wParam in (WM_KEYUP, WM_SYSKEYUP):
                        self.last_event = "UP"
                        self.blink_ts = now
                        self.release_count += 1
                        if self.hold_mode:
                            self._down = False
            return self.user32.CallNextHookEx(self.hook_id, nCode, wParam, lParam)

        self._proc = _proc
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        # Явно описываем сигнатуры, повторяем попытку установки и печатаем GetLastError
        SetWindowsHookExW = self.user32.SetWindowsHookExW
        SetWindowsHookExW.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
        SetWindowsHookExW.restype  = ctypes.c_void_p

        GetMessageW = self.user32.GetMessageW
        GetMessageW.argtypes = [ctypes.POINTER(MSG), ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint]
        GetMessageW.restype  = ctypes.c_int

        tries = 0
        while self.hook_id is None and tries < 10:
            hmod = self.kernel32.GetModuleHandleW(None)
            self.hook_id = SetWindowsHookExW(WH_KEYBOARD_LL, self._proc, hmod, 0)
            if self.hook_id:
                break
            err = ctypes.get_last_error()
            print(f"[KeyboardHook] SetWindowsHookExW failed (try {tries+1}), GetLastError={err}")
            time.sleep(0.2)
            tries += 1

        if not self.hook_id:
            # Фолбэк: будем жить на GetAsyncKeyState (работает только в hold-режиме)
            self.last_event = "HOOK_FAIL"
            return

        msg = MSG()
        while True:
            res = GetMessageW(ctypes.byref(msg), None, 0, 0)
            if res == 0 or res == -1:
                break
        if self.hook_id:
            self.user32.UnhookWindowsHookEx(self.hook_id)
            self.hook_id = None

    def is_active(self, fallback_async=False) -> bool:
        base = (self._down if self.hold_mode else self._toggle)
        if fallback_async:
            try:
                state = ctypes.windll.user32.GetAsyncKeyState(0x5A)  # VK_Z
                if state & 0x8000:
                    base = True
            except Exception:
                pass
        return base

    def debug_snapshot(self) -> dict:
        return {
            "hook_ok": bool(self.hook_id),
            "hold_mode": self.hold_mode,
            "use_scancode": self.use_scancode,
            "last_event": self.last_event,
            "last_vk": self.last_vk,
            "last_sc": self.last_sc,
            "event_age_ms": int((time.time() - self.last_event_ts) * 1000) if self.last_event_ts else -1,
            "press_cnt": self.press_count,
            "release_cnt": self.release_count
        }

# ===================== Парсинг имён классов =====================
def names_to_dict(names):
    if isinstance(names, dict):
        return names
    if isinstance(names, (list, tuple)):
        return {i: n for i, n in enumerate(names)}
    return {}

def build_class_sets(names_dict: dict) -> Tuple[set, set]:
    t_ids, ct_ids = set(), set()
    for i, n in names_dict.items():
        s = str(n).lower().replace("-", "").replace("_", "").replace(" ", "")
        if any(k in s for k in ["terror", "terrorist", "tonly", "t"]):
            t_ids.add(i)
        if any(k in s for k in ["counter", "ct", "spec", "spetsnaz", "swat", "police"]):
            ct_ids.add(i)
        if s == "t":
            t_ids.add(i)
        if s == "ct":
            ct_ids.add(i)
    return t_ids, ct_ids

# ===================== Загрузка модели =====================
MODEL_PATH = resolve_model_path()
if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        f"Не найден файл модели: {MODEL_PATH}\\n"
        f"Положи веса в '{os.path.join(BASE_DIR, 'weights')}' под именем yolo12x_cs2.pt "
        f"или задай USER_ABS_MODEL."
    )

model = YOLO(MODEL_PATH)

# GPU -> fallback CPU
use_cuda = True
try:
    model.to("cuda")
    print ("cuda")
except Exception:
    use_cuda = False
    model.to("cpu")
    print ("cpu")

try:
    model.fuse()
except Exception:
    pass

NAMES = names_to_dict(model.names)
T_IDS, CT_IDS = build_class_sets(NAMES)

# ===================== Панель управления =====================
class ControlPanel(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CS2 Overlay Controls")
        self.setWindowFlags(Qt.WindowType.WindowStaysOnTopHint)

        self._cfg = load_json_settings()
        for k, v in self._cfg.items():
            setattr(self, k, v)

        root = QVBoxLayout(self)

        # Профили сглаживания
        prof = QHBoxLayout()
        b1 = QPushButton("Smooth"); b2 = QPushButton("Balanced"); b3 = QPushButton("Low-latency")
        b1.clicked.connect(lambda: self.apply_profile(aim_sens=0.28, aim_speed=12, deadzone=8))
        b2.clicked.connect(lambda: self.apply_profile(aim_sens=0.35, aim_speed=16, deadzone=6))
        b3.clicked.connect(lambda: self.apply_profile(aim_sens=0.5,  aim_speed=22, deadzone=4))
        prof.addWidget(b1); prof.addWidget(b2); prof.addWidget(b3)
        root.addLayout(prof)

        # Режим детекции
        hmode = QHBoxLayout()
        hmode.addWidget(QLabel("Detect in:"))
        mode_box = QComboBox(); mode_box.addItems(["A", "B", "A+B"])
        mode_box.setCurrentText(self.detect_mode)
        mode_box.currentTextChanged.connect(lambda txt: self._set("detect_mode", txt))
        hmode.addWidget(mode_box); root.addLayout(hmode)

        # Радиусы A/B
        l1 = QLabel(f"FOV A radius: {self.fov_radius_a}")
        s1 = QSlider(Qt.Orientation.Horizontal); s1.setRange(80, 1600); s1.setValue(self.fov_radius_a)
        s1.valueChanged.connect(lambda v: (self._set("fov_radius_a", v), l1.setText(f"FOV A radius: {v}")))
        root.addWidget(l1); root.addWidget(s1)

        l1b = QLabel(f"FOV B radius: {self.fov_radius_b}")
        s1b = QSlider(Qt.Orientation.Horizontal); s1b.setRange(60, 1000); s1b.setValue(self.fov_radius_b)
        s1b.valueChanged.connect(lambda v: (self._set("fov_radius_b", v), l1b.setText(f"FOV B radius: {v}")))
        root.addWidget(l1b); root.addWidget(s1b)

        # Пороги
        l2 = QLabel(f"Confidence: {self.conf_thr:.2f}")
        s2 = QSlider(Qt.Orientation.Horizontal); s2.setRange(10, 95); s2.setValue(int(self.conf_thr*100))
        s2.valueChanged.connect(lambda v: (self._set("conf_thr", v/100.0), l2.setText(f"Confidence: {v/100.0:.2f}")))
        root.addWidget(l2); root.addWidget(s2)

        l3 = QLabel(f"IOU: {self.iou_thr:.2f}")
        s3 = QSlider(Qt.Orientation.Horizontal); s3.setRange(30, 90); s3.setValue(int(self.iou_thr*100))
        s3.valueChanged.connect(lambda v: (self._set("iou_thr", v/100.0), l3.setText(f"IOU: {v/100.0:.2f}")))
        root.addWidget(l3); root.addWidget(s3)

        # Размер картинки
        l4 = QLabel(f"imgsz: {self.imgsz}")
        size_box = QComboBox(); size_box.addItems(["512","640","768","832","960","1280"])
        size_box.setCurrentText(str(self.imgsz))
        size_box.currentTextChanged.connect(lambda txt: self._set("imgsz", int(txt)))
        h4 = QHBoxLayout(); h4.addWidget(l4); h4.addWidget(size_box); root.addLayout(h4)

        # FPS / Capture
        l5 = QLabel(f"FPS limit: {self.fps_limit}")
        s5 = QSlider(Qt.Orientation.Horizontal); s5.setRange(10, 240); s5.setValue(self.fps_limit)
        s5.valueChanged.connect(lambda v: (self._set("fps_limit", v), l5.setText(f"FPS limit: {v}")))
        root.addWidget(l5); root.addWidget(s5)

        l6 = QLabel(f"Capture x: {self.capture_mult}")
        s6 = QSlider(Qt.Orientation.Horizontal); s6.setRange(1, 6); s6.setValue(self.capture_mult)
        s6.valueChanged.connect(lambda v: (self._set("capture_mult", max(1, v)), l6.setText(f"Capture x: {max(1,v)}")))
        root.addWidget(l6); root.addWidget(s6)

        # Aim
        cb_aim = QCheckBox("Enable aiming (Z)")
        cb_aim.setChecked(self.aim_enabled)
        cb_aim.stateChanged.connect(lambda s: self._set("aim_enabled", s == Qt.CheckState.Checked))
        root.addWidget(cb_aim)

        l7 = QLabel(f"Aim sensitivity: {self.aim_sens:.2f}")
        s7 = QSlider(Qt.Orientation.Horizontal); s7.setRange(5, 120); s7.setValue(int(self.aim_sens*100))
        s7.valueChanged.connect(lambda v: (self._set("aim_sens", v/100.0), l7.setText(f"Aim sensitivity: {v/100.0:.2f}")))
        root.addWidget(l7); root.addWidget(s7)

        l8 = QLabel(f"Aim speed (px/tick): {self.aim_speed}")
        s8 = QSlider(Qt.Orientation.Horizontal); s8.setRange(2, 60); s8.setValue(self.aim_speed)
        s8.valueChanged.connect(lambda v: (self._set("aim_speed", v), l8.setText(f"Aim speed (px/tick): {v}")))
        root.addWidget(l8); root.addWidget(s8)

        l9 = QLabel(f"Head ratio: {self.head_ratio:.2f}")
        s9 = QSlider(Qt.Orientation.Horizontal); s9.setRange(5, 50); s9.setValue(int(self.head_ratio*100))
        s9.valueChanged.connect(lambda v: (self._set("head_ratio", v/100.0), l9.setText(f"Head ratio: {v/100.0:.2f}")))
        root.addWidget(l9); root.addWidget(s9)

        ldz = QLabel(f"Deadzone: {self.deadzone}px")
        sdz = QSlider(Qt.Orientation.Horizontal); sdz.setRange(0, 20); sdz.setValue(self.deadzone)
        sdz.valueChanged.connect(lambda v: (self._set("deadzone", v), ldz.setText(f"Deadzone: {v}px")))
        root.addWidget(ldz); root.addWidget(sdz)

        # Ввод
        hin = QHBoxLayout(); hin.addWidget(QLabel("Input:"))
        input_box = QComboBox(); input_box.addItems(["wininput_rel", "win_setpos", "pynput"])
        input_box.setCurrentText(self.input_method)
        input_box.currentTextChanged.connect(lambda txt: self._set("input_method", txt))
        hin.addWidget(input_box); root.addLayout(hin)

        # Клавиатура
        hkb = QHBoxLayout()
        hkb.addWidget(QLabel("Z detection:"))
        kb_mode = QComboBox(); kb_mode.addItems(["ScanCode (phys Z)", "VirtualKey (VK_Z)"])
        kb_mode.setCurrentIndex(0 if self.kb_use_sc else 1)
        kb_mode.currentIndexChanged.connect(lambda idx: self._set("kb_use_sc", True if idx == 0 else False))
        hkb.addWidget(kb_mode)
        root.addLayout(hkb)

        htg = QHBoxLayout()
        htg.addWidget(QLabel("Aim trigger:"))
        tg_mode = QComboBox(); tg_mode.addItems(["Hold (press)", "Toggle (switch)"])
        tg_mode.setCurrentIndex(0 if self.kb_hold else 1)
        tg_mode.currentIndexChanged.connect(lambda idx: self._set("kb_hold", True if idx == 0 else False))
        htg.addWidget(tg_mode)
        root.addLayout(htg)

        # Self-test
        test_btn = QPushButton("Self-test (2s)")
        test_btn.clicked.connect(self._self_test)
        root.addWidget(test_btn)

        # Quit
        btn_quit = QPushButton("Quit (ESC)")
        btn_quit.clicked.connect(lambda: QApplication.quit())
        root.addWidget(btn_quit)

        self.setLayout(root)
        self._io = WinIO()

    def _self_test(self):
        def run():
            t0 = time.time()
            mc = mouse.Controller()
            while time.time() - t0 < 2.0:
                a = (time.time() - t0) * 12.0
                dx = int(4*math.cos(a))
                dy = int(3*math.sin(2*a))
                if self.input_method == "wininput_rel":
                    self._io.move_rel(dx, dy)
                elif self.input_method == "win_setpos":
                    pt = POINT()
                    ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
                    self._io.set_pos(pt.x + dx, pt.y + dy)
                else:
                    mc.move(dx, dy)
                time.sleep(0.01)
        threading.Thread(target=run, daemon=True).start()

    def apply_profile(self, aim_sens, aim_speed, deadzone):
        self._set("aim_sens", aim_sens)
        self._set("aim_speed", aim_speed)
        self._set("deadzone", deadzone)

    def _set(self, key, val):
        setattr(self, key, val)
        self._cfg[key] = val
        save_json_settings(self._cfg)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Escape:
            QApplication.quit()
        return super().keyPressEvent(e)

# ===================== Оверлей =====================
class Overlay(QWidget):
    def __init__(self, control_panel: ControlPanel):
        super().__init__()
        self.ctrl = control_panel
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(QCursor(Qt.CursorShape.BlankCursor))
        self._apply_win_ex_flags()

        screen_geo = QApplication.primaryScreen().geometry()
        self.setGeometry(screen_geo)

        self.center = QPoint(self.width() // 2, self.height() // 2)
        self.boxes: List[Tuple[int,int,int,int,bool,float]] = []
        self.fps = 0.0
        self.target_head = None

        self._io = WinIO()
        self._mouse_pynput = mouse.Controller()

        # сглаживание и остаток
        self._vel = np.array([0.0, 0.0], dtype=np.float64)
        self._residual = np.array([0.0, 0.0], dtype=np.float64)

        # буфер кадра
        self._frame_lock = threading.Lock()
        self._latest_bgra = None

        # клавиатурный хук Z
        self.kb = KeyboardHook(
            target_vk=0x5A,               # VK_Z
            target_sc=0x2C,               # Phys Z (scanCode)
            hold_mode=self.ctrl.kb_hold,
            use_scancode=self.ctrl.kb_use_sc
        )

        # перерисовка
        self.repaint_timer = QTimer()
        self.repaint_timer.timeout.connect(self.repaint)
        self.repaint_timer.start(0)

        # потоки
        self.stop_flag = False
        self.capture_thread = threading.Thread(target=self.capture_loop, daemon=True)
        self.capture_thread.start()
        self.infer_thread = threading.Thread(target=self.infer_loop, daemon=True)
        self.infer_thread.start()

    def _apply_win_ex_flags(self):
        try:
            hwnd = int(self.winId())
            GWL_EXSTYLE = -20
            WS_EX_TRANSPARENT = 0x00000020
            WS_EX_LAYERED     = 0x00080000
            WS_EX_NOACTIVATE  = 0x08000000
            get_wlong = ctypes.windll.user32.GetWindowLongW
            set_wlong = ctypes.windll.user32.SetWindowLongW
            ex = get_wlong(hwnd, GWL_EXSTYLE)
            ex |= (WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_NOACTIVATE)
            set_wlong(hwnd, GWL_EXSTYLE, ex)
        except Exception:
            pass

    def closeEvent(self, e):
        save_json_settings(self.ctrl._cfg)
        self.stop_flag = True
        return super().closeEvent(e)

    # ---------- захват ----------
    def capture_loop(self):
        with mss.mss() as sct:
            monitor = sct.monitors[1]
            mon_left = monitor["left"]; mon_top = monitor["top"]
            mon_w = monitor["width"];   mon_h = monitor["height"]
            last_ts = time.time()
            while not self.stop_flag:
                cap_hz = max(1, int(self.ctrl.fps_limit * self.ctrl.capture_mult))
                period = 1.0 / cap_hz
                frame_bgra = np.array(sct.grab({"left": mon_left, "top": mon_top, "width": mon_w, "height": mon_h}))
                with self._frame_lock:
                    self._latest_bgra = frame_bgra
                now = time.time()
                sleep_t = period - (now - last_ts)
                if sleep_t > 0:
                    time.sleep(sleep_t)
                last_ts = time.time()

    def _crop_square_for_circle(self, cx, cy, r, mon_w, mon_h):
        x1 = max(0, cx - r)
        y1 = max(0, cy - r)
        x2 = min(mon_w - 1, cx + r)
        y2 = min(mon_h - 1, cy + r)
        w = x2 - x1; h = y2 - y1
        return x1, y1, x2, y2, w, h

    def _predict_on_region(self, frame_bgr, x1, y1, w, h):
        if w <= 0 or h <= 0:
            return []
        crop = frame_bgr[y1:y1+h, x1:x1+w]
        results = model.predict(
            source=crop,
            conf=self.ctrl.conf_thr,
            iou=self.ctrl.iou_thr,
            imgsz=self.ctrl.imgsz,
            half=True,
            device=0 if use_cuda else "cpu",
            verbose=False,
            max_det=100
        )
        out_boxes = []
        out = results[0]
        if out.boxes is not None and len(out.boxes) > 0:
            xyxy = out.boxes.xyxy.detach().cpu().numpy()
            cls  = out.boxes.cls.detach().cpu().numpy().astype(int)
            conf = out.boxes.conf.detach().cpu().numpy()
            for (bx1, by1, bx2, by2), c, p in zip(xyxy, cls, conf):
                if c in T_IDS:
                    out_boxes.append((int(bx1 + x1), int(by1 + y1), int(bx2 + x1), int(by2 + y1), False, float(p)))
                elif c in CT_IDS:
                    out_boxes.append((int(bx1 + x1), int(by1 + y1), int(bx2 + x1), int(by2 + y1), True, float(p)))
        return out_boxes

    # ---------- инференс + наведение ----------
    def infer_loop(self):
        screen_geo = QApplication.primaryScreen().geometry()
        mon_w, mon_h = screen_geo.width(), screen_geo.height()

        last_beat = time.time()
        ema_fps = 0.0
        last_time = time.time()

        while not self.stop_flag:
            period = 1.0 / max(1, self.ctrl.fps_limit)

            with self._frame_lock:
                bgra = None if self._latest_bgra is None else self._latest_bgra.copy()
            if bgra is None:
                time.sleep(0.001); continue

            frame = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
            cx, cy = self.center.x(), self.center.y()
            mode = self.ctrl.detect_mode
            r_a  = self.ctrl.fov_radius_a
            r_b  = self.ctrl.fov_radius_b

            # детекция только в выбранных кругах
            new_boxes = []
            if mode in ("A", "A+B"):
                xa1, ya1, xa2, ya2, wa, ha = self._crop_square_for_circle(cx, cy, r_a, mon_w, mon_h)
                new_boxes += self._predict_on_region(frame, xa1, ya1, wa, ha)
            if mode in ("B", "A+B"):
                xb1, yb1, xb2, yb2, wb, hb = self._crop_square_for_circle(cx, cy, r_b, mon_w, mon_h)
                new_boxes += self._predict_on_region(frame, xb1, yb1, wb, hb)
            self.boxes = new_boxes

            # состояние Z
            z_on = self.ctrl.aim_enabled and self.kb.is_active(fallback_async=True)
            self.target_head = None
            now_time = time.time()
            dt = max(1e-4, now_time - last_time)
            last_time = now_time

            if z_on and self.boxes:
                # ближайшая «голова» внутри круга B
                best = None
                for (x1, y1, x2, y2, is_ct, p) in self.boxes:
                    tx = int((x1 + x2) / 2)
                    ty = int(y1 + (y2 - y1) * self.ctrl.head_ratio)
                    if (tx - cx) ** 2 + (ty - cy) ** 2 <= r_b ** 2:
                        d2 = (tx - cx) ** 2 + (ty - cy) ** 2
                        if best is None or d2 < best[0]:
                            best = (d2, (tx, ty))
                if best is not None:
                    self.target_head = best[1]
                    errx = self.target_head[0] - cx
                    erry = self.target_head[1] - cy
                    if self.ctrl.invert_y:
                        erry = -erry

                    # deadzone
                    if abs(errx) < self.ctrl.deadzone: errx = 0
                    if abs(erry) < self.ctrl.deadzone: erry = 0

                    # S-кривая (плавный рост скорости)
                    def s_curve(e):
                        return e * (0.6 + 0.4 / (1.0 + abs(e) / 120.0))
                    target_vel = np.array([s_curve(errx), s_curve(erry)], dtype=np.float64)

                    # экспоненциальное сглаживание
                    tau = 0.05
                    alpha = 1.0 - math.exp(-dt / tau)
                    self._vel += (target_vel - self._vel) * alpha

                    # чувствительность
                    self._vel *= float(self.ctrl.aim_sens)

                    # интеграция + квантизация + ограничение
                    delta = self._vel * dt
                    self._residual += delta
                    sp = float(self.ctrl.aim_speed)
                    move = np.clip(self._residual, -sp, sp)

                    dx = int(round(move[0])); dy = int(round(move[1]))
                    if dx == 0 and abs(errx) >= self.ctrl.deadzone + 1: dx = 1 if move[0] > 0 else -1
                    if dy == 0 and abs(erry) >= self.ctrl.deadzone + 1: dy = 1 if move[1] > 0 else -1
                    self._residual -= np.array([dx, dy], dtype=np.float64)

                    if dx != 0 or dy != 0:
                        try:
                            if self.ctrl.input_method == "wininput_rel":
                                self._io.move_rel(dx, dy)
                            elif self.ctrl.input_method == "win_setpos":
                                pt = POINT()
                                ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
                                self._io.set_pos(pt.x + dx, pt.y + dy)
                            else:
                                self._mouse_pynput.move(dx, dy)
                        except Exception:
                            pass
                else:
                    self._vel *= 0.8
            else:
                self._vel *= 0.8

            # fps
            now = time.time()
            inst = 1.0 / max(now - last_beat, 1e-6)
            ema_fps = inst if ema_fps == 0.0 else (ema_fps * 0.9 + inst * 0.1)
            self.fps = ema_fps
            last_beat = now

            sleep_t = period - (time.time() - now)
            if sleep_t > 0:
                time.sleep(sleep_t)

    def paintEvent(self, _):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # --- тест-рамка, чтобы видеть, что оверлей вообще рисуется ---
        painter.setPen(QPen(QColor(0, 255, 0, 160), 1))
        painter.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        painter.drawRect(0, 0, self.width()-1, self.height()-1)
        painter.setPen(QPen(Qt.GlobalColor.white))
        painter.setFont(QFont("Segoe UI", 10))
        painter.drawText(12, 16, "OVERLAY — paint OK")

        # --- боксы (T/CT) ---
        for (x1, y1, x2, y2, is_ct, p) in self.boxes:
            color = COLOR_CT if is_ct else COLOR_T
            painter.setPen(QPen(color, LINE_W))
            fill = QColor(color); fill.setAlpha(FILL_ALPHA)
            painter.setBrush(QBrush(fill))
            painter.drawRect(x1, y1, x2 - x1, y2 - y1)
            painter.setPen(QPen(Qt.GlobalColor.white))
            painter.setBrush(QBrush(Qt.BrushStyle.NoBrush))
            painter.drawText(x1 + 4, max(12, y1 - 6), ("CT" if is_ct else "T") + f" {p:.2f}")

        # --- круги A/B ---
        if getattr(self.ctrl, "show_fov_a", True):
            painter.setPen(QPen(COLOR_FOV_A, 2))
            painter.setBrush(QBrush(Qt.BrushStyle.NoBrush))
            painter.drawEllipse(self.center, self.ctrl.fov_radius_a, self.ctrl.fov_radius_a)

        if getattr(self.ctrl, "show_fov_b", True):
            painter.setPen(QPen(COLOR_FOV_B, 2))
            painter.setBrush(QBrush(Qt.BrushStyle.NoBrush))
            painter.drawEllipse(self.center, self.ctrl.fov_radius_b, self.ctrl.fov_radius_b)

        # --- цель (голова) ---
        if self.target_head is not None:
            painter.setPen(QPen(COLOR_TARGET, 2))
            painter.setBrush(QBrush(QColor(255, 60, 60, 120)))
            tx, ty = self.target_head
            painter.drawEllipse(QPoint(tx, ty), 6, 6)

        # --- HUD + Индикация Z ---
        z_active = self.ctrl.aim_enabled and self.kb.is_active(fallback_async=True)
        painter.setPen(QPen(Qt.GlobalColor.white))
        painter.drawText(12, 36, f"FPS: {self.fps:.1f} | Boxes: {len(self.boxes)} | Aim(Z): {'ON' if z_active else 'OFF'}")

        # LED ACTIVE
        painter.setPen(QPen(Qt.PenStyle.NoPen))
        painter.setBrush(QBrush(COLOR_LED_ON if z_active else COLOR_LED_OFF))
        painter.drawEllipse(12, 42, 14, 14)
        painter.setPen(QPen(Qt.GlobalColor.white))
        painter.drawText(32, 54, "ACTIVE")

        # LED EVENT (мигает после каждого DOWN/UP)
        age = time.time() - getattr(self.kb, "blink_ts", 0.0)
        if 0 <= age < 0.18:
            painter.setPen(QPen(Qt.PenStyle.NoPen))
            painter.setBrush(QBrush(COLOR_LED_PULSE))
            painter.drawEllipse(92, 42, 14, 14)
            painter.setPen(QPen(Qt.GlobalColor.white))
            painter.drawText(112, 54, "EVENT")

        # Детальный лог хука
        dbg = self.kb.debug_snapshot()
        dbg_text = (
            f"Hook: {'OK' if dbg['hook_ok'] else 'N/A'} | "
            f"Mode: {'Hold' if dbg['hold_mode'] else 'Toggle'} | "
            f"By: {'SC' if dbg['use_scancode'] else 'VK'} | "
            f"Last: {dbg['last_event']} vk=0x{dbg['last_vk']:02X} sc=0x{dbg['last_sc']:02X} "
            f"age={dbg['event_age_ms']}ms | "
            f"cnt: {dbg['press_cnt']}/{dbg['release_cnt']}"
        )
        painter.drawText(12, 74, dbg_text)

# ===================== MAIN =====================
if __name__ == "__main__":
    # загружаем GUI
    app = QApplication(sys.argv)
    ctrl = ControlPanel()
    overlay = Overlay(ctrl)
    overlay.show()
    ctrl.show()
    ret = app.exec()
    save_json_settings(ctrl._cfg)
    sys.exit(ret)

from __future__ import annotations

import os
import threading
from datetime import datetime, timedelta
from collections import Counter, defaultdict
from pathlib import Path
from tkinter import Canvas, filedialog, messagebox, ttk

import cv2
import customtkinter as ctk
from PIL import Image, ImageTk

from .config import APP_NAME, APP_VERSION, OUTPUT_DIR, get_app_settings
from .database import DatabaseManager
from .detector import TrafficDetector, DetectionCancelled
from .exporter import export_summary_csv
from .visual_labels import icon_image
from .recognition_summary import recognition_narrative
from .dashboard_state import session_totals, crossing_count, video_status, preview_size, plate_rows, count_method
from .reporting import export_report_excel, export_report_pdf, export_report_csv, export_report_json


ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# ===== PHONG CÁCH DESKTOP STUDIO: ít màu, tập trung vào video =====
# Một màu nhấn xanh lam; màu trạng thái chỉ dùng cho thành công/cảnh báo/lỗi.
BG = "#071323"
SIDEBAR = "#091A30"
CARD = "#0D2139"
CARD_2 = "#122B47"
CARD_3 = "#193656"
BORDER = "#23517A"
TEXT = "#F1F7FE"
MUTED = "#ABC3DA"
BLUE = "#087EF5"
CYAN = "#20B7F3"
PURPLE = "#1568C8"  # hover trung tính thay cho gradient tím
GREEN = "#26CB77"
RED = "#F17B7B"
YELLOW = "#F0BE56"
PINK = "#9A9FC3"

MODEL_OPTIONS = {
    "YOLO11m • Chi tiết hơn / GPU mạnh": "yolo11m.pt",
    "YOLO11s • Cân bằng / khuyên dùng": "yolo11s.pt",
    "YOLO11n • Nhanh / nhẹ": "yolo11n.pt",
}
MODEL_FILE_TO_LABEL = {value: key for key, value in MODEL_OPTIONS.items()}


class TrafficApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()

        self.title(APP_NAME)
        self.geometry("1480x900")
        self.minsize(1080, 700)
        self.configure(fg_color=BG)
        self._setup_app_icon()

        self.detector = TrafficDetector()
        self.db = DatabaseManager()

        self.current_file: str | None = None
        self.current_summary: dict[str, dict[str, float | int]] = {}
        self.current_output: str | None = None
        self.current_source_type = "image"

        settings = get_app_settings()
        self.conf_var = ctk.DoubleVar(value=settings["confidence"])
        self.roi_var = ctk.BooleanVar(value=settings["roi_enabled"])
        self.count_line_var = ctk.BooleanVar(value=settings["counting_line_enabled"])
        self.live_preview_var = ctk.BooleanVar(value=settings["live_preview"])
        self.anpr_var = ctk.BooleanVar(value=settings.get("anpr_enabled", True))
        self.lane_var = ctk.BooleanVar(value=settings.get("lane_detection_enabled", True))
        self.phone_var = ctk.BooleanVar(value=settings.get("phone_use_enabled", False))
        self.helmet_var = ctk.BooleanVar(value=bool(settings.get("violation_helmet_enabled", False)))
        self._active_roi = bool(settings["roi_enabled"])
        self._active_count_line = bool(settings["counting_line_enabled"])
        self._active_live_preview = bool(settings["live_preview"])
        self._active_anpr = bool(settings.get("anpr_enabled", True))
        self._active_lane = bool(settings.get("lane_detection_enabled", True))
        self._active_sign = False
        self.camera_index = int(settings["camera_index"])
        self.image_stop_event = threading.Event()
        self.camera_stop_event = threading.Event()
        self.video_stop_event = threading.Event()
        self.video_pause_event = threading.Event()
        self._camera_running = False
        self._video_running = False
        self._video_paused = False
        self._preview_window = None
        self._preview_window_label = None
        self._result_window = None
        self._result_window_text = None
        self._last_summary_text = "Chưa có kết quả."
        self._processing_active = False

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        self._configure_tree_style()
        self._build_app_header()
        self._build_sidebar()
        self._build_pages()

        self.protocol("WM_DELETE_WINDOW", self.on_closing)
        # F11: chuyển nhanh sang chế độ tập trung ở trang Nhận diện.
        self.bind("<F11>", lambda _e: self.toggle_preview_expand() if hasattr(self, "expand_preview_btn") else None)
        # Phím tắt nhất quán: không khởi chạy lần hai khi đang xử lý.
        self.bind("<Control-o>", lambda _e: self.choose_image() if not self._processing_active else None)
        self.bind("<Control-Shift-O>", lambda _e: self.choose_video() if not self._processing_active else None)
        self.bind("<Control-Return>", lambda _e: self.start_detection() if not self._processing_active else None)
        self.bind("<Escape>", lambda _e: self._stop_active_source())
        self.show_page("home")
        # Điều hướng cuộn theo vị trí con trỏ, tránh CTkScrollableFrame khác
        # chiếm sự kiện chuột khi chuyển giữa các trang.
        self.after_idle(self._install_reliable_mousewheel)
        if bool(settings.get("maximize_on_start", True)):
            self.after(80, self._maximize_window_safe)
        self.after(300, self._initial_db_check)

    def _install_reliable_mousewheel(self) -> None:
        """Bánh xe chuột cuộn đúng vùng con trỏ đang trỏ vào.

        CTk có cơ chế bind toàn ứng dụng nên không chỉ bind trực tiếp vào
        frame: widget con như Label/Button vẫn cần cuộn được.
        """
        self.bind_all("<MouseWheel>", self._route_mousewheel, add=False)
        self.bind_all("<Button-4>", self._route_mousewheel, add=False)
        self.bind_all("<Button-5>", self._route_mousewheel, add=False)

    def _route_mousewheel(self, event):
        try:
            # Không cướp điều khiển của dropdown, ô nhập liệu hoặc bảng Treeview.
            target = self.winfo_containing(event.x_root, event.y_root)
            if target is None:
                return
            node = target
            scrollable = None
            while node is not None:
                if isinstance(node, (ttk.Treeview, ctk.CTkTextbox)):
                    return
                if isinstance(node, ctk.CTkScrollableFrame):
                    scrollable = node
                    break
                parent_name = node.winfo_parent()
                node = node.nametowidget(parent_name) if parent_name else None
            if scrollable is None:
                return
            canvas = getattr(scrollable, "_parent_canvas", None)
            if canvas is None or not canvas.winfo_exists():
                return
            first, last = canvas.yview()
            if last - first >= 0.999:
                return  # Nội dung vừa khung, không có gì để cuộn.
            if getattr(event, "num", None) == 4:
                units = -3
            elif getattr(event, "num", None) == 5:
                units = 3
            else:
                delta = getattr(event, "delta", 0)
                units = -max(1, round(abs(delta) / 120)) * (1 if delta > 0 else -1) * 3 if delta else 0
            if units:
                canvas.yview_scroll(units, "units")
                return "break"
        except (AttributeError, ValueError, KeyError):
            return

    def _setup_app_icon(self) -> None:
        """Đặt biểu tượng riêng cho cửa sổ; không phụ thuộc font ký tự biểu tượng."""
        try:
            logo_path = Path(__file__).resolve().parent.parent / "assets" / "yolo_traffic_logo.png"
            self._window_icon = ImageTk.PhotoImage(Image.open(logo_path).convert("RGBA"))
            self.iconphoto(True, self._window_icon)
        except Exception:
            pass  # Thiếu asset không được ngăn phần mềm khởi động.

    def _maximize_window_safe(self) -> None:
        try:
            self.state("zoomed")
        except Exception:
            pass

    # ------------------------------------------------------------------
    # STYLE
    # ------------------------------------------------------------------
    def _configure_tree_style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure(
            "Treeview",
            background=CARD_2,
            foreground="#E0EDFC",
            fieldbackground=CARD_2,
            borderwidth=0,
            rowheight=35,
            font=("Segoe UI", 11),
        )
        style.configure(
            "Treeview.Heading",
            background=CARD_3,
            foreground="#D5E7FB",
            borderwidth=0,
            relief="flat",
            font=("Segoe UI", 11, "bold"),
        )
        style.map(
            "Treeview",
            background=[("selected", "#37546B")],
            foreground=[("selected", "#F5FAFF")],
        )

    def _build_app_header(self) -> None:
        """Thanh tiêu đề cố định theo mẫu HP; không hiển thị phiên bản/GPU."""
        bar = ctk.CTkFrame(self, height=64, corner_radius=0, fg_color="#0C2442")
        bar.grid(row=0, column=0, columnspan=2, sticky="ew")
        bar.grid_propagate(False)
        bar.grid_columnconfigure(1, weight=1)
        logo_path = Path(__file__).resolve().parent.parent / "assets" / "yolo_traffic_logo.png"
        try:
            self._top_brand_image = ctk.CTkImage(Image.open(logo_path), size=(44, 44))
            ctk.CTkLabel(bar, text="", image=self._top_brand_image, width=62).grid(
                row=0, column=0, sticky="w", padx=(28, 8), pady=8)
        except Exception:
            ctk.CTkLabel(bar, text="◈", text_color=CYAN,
                         font=ctk.CTkFont(size=32, weight="bold")).grid(
                row=0, column=0, sticky="w", padx=(28, 8), pady=8)
        ctk.CTkLabel(bar, text="YOLO Traffic Manager", text_color=TEXT,
                     font=ctk.CTkFont(size=26, weight="bold"),
                     anchor="w").grid(row=0, column=1, sticky="w", pady=10)
        ctk.CTkButton(bar, text="⚙", width=42, height=36,
                      fg_color="transparent", hover_color=CARD_3,
                      font=ctk.CTkFont(size=24),
                      command=lambda: self.show_page("settings")).grid(
                          row=0, column=2, padx=(0, 12))
        ctk.CTkFrame(bar, height=2, corner_radius=0, fg_color=BLUE).grid(
            row=1, column=0, columnspan=3, sticky="ew")

    # ------------------------------------------------------------------
    # SIDEBAR
    # ------------------------------------------------------------------
    def _build_sidebar(self) -> None:
        self.sidebar = ctk.CTkFrame(
            self, width=196, corner_radius=0, fg_color=SIDEBAR,
            border_width=0
        )
        self.sidebar.grid(row=1, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)


        self.nav_buttons: dict[str, ctk.CTkButton] = {}
        nav_items = [
            ("home", "⌂   Trang chủ"),
            ("detect", "▷  Nhận diện"),
            ("history", "▣  Lịch sử & biển số"),
            ("data", "▤   Cơ sở dữ liệu"),
            ("stats", "▥  Báo cáo & thống kê"),
            ("settings", "⚙   Cài đặt"),
            ("about", "ⓘ   Giới thiệu"),
        ]

        nav_box = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        nav_box.pack(fill="x", padx=12, pady=(14, 0))

        for key, text in nav_items:
            button = ctk.CTkButton(
                nav_box,
                text=text,
                height=41,
                anchor="w",
                corner_radius=8,
                fg_color="transparent",
                hover_color="#143D69",
                text_color="#E6F3FF",
                font=ctk.CTkFont(size=13, weight="bold"),
                command=lambda page=key: self.show_page(page),
            )
            button.pack(fill="x", padx=0, pady=3)
            self.nav_buttons[key] = button

        # Chân sidebar tối giản: không có xe hoạt hình, banner hay số liệu minh họa.
        footer = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        footer.pack(side="bottom", fill="x", padx=16, pady=(0, 18))
        ctk.CTkFrame(footer, height=1, fg_color=BORDER).pack(fill="x", pady=(0, 12))
        self.db_side_status = ctk.CTkLabel(
            footer,
            text="SQL Server: đang kiểm tra...",
            text_color=YELLOW,
            font=ctk.CTkFont(size=11),
            anchor="w",
        )
        self.db_side_status.pack(anchor="w")

        hp_card = ctk.CTkFrame(footer, fg_color="#081A2E", corner_radius=12,
                               border_width=1, border_color=BLUE)
        hp_card.pack(fill="x", pady=(10, 0))
        hp_logo_path = Path(__file__).resolve().parent.parent / "assets" / "hp_monogram.png"
        try:
            self._hp_sidebar_logo = ctk.CTkImage(Image.open(hp_logo_path), size=(160, 75))
            ctk.CTkLabel(hp_card, text="", image=self._hp_sidebar_logo).pack(pady=6)
        except Exception:
            ctk.CTkLabel(hp_card, text="HP", text_color="#F0F7FF",
                         font=ctk.CTkFont(size=40, weight="bold")).pack(pady=8)

    # ------------------------------------------------------------------
    # PAGE CONTAINER
    # ------------------------------------------------------------------
    def _build_pages(self) -> None:
        self.container = ctk.CTkFrame(self, corner_radius=0, fg_color=BG)
        self.container.grid(row=1, column=1, sticky="nsew")
        self.container.grid_rowconfigure(0, weight=1)
        self.container.grid_columnconfigure(0, weight=1)

        self.pages = {
            "home": self._create_home_page(),
            "detect": self._create_detect_page(),
            "history": self._create_history_page(),
            "data": self._create_data_page(),
            "stats": self._create_stats_page(),
            "settings": self._create_settings_page(),
            "about": self._create_about_page(),
        }

    def show_page(self, key: str) -> None:
        # Khi rời trang Nhận diện, luôn trả menu điều hướng về trạng thái hiển thị.
        if key != "detect" and getattr(self, "_preview_expanded", False):
            try:
                self.sidebar.grid()
                self.expand_preview_btn.configure(text="⛶  Tập trung")
                self._preview_expanded = False
            except Exception:
                pass
        for name, frame in self.pages.items():
            frame.grid_remove()
            self.nav_buttons[name].configure(
                fg_color=BLUE if name == key else "transparent",
                text_color=TEXT if name == key else MUTED
            )

        self.pages[key].grid(row=0, column=0, sticky="nsew")
        self._schedule_preview_fit()

        if key == "home":
            self.refresh_home_dashboard()
        elif key == "history":
            self.refresh_history()
        elif key == "stats":
            self.refresh_stats()
        elif key == "data":
            self.check_database_now()

    # ------------------------------------------------------------------
    # HOME PAGE
    # ------------------------------------------------------------------
    def _create_home_page(self):
        """Fixed workspace: only the result table scrolls, never the whole dashboard."""
        page = ctk.CTkFrame(self.container, fg_color=BG, corner_radius=0)
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(1, weight=1)

        toolbar = ctk.CTkFrame(page, fg_color=CARD, corner_radius=10,
                               border_width=1, border_color=BORDER)
        toolbar.grid(row=0, column=0, sticky="ew", padx=12, pady=(10, 8))
        toolbar.grid_columnconfigure(3, weight=1)
        self.home_source_buttons = []
        for col, title, action, width in (
            (0, "Chọn ảnh", self.choose_image, 94),
            (1, "Chọn video", self.choose_video, 108),
            (2, "Camera", self.choose_camera, 84),
        ):
            btn = ctk.CTkButton(toolbar, text=title, height=36, width=width,
                          fg_color=CARD_2, hover_color=CARD_3,
                          border_width=1, border_color=BORDER, command=action)
            btn.grid(row=0, column=col, padx=(8 if col == 0 else 3, 3), pady=(8, 5))
            self.home_source_buttons.append(btn)
        self.home_file_entry = ctk.CTkEntry(toolbar, height=36, width=80,
                    fg_color=BG, border_color=BORDER, text_color=TEXT)
        self.home_file_entry.grid(row=0, column=3, sticky="ew", padx=6)
        self.home_file_entry.insert(0, "Chưa chọn tệp")
        self.home_file_entry.configure(state="disabled")
        self.home_detect_btn = ctk.CTkButton(toolbar, text="▶  Bắt đầu nhận diện",
            height=36, width=158, fg_color=BLUE, hover_color=PURPLE,
            font=ctk.CTkFont(size=13, weight="bold"), command=self.start_detection)
        self.home_detect_btn.grid(row=0, column=4, padx=3)
        self.home_stop_btn = ctk.CTkButton(toolbar, text="■  Dừng", height=36, width=76,
            fg_color=CARD_2, hover_color="#6F2835", state="disabled",
            command=self._stop_active_source)
        self.home_stop_btn.grid(row=0, column=5, padx=(3, 8))

        options = ctk.CTkFrame(toolbar, fg_color="transparent")
        options.grid(row=1, column=0, columnspan=6, sticky="ew", padx=8, pady=(0, 7))
        ctk.CTkLabel(options, text="Model", text_color=MUTED, font=ctk.CTkFont(size=12)).pack(side="left", padx=(0, 5))
        self.model_menu = ctk.CTkOptionMenu(options, values=list(MODEL_OPTIONS.keys()),
             width=232, height=28, fg_color=CARD_2, button_color=CARD_3,
             command=self._on_model_change, font=ctk.CTkFont(size=11))
        settings = get_app_settings()
        from .gpu_profile import gpu_vram_gb, choose_default_model
        default_model = choose_default_model(settings.get("cuda_default_model", "yolo11m.pt"),
            settings.get("cpu_default_model", "yolo11s.pt"),
            gpu_vram_gb() if self.detector.inference_device != "cpu" else None)
        self.model_menu.set(MODEL_FILE_TO_LABEL.get(default_model, "YOLO11s • Cân bằng / khuyên dùng"))
        self.detector.set_model(default_model)
        self.model_menu.pack(side="left", padx=(0, 10))
        self.home_helmet_switch = ctk.CTkSwitch(options, text="Mũ bảo hiểm",
            variable=self.helmet_var, text_color=TEXT, font=ctk.CTkFont(size=12), width=112)
        self.home_helmet_switch.pack(side="left", padx=(0, 5))
        self.helmet_status_label = ctk.CTkLabel(options, text="Chưa kiểm tra model", text_color=YELLOW,
            font=ctk.CTkFont(size=11))
        self.helmet_status_label.pack(side="left", padx=2)
        ctk.CTkButton(options, text="Kiểm tra", width=66, height=28, fg_color=CARD_2,
            command=self._check_helmet_model).pack(side="left", padx=5)
        ctk.CTkButton(options, text="Tùy chọn", width=72, height=28, fg_color=CARD_2,
            command=lambda: self.show_page("detect")).pack(side="right")
        self.after(150, self._check_helmet_model)

        workspace = ctk.CTkFrame(page, fg_color="transparent")
        workspace.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 8))
        workspace.grid_columnconfigure(0, weight=7, uniform="work")
        workspace.grid_columnconfigure(1, weight=5, uniform="work")
        workspace.grid_rowconfigure(0, weight=1)
        video_card = ctk.CTkFrame(workspace, fg_color=CARD, corner_radius=10,
                                  border_width=1, border_color=BORDER)
        video_card.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        video_card.grid_propagate(False)
        video_card.grid_columnconfigure(0, weight=1)
        video_card.grid_rowconfigure(1, weight=1)
        head = ctk.CTkFrame(video_card, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew", padx=10, pady=(6, 4))
        ctk.CTkLabel(head, text="Kết quả nhận diện", text_color=TEXT,
            font=ctk.CTkFont(size=15, weight="bold")).pack(side="left")
        self.home_status = ctk.CTkLabel(head, text="● Sẵn sàng", text_color=GREEN,
            font=ctk.CTkFont(size=11), anchor="e")
        self.home_status.pack(side="right", padx=(4, 0))
        preview_host = ctk.CTkFrame(video_card, fg_color="#071320", corner_radius=8)
        preview_host.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 5))
        preview_host.grid_propagate(False)
        preview_host.grid_columnconfigure(0, weight=1)
        preview_host.grid_rowconfigure(0, weight=1)
        self.home_preview_label = ctk.CTkLabel(preview_host,
            text="Chưa có ảnh hoặc video\nChọn nguồn từ thanh công cụ phía trên",
            text_color=MUTED, font=ctk.CTkFont(size=14), wraplength=300)
        self.home_preview_label.grid(row=0, column=0, sticky="nsew", padx=2, pady=2)
        preview_host.bind("<Configure>", self._schedule_preview_fit)

        video_footer = ctk.CTkFrame(video_card, fg_color="#0A1B30", corner_radius=7)
        video_footer.grid(row=2, column=0, sticky="ew", padx=8, pady=(0, 8))
        video_footer.grid_columnconfigure(1, weight=1)
        self.home_pause_btn = ctk.CTkButton(video_footer, text="Tạm dừng", width=82, height=29,
            fg_color=CARD_2, state="disabled", command=self.toggle_video_pause)
        self.home_pause_btn.grid(row=0, column=0, padx=5, pady=4)
        self.home_video_info = ctk.CTkLabel(video_footer, text="Chưa chạy", text_color=MUTED,
            anchor="w", font=ctk.CTkFont(size=11))
        self.home_video_info.grid(row=0, column=1, sticky="ew", padx=4)
        ctk.CTkButton(video_footer, text="Xem lớn", width=68, height=29, fg_color=CARD_2,
            command=self.open_large_preview).grid(row=0, column=2, padx=5)

        right = ctk.CTkFrame(workspace, fg_color="transparent")
        right.grid(row=0, column=1, sticky="nsew", padx=(5, 0))
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)
        stats = ctk.CTkFrame(right, fg_color=CARD, corner_radius=10, border_width=1, border_color=BORDER)
        stats.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self.home_stats_title = ctk.CTkLabel(stats, text="Thống kê phiên hiện tại", text_color=TEXT,
            font=ctk.CTkFont(size=15, weight="bold"))
        self.home_stats_title.pack(fill="x", padx=12, pady=(6, 3), anchor="w")
        self.home_stats_grid = ctk.CTkFrame(stats, fg_color="transparent")
        self.home_stats_grid.pack(fill="x", padx=10)
        self.home_stats_grid.grid_columnconfigure(0, weight=1)
        self.home_stat_labels = {}
        for i, name in enumerate(("Ô tô", "Xe máy", "Xe tải", "Xe buýt", "Xe đạp", "Người")):
            line = ctk.CTkFrame(self.home_stats_grid, fg_color=CARD_2 if i % 2 == 0 else "transparent", corner_radius=3)
            line.grid(row=i, column=0, sticky="ew")
            line.grid_columnconfigure(0, weight=1)
            kind = ("car", "motorcycle", "truck", "bus", "bicycle", "person")[i]
            pictogram = icon_image(kind, 24, (116, 204, 255))
            pictogram_ui = ctk.CTkImage(light_image=pictogram, dark_image=pictogram, size=(19,19))
            ctk.CTkLabel(line, text=name, image=pictogram_ui, compound="left", height=24, text_color=TEXT, anchor="w",
                font=ctk.CTkFont(size=12)).grid(row=0, column=0, sticky="w", padx=8)
            value = ctk.CTkLabel(line, text="0", height=22, text_color=TEXT,
                font=ctk.CTkFont(size=13, weight="bold"), width=44)
            value.grid(row=0, column=1, padx=5)
            self.home_stat_labels[name] = value
        self.home_total = ctk.CTkLabel(stats, text="Phương tiện: 0   |   Người: 0", height=27,
            fg_color="#1158A4", corner_radius=5, font=ctk.CTkFont(size=13, weight="bold"))
        self.home_total.pack(fill="x", padx=10, pady=(5, 2))
        self.home_crossings = ctk.CTkLabel(stats, text="Lượt qua vạch: 0", text_color=MUTED,
            height=21, font=ctk.CTkFont(size=11))
        self.home_crossings.pack(anchor="w", padx=12, pady=(0, 3))

        plates = ctk.CTkFrame(right, fg_color=CARD, corner_radius=10, border_width=1, border_color=BORDER)
        plates.grid(row=1, column=0, sticky="nsew")
        plates.grid_propagate(False)
        plates.grid_columnconfigure(0, weight=1)
        plates.grid_rowconfigure(1, weight=1)
        plate_head = ctk.CTkFrame(plates, fg_color="transparent")
        plate_head.grid(row=0, column=0, columnspan=2, sticky="ew", padx=8, pady=5)
        ctk.CTkLabel(plate_head, text="Biển số phiên hiện tại", text_color=TEXT,
            font=ctk.CTkFont(size=14, weight="bold")).pack(side="left")
        ctk.CTkButton(plate_head, text="Lịch sử", width=70, height=28,
            fg_color=CARD_2, command=lambda: self.show_page("history")).pack(side="right")
        columns = ("plate", "vehicle", "color", "track", "ocr")
        style = ttk.Style(self)
        style.configure("HP.Treeview", rowheight=25, font=("Segoe UI", 10), background=CARD,
            fieldbackground=CARD, foreground=TEXT)
        style.configure("HP.Treeview.Heading", font=("Segoe UI", 9, "bold"), background=CARD_3)
        self.home_plate_tree = ttk.Treeview(plates, columns=columns, style="HP.Treeview", show="headings", height=3)
        for col, title, width, minimum in zip(columns, ("Biển số", "Loại xe", "Màu", "ID", "OCR"),
                    (105, 72, 58, 38, 53), (75, 52, 45, 30, 42)):
            self.home_plate_tree.heading(col, text=title)
            self.home_plate_tree.column(col, width=width, minwidth=minimum, anchor="center", stretch=True)
        self.home_plate_tree.grid(row=1, column=0, sticky="nsew", padx=(8, 0))
        scroll = ctk.CTkScrollbar(plates, command=self.home_plate_tree.yview)
        scroll.grid(row=1, column=1, sticky="ns", padx=(2, 5))
        self.home_plate_tree.configure(yscrollcommand=scroll.set)
        hscroll = ctk.CTkScrollbar(plates, orientation="horizontal", command=self.home_plate_tree.xview, height=9)
        hscroll.grid(row=2, column=0, sticky="ew", padx=(8, 0))
        self.home_plate_tree.configure(xscrollcommand=hscroll.set)
        self.home_recent_notice = ctk.CTkLabel(plates, text="Chưa nhận diện biển số trong phiên này.",
            text_color=MUTED, font=ctk.CTkFont(size=11), anchor="w", height=22)
        self.home_recent_notice.grid(row=3, column=0, columnspan=2, sticky="ew", padx=8, pady=(0, 4))
        self._home_plate_rows = None

        bottom = ctk.CTkFrame(page, fg_color=CARD, corner_radius=10, border_width=1, border_color=BORDER)
        bottom.grid(row=2, column=0, sticky="ew", padx=12, pady=(0, 10))
        bottom.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(bottom, text="Nhật ký xử lý", text_color=TEXT, font=ctk.CTkFont(size=14, weight="bold"),
            anchor="w").grid(row=0, column=0, sticky="w", padx=12, pady=(5, 0))
        self.home_log = ctk.CTkLabel(bottom, text="Sẵn sàng. Chọn nguồn và bắt đầu nhận diện.",
            text_color=MUTED, anchor="w", justify="left", font=ctk.CTkFont(size=11), height=22)
        self.home_log.grid(row=1, column=0, columnspan=2, sticky="ew", padx=12)
        actions = ctk.CTkFrame(bottom, fg_color="transparent")
        actions.grid(row=0, column=1, sticky="e", padx=8, pady=5)
        for title, action, width, color in (
            ("Chi tiết", self.open_result_window, 78, CARD_3),
            ("Excel / PDF", self.open_report_export_dialog, 104, "#168A45"),
            ("CSV phiên", self.export_csv, 88, CARD_3),
            ("JSON", self.open_report_export_dialog, 65, CARD_3),
            ("Thống kê", lambda: self.show_page("stats"), 82, CARD_3),
        ):
            ctk.CTkButton(actions, text=title, height=29, width=width, fg_color=color,
                command=action, font=ctk.CTkFont(size=11)).pack(side="left", padx=3)
        self.home_progress = ctk.CTkProgressBar(bottom, progress_color=CYAN, fg_color="#183452", height=5)
        self.home_progress.grid(row=2, column=0, columnspan=2, sticky="ew", padx=12, pady=(2, 7))
        self.home_progress.set(0)
        return page

    # ------------------------------------------------------------------
    # DETECT PAGE
    # ------------------------------------------------------------------
    def _create_detect_page(self):
        page = ctk.CTkFrame(self.container, fg_color=BG)
        page.grid_columnconfigure(0, weight=16)
        page.grid_columnconfigure(1, weight=1)
        page.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(page, fg_color="transparent")
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=8, pady=(6, 5))
        header.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            header,
            text="Trung tâm nhận diện giao thông",
            text_color=TEXT,
            font=ctk.CTkFont(size=22, weight="bold"),
        ).grid(row=0, column=0, sticky="w")

        ctk.CTkLabel(
            header,
            text="Bước 1: Chọn nguồn  →  Bước 2: Chọn chế độ  →  Bước 3: Bắt đầu  →  Xem kết quả",
            text_color=MUTED,
            font=ctk.CTkFont(size=12),
        ).grid(row=1, column=0, sticky="w", pady=(3, 0))

        self.status_badge = ctk.CTkLabel(
            header,
            text="● Sẵn sàng",
            fg_color="#1F3933",
            text_color="#80B99E",
            corner_radius=18,
            padx=15,
            pady=7,
        )
        self.status_badge.grid(row=0, column=1, rowspan=2, sticky="e")

        # V20: thanh thao tác cố định. Không cần cuộn bảng cấu hình để dừng video/camera.
        quickbar = ctk.CTkFrame(page, fg_color="#1B2934", corner_radius=12,
                                border_width=1, border_color=BORDER)
        quickbar.grid(row=2, column=0, columnspan=2, sticky="ew", padx=8, pady=(0, 8))
        quickbar.grid_columnconfigure(3, weight=1)
        self.quick_start_btn = ctk.CTkButton(
            quickbar, text="▶  Bắt đầu nhận diện", height=42, width=190,
            fg_color=BLUE, hover_color="#416990", command=self.start_detection,
            font=ctk.CTkFont(size=12, weight="bold"))
        self.quick_start_btn.grid(row=0, column=0, padx=(9, 5), pady=8)
        self.quick_stop_btn = ctk.CTkButton(
            quickbar, text="■  Dừng", height=42, width=165,
            fg_color="#354358", hover_color="#354358", text_color="#BAC8D8", state="disabled",
            command=self._stop_active_source)
        self.quick_stop_btn.grid(row=0, column=1, padx=5, pady=8)
        ctk.CTkButton(
            quickbar, text="↗  Kết quả", height=42, width=110,
            fg_color="#1D2A35", text_color=TEXT, hover_color="#244666",
            command=self.open_result_window).grid(row=0, column=2, padx=5, pady=8)
        self.quick_status_label = ctk.CTkLabel(
            quickbar, text="Sẵn sàng • Chọn ảnh, video hoặc camera để bắt đầu",
            text_color="#BBD1E5", font=ctk.CTkFont(size=12), anchor="e")
        self.quick_status_label.grid(row=0, column=3, sticky="ew", padx=(5, 12))

        preview_card = ctk.CTkFrame(
            page, corner_radius=18, fg_color=CARD,
            border_width=1, border_color=BORDER
        )
        preview_card.grid(row=1, column=0, sticky="nsew", padx=(8, 4), pady=(0, 8))
        preview_card.grid_propagate(False)
        preview_card.grid_rowconfigure(1, weight=1)
        preview_card.grid_columnconfigure(0, weight=1)
        preview_card.bind("<Configure>", self._schedule_preview_fit)

        toolbar = ctk.CTkFrame(preview_card, fg_color="transparent")
        toolbar.grid(row=0, column=0, sticky="ew", padx=8, pady=8)
        toolbar.grid_columnconfigure(4, weight=1)

        ctk.CTkButton(
            toolbar, text="▧  Ảnh", width=82, height=34,
            command=self.choose_image
        ).grid(row=0, column=0, padx=(0, 7))
        ctk.CTkButton(
            toolbar, text="▶  Video", width=90, height=34,
            fg_color="#1C3249", hover_color="#294765",
            command=self.choose_video
        ).grid(row=0, column=1, padx=7)

        ctk.CTkButton(
            toolbar, text="◉  Camera", width=88, height=34,
            fg_color="#527DAB", hover_color="#416990",
            command=self.choose_camera
        ).grid(row=0, column=2, padx=7)

        ctk.CTkLabel(
            toolbar, text="Ngưỡng phát hiện", text_color="#B6CBDE"
        ).grid(row=0, column=3, padx=(18, 8))

        self.conf_slider = ctk.CTkSlider(
            toolbar, from_=0.35, to=0.90, number_of_steps=55,
            variable=self.conf_var, progress_color=CYAN
        )
        self.conf_slider.grid(row=0, column=4, sticky="ew", padx=(0, 10))
        self.conf_label = ctk.CTkLabel(
            toolbar, text=f"{self.conf_var.get():.2f}", width=42
        )
        self.conf_label.grid(row=0, column=5)
        self.conf_slider.configure(command=self._on_confidence_slider)

        self.expand_preview_btn = ctk.CTkButton(
            toolbar, text="⛶  Tập trung", width=104, height=34,
            fg_color="#527DAB", hover_color="#416990",
            command=self.toggle_preview_expand
        )
        self.expand_preview_btn.grid(row=0, column=6, padx=(12, 5))
        self.popout_preview_btn = ctk.CTkButton(
            toolbar, text="↗  Xem lớn", width=92, height=34,
            fg_color="#527DAB", hover_color="#416990",
            command=self.open_large_preview
        )
        self.popout_preview_btn.grid(row=0, column=7, padx=(5, 0))

        self.preview_label = ctk.CTkLabel(
            preview_card,
            text="Chưa có nguồn dữ liệu\n\nChọn ảnh, video hoặc camera để bắt đầu",
            text_color="#A7BDD2",
            font=ctk.CTkFont(size=17),
            fg_color="#14263A",
            corner_radius=12,
        )
        self.preview_label.grid(row=1, column=0, sticky="nsew", padx=2, pady=(0, 2))
        self.preview_label.bind("<Double-Button-1>", lambda _e: self.toggle_preview_expand())

        right = ctk.CTkScrollableFrame(
            page, corner_radius=18, fg_color=CARD, width=320,
            border_width=1, border_color=BORDER
        )
        right.grid(row=1, column=1, sticky="nsew", padx=(4, 8), pady=(0, 8))
        self.detect_right_panel = right
        self._preview_expanded = False

        ctk.CTkLabel(
            right, text="Thiết lập và kết quả",
            font=ctk.CTkFont(size=12, weight="bold"), text_color=MUTED
        ).pack(anchor="w", padx=10, pady=(10, 6))

        self.file_label = ctk.CTkLabel(
            right, text="Chưa chọn tệp", justify="left",
            wraplength=286, text_color=TEXT,
            font=ctk.CTkFont(size=12, weight="bold")
        )
        self.file_label.pack(anchor="w", padx=10, pady=(0, 6))

        # Mẫu điều chỉnh rõ mục đích: ngưỡng cao giảm cảnh báo nhầm,
        # ngưỡng thấp tìm được thêm vật thể nhưng có thể tăng nhận nhầm.
        preset_card = ctk.CTkFrame(right, fg_color="#22313D", corner_radius=10)
        preset_card.pack(fill="x", padx=10, pady=(0, 8))
        ctk.CTkLabel(
            preset_card, text="Chế độ nhận diện", anchor="w",
            text_color=TEXT, font=ctk.CTkFont(size=12, weight="bold")
        ).pack(fill="x", padx=10, pady=(9, 3))
        self.detection_preset = ctk.CTkSegmentedButton(
            preset_card,
            values=["Nhạy", "Cân bằng", "Ít nhầm"],
            command=self._apply_detection_preset,
            selected_color=BLUE, selected_hover_color="#416990",
            unselected_color="#21374F", unselected_hover_color="#224C71",
            text_color=TEXT, height=33,
        )
        self.detection_preset.pack(fill="x", padx=10, pady=(0, 5))
        self.preset_help_label = ctk.CTkLabel(
            preset_card, text="Cân bằng: phù hợp để bắt đầu kiểm tra.",
            anchor="w", text_color=MUTED, font=ctk.CTkFont(size=12),
            wraplength=285, justify="left"
        )
        self.preset_help_label.pack(fill="x", padx=10, pady=(0, 9))
        # Cấu hình hiện có được giữ nguyên cho tới khi người dùng chủ động chọn preset.
        self.detection_preset.set("Cân bằng")

        analytics_opts = ctk.CTkFrame(right, fg_color="#1C2A35", corner_radius=11, border_width=1, border_color="#31404C")
        analytics_opts.pack(fill="x", padx=10, pady=(0, 6))
        ctk.CTkLabel(
            analytics_opts, text="Tùy chọn phân tích", text_color=MUTED,
            font=ctk.CTkFont(size=12, weight="bold")
        ).pack(anchor="w", padx=10, pady=(8, 3))
        ctk.CTkSwitch(
            analytics_opts, text="ROI mặt đường", variable=self.roi_var,
            text_color="#C2D8EF", font=ctk.CTkFont(size=12)
        ).pack(anchor="w", padx=10, pady=2)
        ctk.CTkSwitch(
            analytics_opts, text="Đếm xe qua vạch + hướng", variable=self.count_line_var,
            text_color="#C2D8EF", font=ctk.CTkFont(size=12)
        ).pack(anchor="w", padx=10, pady=2)
        ctk.CTkSwitch(
            analytics_opts, text="Preview video realtime", variable=self.live_preview_var,
            text_color="#C2D8EF", font=ctk.CTkFont(size=12)
        ).pack(anchor="w", padx=10, pady=2)
        ctk.CTkSwitch(
            analytics_opts, text="Nhận diện biển số + màu biển", variable=self.anpr_var,
            text_color="#C2D8EF", font=ctk.CTkFont(size=12)
        ).pack(anchor="w", padx=10, pady=2)
        ctk.CTkSwitch(
            analytics_opts, text="Nhận diện vạch / làn đường", variable=self.lane_var,
            text_color="#C2D8EF", font=ctk.CTkFont(size=12)
        ).pack(anchor="w", padx=10, pady=2)
        # Shared BooleanVar keeps helmet controls synchronized across pages.
        self.detect_helmet_switch = ctk.CTkSwitch(
            analytics_opts, text="Mũ bảo hiểm / nón che nắng", variable=self.helmet_var,
            text_color="#C2D8EF", font=ctk.CTkFont(size=12)
        )
        self.detect_helmet_switch.pack(anchor="w", padx=10, pady=(2, 2))
        helmet_row = ctk.CTkFrame(analytics_opts, fg_color="transparent")
        helmet_row.pack(fill="x", padx=10, pady=(0, 5))
        self.detect_helmet_status_label = ctk.CTkLabel(
            helmet_row, text="Kiểm tra model mũ...", text_color=YELLOW,
            font=ctk.CTkFont(size=11), anchor="w"
        )
        self.detect_helmet_status_label.pack(side="left", fill="x", expand=True)
        ctk.CTkButton(
            helmet_row, text="Kiểm tra", width=72, height=26,
            fg_color=CARD_2, command=self._check_helmet_model
        ).pack(side="right")
        ctk.CTkSwitch(
            analytics_opts, text="Nghi cầm ĐT / lái một tay", variable=self.phone_var,
            text_color="#C2D8EF", font=ctk.CTkFont(size=12)
        ).pack(anchor="w", padx=10, pady=(2, 2))
        phone_row = ctk.CTkFrame(analytics_opts, fg_color="transparent")
        phone_row.pack(fill="x", padx=10, pady=(0, 8))
        self.phone_status_label = ctk.CTkLabel(
            phone_row, text="Chưa kiểm tra model điện thoại", text_color=YELLOW,
            font=ctk.CTkFont(size=11), anchor="w")
        self.phone_status_label.pack(side="left", fill="x", expand=True)
        ctk.CTkButton(phone_row, text="Kiểm tra", width=72, height=26,
                      fg_color=CARD_2, command=self._check_phone_model).pack(side="right")

        self.detect_btn = ctk.CTkButton(
            right, text="▶  Bắt đầu phân tích",
            height=42, corner_radius=11, fg_color=BLUE,
            hover_color=PURPLE,
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self.start_detection
        )
        self.detect_btn.pack(fill="x", padx=10, pady=(0, 6))

        self.pause_video_btn = ctk.CTkButton(
            right, text="⏸  Tạm dừng video", height=32,
            fg_color="#527DAB", hover_color="#416990",
            state="disabled", command=self.toggle_video_pause
        )
        self.pause_video_btn.pack(fill="x", padx=10, pady=(0, 6))

        # Gom các thao tác phụ thành hai cột để dành thêm chiều cao cho kết quả nhận diện.
        utility_row = ctk.CTkFrame(right, fg_color="transparent")
        utility_row.pack(fill="x", padx=10, pady=(0, 6))
        utility_row.grid_columnconfigure((0, 1), weight=1)
        ctk.CTkButton(
            utility_row, text="◉  SQL Server", height=32,
            fg_color="#1F3953", hover_color="#2C4967",
            command=self.check_database_now
        ).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ctk.CTkButton(
            utility_row, text="⇩  Báo cáo PRO", height=32,
            fg_color="#1F3953", hover_color="#2C4967",
            command=self.open_report_export_dialog
        ).grid(row=0, column=1, sticky="ew", padx=(4, 0))

        utility_row_2 = ctk.CTkFrame(right, fg_color="transparent")
        utility_row_2.pack(fill="x", padx=10, pady=(0, 6))
        utility_row_2.grid_columnconfigure((0, 1), weight=1)
        ctk.CTkButton(
            utility_row_2, text="▣  Thư mục", height=32,
            fg_color="#1F3953", hover_color="#2C4967",
            command=self.open_output_folder
        ).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ctk.CTkButton(
            utility_row_2, text="↗  Kết quả lớn", height=32,
            fg_color="#527DAB", hover_color="#416990",
            command=self.open_result_window
        ).grid(row=0, column=1, sticky="ew", padx=(4, 0))

        self.progress = ctk.CTkProgressBar(
            right, progress_color=CYAN, fg_color="#304961"
        )
        self.progress.set(0)
        self.progress.pack(fill="x", padx=10, pady=(2, 5))

        self.live_info_label = ctk.CTkLabel(
            right,
            text=f"Realtime Vision • {self.detector.device_label}\nANPR / Lane / OCR: sẵn sàng",
            text_color="#A9D0F2", font=ctk.CTkFont(size=11), justify="left", anchor="w",
            wraplength=292
        )
        self.live_info_label.pack(fill="x", padx=10, pady=(0, 5))

        result_head = ctk.CTkFrame(right, fg_color="transparent")
        result_head.pack(fill="x", padx=10, pady=(2, 5))
        ctk.CTkLabel(
            result_head, text="KẾT QUẢ NHẬN DIỆN", text_color="#C1D6EA",
            font=ctk.CTkFont(size=12, weight="bold")
        ).pack(side="left")
        ctk.CTkLabel(
            result_head, text="• Chỉ có kết quả khi xử lý", text_color=MUTED,
            font=ctk.CTkFont(size=11)
        ).pack(side="right")

        self.summary_box = ctk.CTkTextbox(
            right, height=225, corner_radius=12,
            fg_color="#101E31", border_width=1, border_color="#2C4662",
            text_color="#D6E8FA", font=("Consolas", 13),
            wrap="word"
        )
        self.summary_box.pack(fill="x", padx=10, pady=(0, 10))
        self.summary_box.bind("<Double-Button-1>", lambda _e: self.open_result_window())
        self._set_summary_text("Chưa có kết quả.")
        ctk.CTkLabel(
            right, text="Lưu ý: confidence là độ tin cậy dự đoán, không phải tỷ lệ chính xác.",
            text_color=MUTED, justify="left", wraplength=290,
            font=ctk.CTkFont(size=12)
        ).pack(fill="x", padx=10, pady=(0, 10))
        return page

    # ------------------------------------------------------------------
    # CHOOSE FILE / DETECT
    # ------------------------------------------------------------------
    def _apply_detection_preset(self, preset: str) -> None:
        """Chỉ thay ngưỡng hiển thị; không giả định độ chính xác đã cải thiện."""
        choices = {
            "Nhạy": (0.35, "Phát hiện nhiều hơn; dễ xuất hiện nhận nhầm."),
            "Cân bằng": (0.50, "Điểm bắt đầu hợp lý, cần kiểm tra theo video thực tế."),
            "Ít nhầm": (0.70, "Lọc chặt hơn; có thể bỏ sót xe nhỏ hoặc xa."),
        }
        if preset not in choices:
            return
        threshold, hint = choices[preset]
        self.conf_var.set(threshold)
        self.conf_label.configure(text=f"{threshold:.2f}")
        self.preset_help_label.configure(text=hint)
        if hasattr(self, "settings_conf_label"):
            self.settings_conf_label.configure(text=f"{threshold:.2f}")

    def _on_confidence_slider(self, value: float) -> None:
        self.conf_label.configure(text=f"{value:.2f}")
        if hasattr(self, "preset_help_label"):
            self.preset_help_label.configure(
                text="Ngưỡng tùy chỉnh: tăng để bớt nhận nhầm, giảm để bớt bỏ sót."
            )

    def _on_model_change(self, label: str) -> None:
        if self._processing_active:
            return
        model_file = MODEL_OPTIONS.get(label, "yolo11m.pt")
        self.detector.set_model(model_file)
        if hasattr(self, "settings_model_label"):
            self.settings_model_label.configure(
                text=f"{model_file} • YOLO11"
            )
        if hasattr(self, "home_status"):
            self.home_status.configure(
                text=f"● Model: {model_file}", text_color=CYAN
            )

    def _choose_by_current_mode(self) -> None:
        if self.current_source_type == "video":
            self.choose_video()
        elif self.current_source_type == "camera":
            self.choose_camera()
        else:
            self.choose_image()

    def toggle_preview_expand(self) -> None:
        """Mở rộng vùng kết quả bằng cách ẩn sidebar nhưng vẫn giữ bảng điều khiển.

        Cách này tăng đáng kể chiều rộng ảnh/video trên màn hình DPI cao mà người dùng
        vẫn nhìn thấy nút Dừng/Tạm dừng, tiến trình và kết quả ANPR ở bên phải.
        """
        if not hasattr(self, "sidebar"):
            return
        if self._preview_expanded:
            self.sidebar.grid()
            self.expand_preview_btn.configure(text="⛶  Tập trung")
            self._preview_expanded = False
        else:
            self.sidebar.grid_remove()
            self.expand_preview_btn.configure(text="↙  Hiện menu")
            self._preview_expanded = True
        self.after(100, self._refresh_preview_fit)

    def _refresh_preview_fit(self) -> None:
        if hasattr(self, "_last_preview_pil") and self._last_preview_pil is not None:
            self._set_preview_image(self._last_preview_pil, remember=False)

    def open_large_preview(self) -> None:
        """Mở cửa sổ preview lớn, resizable, phù hợp demo trên máy chiếu."""
        if self._preview_window is not None:
            try:
                if self._preview_window.winfo_exists():
                    self._preview_window.lift()
                    self._preview_window.focus_force()
                    return
            except Exception:
                pass
        win = ctk.CTkToplevel(self)
        win.title("YOLO Traffic Manager — Kết quả nhận diện lớn")
        win.geometry("1650x940")
        win.minsize(980, 620)
        win.configure(fg_color="#17293F")
        label = ctk.CTkLabel(
            win, text="Chưa có kết quả", fg_color="#17293F", text_color="#AEC5DD"
        )
        label.pack(fill="both", expand=True, padx=8, pady=8)
        self._preview_window = win
        self._preview_window_label = label
        win.protocol("WM_DELETE_WINDOW", self._close_large_preview)
        win.bind("<Escape>", lambda _e: self._close_large_preview())
        self.after(80, self._refresh_preview_fit)

    def _close_large_preview(self) -> None:
        try:
            if self._preview_window is not None:
                self._preview_window.destroy()
        except Exception:
            pass
        self._preview_window = None
        self._preview_window_label = None

    def choose_image(self) -> None:
        if self._processing_active:
            return
        path = filedialog.askopenfilename(
            title="Chọn ảnh",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.current_source_type = "image"
            self.current_file = path
            self._update_selected_file_ui(Path(path).name)
            self._show_image(path)
            self.status_badge.configure(text="● Đã chọn ảnh", text_color=CYAN)
            self.home_status.configure(text="● Đã chọn ảnh", text_color=CYAN)

    def choose_video(self) -> None:
        if self._processing_active:
            return
        path = filedialog.askopenfilename(
            title="Chọn video",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv *.m4v"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.current_source_type = "video"
            self.current_file = path
            self._update_selected_file_ui(Path(path).name)

            # Hiện frame đầu tiên ngay trong khung Kết quả nhận diện.
            cap = cv2.VideoCapture(path)
            ok, first_frame = cap.read()
            cap.release()
            if ok and first_frame is not None:
                self._show_cv_frame(first_frame)
            else:
                text = (
                    f"VIDEO ĐÃ CHỌN\n\n{Path(path).name}\n\n"
                    "Nhấn BẮT ĐẦU NHẬN DIỆN."
                )
                self.preview_label.configure(image=None, text=text)
                self.preview_label.image = None
                self.home_preview_label.configure(image=None, text=text)
                self.home_preview_label.image = None

            self.status_badge.configure(text="● Đã chọn video", text_color=CYAN)
            self.home_status.configure(text="● Đã chọn video", text_color=CYAN)
            self.live_info_label.configure(
                text="Video sẽ vừa phát vừa nhận diện YOLO trong khung bên trái."
            )

    def choose_camera(self) -> None:
        """Chọn camera máy tính làm nguồn nhận diện realtime."""
        if self._processing_active or self._camera_running:
            return

        self.current_source_type = "camera"
        self.current_file = f"camera://{self.camera_index}"
        camera_name = f"Camera máy tính #{self.camera_index}"
        self._update_selected_file_ui(camera_name)

        text = (
            f"CAMERA ĐÃ SẴN SÀNG\n\n{camera_name}\n\n"
            "Nhấn BẮT ĐẦU NHẬN DIỆN.\n"
            "Khi chạy, hình camera + bounding box YOLO sẽ hiện trực tiếp tại đây."
        )
        self.preview_label.configure(image=None, text=text)
        self.preview_label.image = None
        self.home_preview_label.configure(image=None, text=text)
        self.home_preview_label.image = None

        self.status_badge.configure(
            text="● Đã chọn Camera", text_color=CYAN
        )
        self.home_status.configure(
            text="● Đã chọn Camera", text_color=CYAN
        )
        self.live_info_label.configure(
            text=f"Camera {self.camera_index}: sẵn sàng mở realtime"
        )

    def stop_camera(self) -> None:
        if not self._camera_running:
            return
        self.camera_stop_event.set()
        self.status_badge.configure(
            text="● Đang dừng camera...", text_color=YELLOW
        )
        self.home_status.configure(
            text="● Đang dừng camera...", text_color=YELLOW
        )
        self.detect_btn.configure(state="disabled", text="⏳ ĐANG DỪNG...")
        self.home_detect_btn.configure(state="disabled", text="⏳ ĐANG DỪNG...")
        self.quick_stop_btn.configure(state="disabled", text="⏳ ĐANG DỪNG...", fg_color="#854D0E", text_color="#FFFFFF")
        self.quick_status_label.configure(text="Đã nhận lệnh dừng • Chờ frame AI hiện tại kết thúc")

    def stop_video(self) -> None:
        if not self._video_running:
            return
        self.video_stop_event.set()
        self.video_pause_event.clear()
        self._video_paused = False
        self.status_badge.configure(
            text="● Đang dừng video...", text_color=YELLOW
        )
        self.home_status.configure(
            text="● Đang dừng video...", text_color=YELLOW
        )
        self.detect_btn.configure(state="disabled", text="⏳ ĐANG DỪNG...")
        self.home_detect_btn.configure(state="disabled", text="⏳ ĐANG DỪNG...")
        self.quick_stop_btn.configure(state="disabled", text="⏳ ĐANG DỪNG...", fg_color="#854D0E", text_color="#FFFFFF")
        self.quick_status_label.configure(text="Đã nhận lệnh dừng • Chờ frame AI hiện tại kết thúc")

    def toggle_video_pause(self) -> None:
        """Tạm dừng/tiếp tục video nhưng giữ nguyên YOLO tracker và tiến trình ANPR."""
        if not self._video_running:
            return
        if self._video_paused:
            self.video_pause_event.clear()
            self._video_paused = False
            self.home_pause_btn.configure(text="Tạm dừng")
            self.pause_video_btn.configure(text="⏸  Tạm dừng video", fg_color="#527DAB")
            self.status_badge.configure(text="● Video đang phát + nhận diện", text_color=GREEN)
            self.home_status.configure(text="● Video đang phát + nhận diện", text_color=GREEN)
        else:
            self.video_pause_event.set()
            self._video_paused = True
            self.home_pause_btn.configure(text="Tiếp tục")
            self.pause_video_btn.configure(text="▶  TIẾP TỤC VIDEO", fg_color="#7051B8")
            self.status_badge.configure(text="● Video đang tạm dừng", text_color=YELLOW)
            self.home_status.configure(text="● Video đang tạm dừng", text_color=YELLOW)

    def _update_selected_file_ui(self, filename: str) -> None:
        self.file_label.configure(text=filename)
        self._last_preview_pil = None
        self.current_summary = {}
        self.current_output = None
        self._update_home_counts({})
        self._update_home_plates([])
        self.home_video_info.configure(text="Chưa chạy")
        self._set_progress(0)
        self._set_summary_text("Chưa có kết quả cho nguồn hiện tại.")
        self.home_log.configure(text="Đã chọn nguồn • Sẵn sàng nhận diện")

        self.home_file_entry.configure(state="normal")
        self.home_file_entry.delete(0, "end")
        self.home_file_entry.insert(0, filename)
        self.home_file_entry.configure(state="disabled")

    def _stop_active_source(self) -> None:
        """Dừng nguồn hiện tại, kể cả ảnh đang chạy OCR nhiều bước."""
        if self._camera_running:
            self.stop_camera()
        elif self._video_running:
            self.stop_video()
        elif self._processing_active:
            self.stop_image()

    def stop_image(self) -> None:
        if not self._processing_active or self.current_source_type != "image":
            return
        self.image_stop_event.set()
        self.status_badge.configure(text="● Đang dừng nhận diện ảnh...", text_color=YELLOW)
        self.home_status.configure(text="● Đang dừng nhận diện ảnh...", text_color=YELLOW)
        self.quick_status_label.configure(text="Đã yêu cầu dừng • Chờ bước AI hiện tại kết thúc")
        self.quick_stop_btn.configure(state="disabled", text="⏳ ĐANG DỪNG...", fg_color="#854D0E", text_color="#FFFFFF")
        self.detect_btn.configure(state="disabled", text="⏳ ĐANG DỪNG...")
        self.home_detect_btn.configure(state="disabled", text="⏳ ĐANG DỪNG...")

    def _check_helmet_model(self) -> bool:
        from .config import ROOT_DIR
        settings = get_app_settings()
        path = Path(settings.get("violation_helmet_model", "models/helmet.pt"))
        if not path.is_absolute():
            path = ROOT_DIR / path
        ready = path.is_file() and path.stat().st_size > 100_000
        # Status is shared across Home and Recognition pages.
        for label_name in ("helmet_status_label", "detect_helmet_status_label"):
            label = getattr(self, label_name, None)
            if label is not None:
                label.configure(
                    text="Có model • cần thử nón thường" if ready else "Thiếu models/helmet.pt",
                    text_color=GREEN if ready else YELLOW,
                )
        return ready

    def _check_phone_model(self) -> bool:
        from .config import ROOT_DIR
        settings = get_app_settings()
        path = Path(settings.get("phone_use_model", "models/phone_use.pt"))
        if not path.is_absolute():
            path = ROOT_DIR / path
        ready = path.is_file() and path.stat().st_size > 100_000
        coco = Path(self.detector.requested_model or settings["model"])
        if not coco.is_absolute(): coco = ROOT_DIR / coco
        has_coco = coco.is_file()
        has_pose = (ROOT_DIR / "yolo11n-pose.pt").is_file()
        label = getattr(self, "phone_status_label", None)
        if label is not None:
            label.configure(text=f"File: chuyên dụng {'có' if ready else 'thiếu'} | COCO {'có' if has_coco else 'thiếu'} | Pose {'có' if has_pose else 'thiếu'}",
                            text_color=GREEN if ready or has_coco or has_pose else YELLOW)
        return ready or has_coco or has_pose

    def start_detection(self) -> None:
        dialog = getattr(self, "_benchmark_dialog", None)
        if dialog is not None and dialog.winfo_exists() and dialog.running():
            messagebox.showwarning("Benchmark", "Dừng benchmark trước khi nhận diện.")
            return
        if self._processing_active:
            return
        if not self.current_file:
            messagebox.showwarning(
                "Thông báo",
                "Vui lòng chọn ảnh, video hoặc Camera trước."
            )
            return

        if self.helmet_var.get() and not self._check_helmet_model():
            messagebox.showwarning("Thiếu model mũ bảo hiểm",
                "Chưa tìm thấy model hợp lệ models/helmet.pt.\n"
                "Hãy chạy CAI_MODEL_MU_BAO_HIEM.bat rồi thử lại.\n"
                "Phần mềm vẫn nhận diện người và phương tiện nếu tắt mục mũ bảo hiểm.")
            return
        self.detector.runtime_helmet_enabled = bool(self.helmet_var.get())
        self.image_stop_event.clear()
        self._active_roi = bool(self.roi_var.get())
        self._active_count_line = bool(self.count_line_var.get())
        self._active_live_preview = bool(self.live_preview_var.get())
        self._active_anpr = bool(self.anpr_var.get())
        self._active_lane = bool(self.lane_var.get())
        self.detector.runtime_anpr_enabled = self._active_anpr
        self.detector.runtime_lane_enabled = self._active_lane
        self.detector.runtime_sign_enabled = False  # V47: disabled and removed from UI.
        self.detector.runtime_phone_enabled = bool(self.phone_var.get())
        if self.detector.runtime_phone_enabled:
            try:
                self.detector.validate_phone_model()
            except Exception as exc:
                self.phone_var.set(False)
                self.detector.runtime_phone_enabled = False
                # Optional experimental model must never block vehicle/helmet/ANPR demo.
                label = getattr(self, "phone_status_label", None)
                if label is not None:
                    label.configure(text="Điện thoại: chưa sẵn sàng (đã tắt)", text_color=YELLOW)
                print(f"[PHONE] Tắt tính năng tùy chọn: {exc}")

        if self.current_source_type == "camera":
            self.camera_stop_event.clear()
            self._camera_running = True
        elif self.current_source_type == "video":
            self.video_stop_event.clear()
            self.video_pause_event.clear()
            self._video_paused = False
            self._video_running = True

        if bool(get_app_settings().get("auto_expand_preview_on_detect", False)) and not self._preview_expanded:
            self.toggle_preview_expand()
        self.current_summary = {}
        self.current_output = None
        self._update_home_counts({})
        self._update_home_plates([])
        self._set_processing_state(True)
        self._set_summary_text("Đang xử lý nguồn hiện tại…")
        self.home_log.configure(text="Đang xử lý nguồn hiện tại…")
        threading.Thread(
            target=self._run_detection, daemon=True
        ).start()

    def _set_processing_state(self, processing: bool) -> None:
        self._processing_active = bool(processing)
        if hasattr(self, "home_stop_btn"):
            self.home_stop_btn.configure(state="normal" if processing else "disabled")
            self.home_pause_btn.configure(state="normal" if processing and self.current_source_type == "video" else "disabled", text="Tạm dừng")
            self.model_menu.configure(state="disabled" if processing else "normal")
            self.home_helmet_switch.configure(state="disabled" if processing else "normal")
            if hasattr(self, "detect_helmet_switch"):
                self.detect_helmet_switch.configure(state="disabled" if processing else "normal")
            for button in self.home_source_buttons:
                button.configure(state="disabled" if processing else "normal")
        # Trạng thái nút cố định đồng bộ với toàn bộ nguồn xử lý.
        if hasattr(self, "quick_start_btn"):
            self.quick_start_btn.configure(state="disabled" if processing else "normal")
            self.quick_stop_btn.configure(
                state="normal" if processing else "disabled",
                text="■ DỪNG XỬ LÝ" if processing else "■ DỪNG (CHƯA CHẠY)",
                fg_color="#DC3545" if processing else "#354358",
                hover_color="#A91E30" if processing else "#354358",
                text_color="#FFFFFF" if processing else "#BAC8D8")
            self.quick_status_label.configure(
                text=("Đang xử lý • Dùng Dừng để kết thúc an toàn" if processing
                      else "Sẵn sàng • Có thể chọn nguồn mới"))
        if processing:
            self.pause_video_btn.configure(state="disabled", text="⏸  Tạm dừng video", fg_color="#527DAB")
            if self.current_source_type == "camera":
                self.detect_btn.configure(
                    state="normal",
                    text="■  DỪNG CAMERA",
                    command=self.stop_camera,
                    fg_color="#B4232E",
                    hover_color="#8F1D26",
                )
                self.home_detect_btn.configure(
                    state="normal",
                    text="■   Dừng Camera",
                    command=self.stop_camera,
                    fg_color="#B4232E",
                    hover_color="#8F1D26",
                )
                self.progress.set(0.50)
                self.home_progress.set(0.50)
                self.status_badge.configure(
                    text="● Camera đang nhận diện realtime", text_color=GREEN
                )
                self.home_status.configure(
                    text="● Camera đang nhận diện realtime", text_color=GREEN
                )
            elif self.current_source_type == "video":
                self.detect_btn.configure(
                    state="normal",
                    text="■  DỪNG VIDEO",
                    command=self.stop_video,
                    fg_color="#B4232E",
                    hover_color="#8F1D26",
                )
                self.home_detect_btn.configure(
                    state="normal",
                    text="■   Dừng Video",
                    command=self.stop_video,
                    fg_color="#B4232E",
                    hover_color="#8F1D26",
                )
                self.pause_video_btn.configure(
                    state="normal", text="⏸  Tạm dừng video", fg_color="#527DAB"
                )
                self.status_badge.configure(
                    text="● Video đang phát + nhận diện", text_color=GREEN
                )
                self.home_status.configure(
                    text="● Video đang phát + nhận diện", text_color=GREEN
                )
                self.progress.set(0.03)
                self.home_progress.set(0.03)
            else:
                self.detect_btn.configure(
                    state="normal", text="■  DỪNG NHẬN DIỆN", command=self.stop_image,
                    fg_color="#B4232E", hover_color="#8F1D26"
                )
                self.home_detect_btn.configure(
                    state="normal", text="■  Dừng nhận diện", command=self.stop_image,
                    fg_color="#B4232E", hover_color="#8F1D26"
                )
                self.status_badge.configure(
                    text="● Đang nhận diện", text_color=YELLOW
                )
                self.home_status.configure(
                    text="● Đang nhận diện", text_color=YELLOW
                )
                self.progress.set(0.03)
                self.home_progress.set(0.03)
        else:
            self._camera_running = False
            self._video_running = False
            self.image_stop_event.clear()
            self.camera_stop_event.clear()
            self.video_stop_event.clear()
            self.video_pause_event.clear()
            self._video_paused = False
            self.pause_video_btn.configure(state="disabled", text="⏸  Tạm dừng video", fg_color="#527DAB")
            self.detect_btn.configure(
                state="normal",
                text="▶  BẮT ĐẦU NHẬN DIỆN",
                command=self.start_detection,
                fg_color="#287BC1",
                hover_color=PURPLE,
            )
            self.home_detect_btn.configure(
                state="normal",
                text="▶   Bắt đầu nhận diện",
                command=self.start_detection,
                fg_color=BLUE,
                hover_color=PURPLE,
            )

    def _run_detection(self) -> None:
        try:
            path = self.current_file
            assert path is not None

            confidence = float(self.conf_var.get())

            if self.current_source_type == "camera":
                frame, summary, output = self.detector.detect_camera(
                    camera_index=self.camera_index,
                    confidence=confidence,
                    frame_callback=(
                        lambda live_frame, analytics: self.after(
                            0,
                            lambda f=live_frame, a=analytics: self._update_live_video(f, a)
                        )
                    ),
                    stop_callback=self.camera_stop_event.is_set,
                    roi_enabled=self._active_roi,
                    counting_enabled=self._active_count_line,
                    lane_enabled=self._active_lane,
                )
                source_type = "camera"
                source_name = f"Camera {self.camera_index}"

            elif self.detector.is_image(path):
                frame, summary, output = self.detector.detect_image(
                    path,
                    confidence,
                    progress_callback=lambda value: self.after(
                        0, lambda v=value: self._set_progress(v)
                    ),
                    status_callback=lambda message: self.after(
                        0, lambda m=message: self._set_image_stage(m)
                    ),
                    frame_callback=lambda live_frame, _meta: self.after(
                        0, lambda f=live_frame: self._show_cv_frame(f)
                    ),
                    stop_callback=self.image_stop_event.is_set,
                )
                source_type = "image"
                source_name = Path(path).name

            elif self.detector.is_video(path):
                frame, summary, output = self.detector.detect_video(
                    path,
                    confidence,
                    progress_callback=lambda value: self.after(
                        0, lambda v=value: self._set_progress(v)
                    ),
                    frame_callback=(
                        lambda live_frame, analytics: self.after(
                            0,
                            lambda f=live_frame, a=analytics: self._update_live_video(f, a)
                        )
                    ),
                    stop_callback=self.video_stop_event.is_set,
                    pause_callback=self.video_pause_event.is_set,
                    realtime_playback=True,
                    roi_enabled=self._active_roi,
                    counting_enabled=self._active_count_line,
                    lane_enabled=self._active_lane,
                )
                source_type = "video"
                source_name = Path(path).name

            else:
                raise RuntimeError("Định dạng tệp chưa được hỗ trợ.")

            if self.current_source_type == "image" and self.image_stop_event.is_set():
                raise DetectionCancelled("Đã dừng nhận diện ảnh.")

            self.current_summary = summary
            self.current_output = output

            db_ok, db_message = self.db.save_detection(
                source_name,
                source_type,
                output,
                summary,
                events=(
                    self.detector.last_events
                    if source_type in {"video", "camera"}
                    else None
                ),
                plates=self.detector.last_plates,
                suspected_events=(self.detector.last_analytics or {}).get("suspected_events", []) if source_type == "video" else [],
            )

            self.after(
                0,
                lambda: self._finish_detection(
                    frame, summary, db_message, db_ok
                ),
            )

        except DetectionCancelled:
            self.after(0, self._finish_cancelled_detection)
        except Exception as exc:
            message = str(exc)
            self.after(0, lambda: self._handle_error(message))

    def _update_live_video(self, frame, analytics: dict) -> None:
        try:
            self._show_cv_frame(frame)
            counts = analytics.get("class_counts", {}) or {}
            self._update_home_counts(counts, crossing_count(analytics), count_method(analytics, self.current_source_type))
            if "plates" in analytics:
                self._update_home_plates(analytics["plates"])
            dirs = analytics.get("direction_counts", {}) or {}
            total = crossing_count(analytics)
            fps = float(analytics.get("fps", analytics.get("inference_fps", 0.0)) or 0.0)
            frame_no = int(analytics.get("frame", analytics.get("processed_frames", 0)) or 0)
            total_frames = int(analytics.get("total_frames", 0) or 0)
            plates = analytics.get("plates", []) or []
            plate_line = ""
            if plates:
                p0 = plates[0]
                plate_line = (
                    f"\nBiển số: {p0.get('plate_text','')} • {p0.get('plate_color','')}"
                )
            current_seconds = float(analytics.get("video_time_seconds", 0.0) or 0.0)
            duration_seconds = float(analytics.get("duration_seconds", 0.0) or 0.0)
            def _clock(value: float) -> str:
                value = max(0, int(value))
                return f"{value // 60:02d}:{value % 60:02d}"
            time_line = (
                f" • {_clock(current_seconds)}/{_clock(duration_seconds)}"
                if duration_seconds > 0 else ""
            )
            lane_line = ""
            if analytics.get("lane_enabled", False):
                lane_conf = float(analytics.get("lane_confidence", 0.0) or 0.0)
                lane_bits = ["Vạch làn: ứng viên" if lane_conf > 0 else "Vạch làn: chưa xác định"]
                if analytics.get("crosswalk", False):
                    lane_bits.append("Vạch qua đường")
                if analytics.get("stop_line_y") is not None:
                    lane_bits.append("Vạch ngang/dừng")
                lane_line = "\n" + " • ".join(lane_bits)
            phone_results = analytics.get("phone_use_observations") or []
            phone_line = (f"\nHành vi (nghi vấn cần xác minh): {sum(1 for x in phone_results if x.get('type') in {'suspected_use', 'suspected_one_hand'})}"
                          if phone_results else "")
            if hasattr(self, "home_video_info"):
                self.home_video_info.configure(text=video_status(analytics, self.current_source_type))
            self.live_info_label.configure(
                text=(
                    f"Realtime • Lượt qua vạch: {total} • FPS AI: {fps:.1f}{time_line}\n"
                    f"A→B: {int(dirs.get('A→B', 0))}   B→A: {int(dirs.get('B→A', 0))}"
                    + (f"   • Frame {frame_no}/{total_frames}" if total_frames else "")
                    + plate_line + lane_line + phone_line
                )
            )
            if analytics.get("counting_enabled", False):
                lines = [
                    "ĐANG PHÂN TÍCH REALTIME",
                    "────────────────────────",
                    f"Lượt qua vạch: {total}",
                    f"A → B: {int(dirs.get('A→B', 0))}",
                    f"B → A: {int(dirs.get('B→A', 0))}",
                    f"FPS suy luận: {fps:.1f}",
                ]
                if analytics.get("lane_enabled", False):
                    lines.append(f"Vạch/làn đường: {float(analytics.get('lane_confidence', 0.0) or 0.0):.0%}")
                    if analytics.get("crosswalk", False):
                        lines.append("Phát hiện: Vạch qua đường")
                for name, count in sorted(counts.items(), key=lambda x: int(x[1]), reverse=True):
                    lines.append(f"{name:<12}: {int(count):>3}")
                source_kind = "camera" if self.current_source_type == "camera" else "video"
                lines.insert(0, recognition_narrative(counts, source_kind, count_method(analytics, source_kind)))
                self._set_summary_text("\n".join(lines))
        except Exception:
            # Preview realtime không được phép làm hỏng tiến trình nhận diện chính.
            pass

    def _set_progress(self, value: float) -> None:
        self.progress.set(value)
        self.home_progress.set(value)

    def _set_image_stage(self, message: str) -> None:
        """Hiển thị giai đoạn; không ghi đè trạng thái chờ dừng."""
        if self.image_stop_event.is_set():
            return
        text = f"● {message}"
        self.status_badge.configure(text=text, text_color=YELLOW)
        self.home_status.configure(text=text, text_color=YELLOW)
        self.home_log.configure(text=message)
        if hasattr(self, "live_info_label"):
            self.live_info_label.configure(text=message)

    def _finish_detection(self, frame, summary, db_message, db_ok) -> None:
        user_stopped = (
            self.current_source_type == "video" and self.video_stop_event.is_set()
        ) or (
            self.current_source_type == "camera" and self.camera_stop_event.is_set()
        )
        self._set_processing_state(False)
        analytics = self.detector.last_analytics or {}
        self._set_progress(1.0 if not user_stopped else min(1.0, float(analytics.get("processed_seconds", 0) or 0) / max(float(analytics.get("duration_seconds", 0) or 0), 1e-9)))

        final_status = "● Đã dừng theo yêu cầu" if user_stopped else "● Hoàn tất"
        final_color = YELLOW if user_stopped else GREEN
        self.status_badge.configure(text=final_status, text_color=final_color)
        self.home_status.configure(text=final_status, text_color=final_color)

        if frame is not None:
            self._show_cv_frame(frame)

        final_text = self._format_summary(summary, db_message, self.detector.last_analytics)
        if self.detector.last_plates:
            final_text += "\n\nBIỂN SỐ NHẬN DIỆN"
            final_text += "\n────────────────────────"
            for plate in self.detector.last_plates[:12]:
                final_text += (
                    f"\n{plate.get('plate_text','')} | {plate.get('plate_color','')} | "
                    f"{plate.get('vehicle_type','')}"
                )
        self._set_summary_text(final_text)
        self._update_home_stat_cards(summary)
        self._update_home_plates(self.detector.last_plates or [])
        counts = {k: int(v['count']) for k, v in summary.items()}
        vehicles, people = session_totals(counts)
        event_based = count_method(analytics, self.current_source_type) in ("line_crossing", "camera_line_crossing")
        count_text = f"{vehicles} lượt xe • {people} lượt người" if event_based else f"{vehicles} phương tiện • {people} người"
        self.home_log.configure(text=f"{'Đã dừng' if user_stopped else 'Hoàn tất'} • {count_text} • "
            + ("Đã lưu SQL" if db_ok else "Chưa lưu SQL"))
        self.home_video_info.configure(text=video_status(analytics, self.current_source_type))
        if analytics:
            dirs = analytics.get("direction_counts", {}) or {}
            self.live_info_label.configure(
                text=(
                    f"{'Đã dừng' if user_stopped else 'Hoàn tất'} • Phương pháp: {analytics.get('method', 'tracking')} • "
                    f"Tổng: {analytics.get('total_counted', 0)}\n"
                    f"A→B: {int(dirs.get('A→B', 0))}   B→A: {int(dirs.get('B→A', 0))}   "
                    f"FPS: {float(analytics.get('inference_fps', 0.0) or 0.0):.1f}"
                )
            )

        if db_ok:
            self.db_side_status.configure(
                text="SQL Server: ● Đã kết nối", text_color=GREEN
            )
        else:
            self.db_side_status.configure(
                text="SQL Server: ● Chưa kết nối", text_color=RED
            )
            messagebox.showwarning("SQL Server", db_message)

        self.refresh_home_dashboard()

    def _finish_cancelled_detection(self) -> None:
        self._set_processing_state(False)
        self._set_progress(0)
        self.status_badge.configure(text="● Đã dừng theo yêu cầu", text_color=YELLOW)
        self.home_status.configure(text="● Đã dừng theo yêu cầu", text_color=YELLOW)
        self.home_log.configure(text="Đã dừng • Không lưu ảnh chưa hoàn tất")
        self.quick_status_label.configure(text="Đã dừng • Không lưu kết quả ảnh chưa hoàn tất")
        self.quick_stop_btn.configure(text="■  Dừng")

    def _handle_error(self, message: str) -> None:
        self._set_processing_state(False)
        self._set_progress(0)
        self.status_badge.configure(text="● Có lỗi", text_color=RED)
        self.home_status.configure(text="● Có lỗi", text_color=RED)
        self.home_log.configure(text="Xử lý thất bại • Xem thông báo lỗi")
        messagebox.showerror("Lỗi", message)

    # ------------------------------------------------------------------
    # SUMMARY / PREVIEW
    # ------------------------------------------------------------------
    @staticmethod
    def _format_summary(summary, db_message="", analytics=None) -> str:
        if not summary:
            result = "Không phát hiện đối tượng giao thông phù hợp."
        else:
            total = sum(int(item["count"]) for item in summary.values())
            lines = [
                "KẾT QUẢ NHẬN DIỆN",
                "────────────────────────",
                f"Tổng đối tượng: {total}",
                "",
            ]
            for name, data in sorted(
                summary.items(),
                key=lambda item: int(item[1]["count"]),
                reverse=True,
            ):
                lines.append(
                    f"{name:<12}: {int(data['count']):>3}   "
                    f"(tin cậy TB: {float(data['avg_conf']) * 100:>5.1f}%)"
                )
            result = "\n".join(lines)

        analytics = analytics or {}
        count_map = {name: int(data.get("count", 0)) for name, data in (summary or {}).items()}
        kind = "video" if analytics.get("method") else "image"
        prose = recognition_narrative(count_map, source_type=kind, method=analytics.get("method"))
        result = "TÓM TẮT KẾT QUẢ NHẬN DIỆN\n" + prose + "\n\n" + result
        if analytics.get("method"):
            dirs = analytics.get("direction_counts", {}) or {}
            method_map = {
                "line_crossing": "Đếm qua vạch",
                "unique_tracks": "Unique track ổn định",
                "max_concurrent_fallback": "Fallback video ngắn",
                "camera_line_crossing": "Camera - đếm qua vạch",
                "camera_unique_tracks": "Camera - unique track",
                "camera_concurrent_fallback": "Camera - fallback realtime",
            }
            result += (
                "\n\nPHÂN TÍCH VIDEO"
                f"\nPhương pháp: {method_map.get(analytics.get('method'), analytics.get('method', 'tracking'))}"
                f"\nHướng A → B: {int(dirs.get('A→B', 0))}"
                f"\nHướng B → A: {int(dirs.get('B→A', 0))}"
                f"\nFPS suy luận TB: {float(analytics.get('inference_fps', 0.0) or 0.0):.1f}"
            )
            if "crossing_events_count" in analytics:
                result += f"\nLượt qua vạch (riêng): {int(analytics['crossing_events_count'])}"
            if "suspected_events_count" in analytics:
                result += (f"\n\nGIÁM SÁT AN TOÀN (CHỈ CẢNH BÁO NGHI VẤN)"
                           f"\nSự kiện cần xác minh: {analytics['suspected_events_count']}")
            if analytics.get("suspected_events_csv"):
                result += f"\nBảng sự kiện nghi vấn: {analytics['suspected_events_csv']}"
            if analytics.get("suspected_events_json"):
                result += f"\nBằng chứng dạng JSON: {analytics['suspected_events_json']}"
            if analytics.get("suspected_events_export_error"):
                result += f"\nChưa lưu được sự kiện: {analytics['suspected_events_export_error']}"
            if analytics.get("video_report_csv"):
                result += f"\nBảng phân loại video: {analytics['video_report_csv']}"
            if analytics.get("video_report_excel"):
                result += f"\nBảng Excel video: {analytics['video_report_excel']}"
            if analytics.get("video_report_json"):
                result += f"\nDữ liệu đối soát JSON: {analytics['video_report_json']}"
            if analytics.get("video_report_error"):
                result += f"\nChưa xuất được bảng video: {analytics['video_report_error']}"
        if analytics.get("helmet_counts"):
            result += "\n\nMŨ/NÓN (dự đoán trên người được phát hiện)"
            for state, count in analytics['helmet_counts'].items():
                result += f"\n{state}: {count}"
            result += "\nKhông đủ bằng chứng thì không kết luận vi phạm."
        if analytics.get("helmet_warning"):
            result += f"\nMũ/nón: {analytics['helmet_warning']}"
        if analytics.get("lane_enabled") and not (analytics.get("lane_confidence",0) or analytics.get("stop_line_y") is not None or analytics.get("crosswalk") or analytics.get("occluded_markings")):
            result += "\n\nVẠCH ĐƯỜNG: Chưa đủ bằng chứng nhận diện vạch thật."
        if analytics.get("occluded_markings"):
            result += f"\n\nVẠCH BỊ CHE: {len(analytics['occluded_markings'])} đoạn suy ra từ sơn nhìn thấy; nghi đè vạch: {analytics.get('suspected_marking_contact_count',0)}. Cần xác minh."
        if analytics.get("phone_model_warning"):
            result += "\n\nĐIỆN THOẠI: Lỗi model hoặc suy luận – chưa đánh giá được."
        elif analytics.get("phone_diagnostics"):
            d = analytics["phone_diagnostics"]
            flags = sum(x.get("type") == "suspected_use" for x in analytics.get("phone_use_observations", []))
            one = sum(x.get("type") == "suspected_one_hand" for x in analytics.get("phone_use_observations", []))
            result += (f"\n\nHÀNH VI (khung được kiểm tra gần nhất): {flags+one} nghi vấn"
                       f"\nĐiện thoại: {flags}; lái một tay: {one}; pose rõ: {d.get('pose_count',0)}"
                       f"\nNgười ghép xe: {d.get('riders',0)}/{d.get('people',0)}; người lái ứng viên: {d.get('driver_candidates',0)}; đã quét: {d.get('scanned_riders',0)}"
                       f"\nLượt quét: {d.get('crops',0)+d.get('generic_crops',0)}; riêng cổ tay: {d.get('wrist_crops',0)}; ứng viên ĐT: {d.get('phone_candidates',0)}/{d.get('raw',0)}; đã ghép: {d.get('linked_candidates',0)}"
                       "\nKhông có cảnh báo không đồng nghĩa không sử dụng điện thoại.")
            strong = sum(x.get("review_level") == "strong" for x in analytics.get("phone_use_observations", []))
            result += f"\nĐiện thoại có dấu hiệu mạnh: {strong}. Confidence không phải độ chính xác; pose chỉ đo điểm khớp."
            if not d.get("pose"):
                result += "\nPose chưa có: chưa đánh giá được lái một tay."
            if any(d.get(k) for k in ("dedicated_error", "object_error", "pose_error")):
                result += "\nMột nhánh AI gặp lỗi; kết quả có thể thiếu."
        if analytics.get("plate_scan"):
            scan = analytics['plate_scan']
            result += (f"\n\nBIỂN SỐ: {scan['accepted']}/{scan['vehicles']} xe có chuỗi OCR được chấp nhận"
                       f"\nĐã thử: {scan['attempted']}; chưa đọc được hoặc chưa quét: {max(0,scan['vehicles']-scan['accepted'])}"
                       f"\nPhát hiện màu nền nhưng chưa đọc rõ chữ: {scan.get('color_only', 0)}"
                       "\nĐối chiếu biển số với ảnh gốc trước khi sử dụng.")
        if db_message:
            result += f"\n\nSQL SERVER\n{db_message}"
        return result

    def _set_summary_text(self, text: str) -> None:
        self._last_summary_text = text
        self.summary_box.configure(state="normal")
        self.summary_box.delete("1.0", "end")
        self.summary_box.insert("1.0", text)
        self.summary_box.configure(state="disabled")

        # Nếu đang mở cửa sổ Kết quả lớn thì cập nhật đồng thời theo realtime.
        try:
            if self._result_window_text is not None and self._result_window is not None \
                    and self._result_window.winfo_exists():
                self._result_window_text.configure(state="normal")
                self._result_window_text.delete("1.0", "end")
                self._result_window_text.insert("1.0", text)
                self._result_window_text.configure(state="disabled")
        except Exception:
            self._result_window = None
            self._result_window_text = None

    def open_result_window(self) -> None:
        """Mở riêng kết quả nhận diện ở kích thước lớn, vẫn cập nhật realtime."""
        try:
            if self._result_window is not None and self._result_window.winfo_exists():
                self._result_window.deiconify()
                self._result_window.lift()
                self._result_window.focus_force()
                return
        except Exception:
            self._result_window = None
            self._result_window_text = None

        win = ctk.CTkToplevel(self)
        win.title("Kết quả nhận diện — YOLO Traffic Manager")
        win.geometry("760x780")
        win.minsize(620, 560)
        win.configure(fg_color=BG)
        self._result_window = win

        head = ctk.CTkFrame(win, fg_color="transparent")
        head.pack(fill="x", padx=18, pady=(16, 8))
        ctk.CTkLabel(
            head, text="KẾT QUẢ NHẬN DIỆN", text_color=TEXT,
            font=ctk.CTkFont(size=20, weight="bold")
        ).pack(side="left")
        ctk.CTkLabel(
            head, text="● Cập nhật realtime", text_color=GREEN,
            font=ctk.CTkFont(size=12)
        ).pack(side="right", pady=(4, 0))

        text_box = ctk.CTkTextbox(
            win, corner_radius=14, fg_color="#101E31",
            border_width=1, border_color="#2C4662",
            text_color="#D9E9FA", font=("Consolas", 16), wrap="word"
        )
        text_box.pack(fill="both", expand=True, padx=18, pady=(0, 18))
        text_box.insert("1.0", self._last_summary_text)
        text_box.configure(state="disabled")
        self._result_window_text = text_box

        def _close() -> None:
            try:
                win.destroy()
            finally:
                self._result_window = None
                self._result_window_text = None

        win.protocol("WM_DELETE_WINDOW", _close)

    def _show_image(self, path: str) -> None:
        with Image.open(path) as source:
            image = source.convert("RGB")
        self._set_preview_image(image)

    def _show_cv_frame(self, frame) -> None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self._set_preview_image(Image.fromarray(rgb))

    def _set_preview_image(self, image: Image.Image, remember: bool = True) -> None:
        # V12.2: ưu tiên khung kết quả lớn; fit theo kích thước panel thật và DPI màn hình.
        # Chế độ Rộng hơn ẩn sidebar nhưng vẫn giữ bảng điều khiển để điều khiển video.
        if remember:
            self._last_preview_pil = image.copy()

        self._fit_preview_label(self.preview_label, image)

        if self._preview_window is not None and self._preview_window_label is not None:
            try:
                if self._preview_window.winfo_exists():
                    self._preview_window.update_idletasks()
                    self._fit_preview_label(self._preview_window_label, image)
            except Exception:
                self._preview_window = None
                self._preview_window_label = None

        self._fit_preview_label(self.home_preview_label, image)

    def _schedule_preview_fit(self, _event=None) -> None:
        old = getattr(self, "_preview_resize_job", None)
        if old is not None:
            self.after_cancel(old)
        self._preview_resize_job = self.after(100, self._refit_preview)

    def _refit_preview(self) -> None:
        self._preview_resize_job = None
        self._refresh_preview_fit()

    def _fit_preview_label(self, label, image: Image.Image) -> None:
        if not label.winfo_ismapped():
            return
        scaling = getattr(label, "_get_widget_scaling", lambda: 1.0)()
        size = preview_size(image.size, (label.winfo_width(), label.winfo_height()), scaling)
        if size is None:
            return
        fitted = ctk.CTkImage(light_image=image, dark_image=image, size=size)
        label.configure(image=fitted, text="")
        label.image = fitted

    def _update_home_counts(self, counts, crossings=0, method=None) -> None:
        for name, label in self.home_stat_labels.items():
            label.configure(text=str(int(counts.get(name, 0))))
        vehicles, people = session_totals(counts)
        line_based = method in ("line_crossing", "camera_line_crossing")
        self.home_stats_title.configure(text=("Thống kê lượt qua vạch" if line_based else "Thống kê phiên hiện tại"))
        self.home_total.configure(text=(f"Lượt xe: {vehicles}  |  Lượt người: {people}" if line_based else f"Phương tiện: {vehicles}   |   Người: {people}"))
        self.home_crossings.configure(text=f"Lượt qua vạch: {crossings} • Số đếm AI ước lượng")

    def _update_home_stat_cards(self, summary) -> None:
        self._update_home_counts({k: int(v['count']) for k, v in summary.items()},
            crossing_count(self.detector.last_analytics or {}), count_method(self.detector.last_analytics or {}, self.current_source_type))

    def _update_home_plates(self, records) -> None:
        rows = plate_rows(records)
        if rows != self._home_plate_rows:
            tree = self.home_plate_tree
            for item in tree.get_children():
                tree.delete(item)
            for row in rows:
                tree.insert("", "end", values=row)
            self._home_plate_rows = rows
        self.home_recent_notice.configure(text=(f"{len(rows)} bản ghi OCR • cần đối chiếu ảnh"
            if rows else "Chưa nhận diện biển số trong phiên này."))

    def refresh_home_dashboard(self) -> None:
        """Keep current session visible; historical SQL records stay in History."""
        self._schedule_preview_fit()

    # ------------------------------------------------------------------
    # EXPORT / OUTPUT
    # ------------------------------------------------------------------
    def export_csv(self) -> None:
        if not self.current_summary:
            messagebox.showinfo(
                "Thông báo",
                "Chưa có dữ liệu nhận diện hiện tại để xuất CSV."
            )
            return

        source_name = (
            Path(self.current_file).name if self.current_file else "unknown"
        )
        path = export_summary_csv(self.current_summary, source_name)
        messagebox.showinfo(
            "Xuất CSV",
            f"Đã xuất thành công:\n{path}"
        )

    def open_report_export_dialog(self) -> None:
        """Xuất báo cáo SQL Server theo khoảng ngày với Excel/PDF/CSV."""
        win = ctk.CTkToplevel(self)
        win.title("Xuất báo cáo PRO")
        win.geometry("560x430")
        win.resizable(False, False)
        win.configure(fg_color=BG)
        win.transient(self)
        win.grab_set()

        ctk.CTkLabel(
            win, text="XUẤT BÁO CÁO PRO", text_color=TEXT,
            font=ctk.CTkFont(size=23, weight="bold")
        ).pack(anchor="w", padx=28, pady=(24, 4))
        ctk.CTkLabel(
            win, text="Lọc dữ liệu SQL Server theo khoảng thời gian", text_color=MUTED,
            font=ctk.CTkFont(size=12)
        ).pack(anchor="w", padx=28, pady=(0, 18))

        form = ctk.CTkFrame(win, fg_color=CARD, corner_radius=14, border_width=1, border_color=BORDER)
        form.pack(fill="x", padx=28, pady=(0, 16))
        form.grid_columnconfigure((0, 1), weight=1)

        today = datetime.now().date()
        first_day = today.replace(day=1)
        ctk.CTkLabel(form, text="Từ ngày (dd/mm/yyyy)", text_color=MUTED).grid(row=0, column=0, sticky="w", padx=16, pady=(16, 5))
        ctk.CTkLabel(form, text="Đến ngày (dd/mm/yyyy)", text_color=MUTED).grid(row=0, column=1, sticky="w", padx=16, pady=(16, 5))
        start_entry = ctk.CTkEntry(form, height=38)
        end_entry = ctk.CTkEntry(form, height=38)
        start_entry.grid(row=1, column=0, sticky="ew", padx=(16, 8), pady=(0, 16))
        end_entry.grid(row=1, column=1, sticky="ew", padx=(8, 16), pady=(0, 16))
        start_entry.insert(0, first_day.strftime("%d/%m/%Y"))
        end_entry.insert(0, today.strftime("%d/%m/%Y"))

        hint = ctk.CTkLabel(
            win,
            text="Excel điều hành số có diễn giải tiếng Việt, KPI, biểu đồ và đối soát; PDF/CSV/JSON phục vụ chia sẻ và tích hợp.",
            text_color="#A9D0F2", font=ctk.CTkFont(size=11), wraplength=500, justify="left"
        )
        hint.pack(anchor="w", padx=28, pady=(0, 14))

        status = ctk.CTkLabel(win, text="", text_color=MUTED, font=ctk.CTkFont(size=12))
        status.pack(anchor="w", padx=28, pady=(0, 8))

        def parse_date(value: str):
            value = value.strip()
            for fmt in ("%d/%m/%Y", "%Y-%m-%d"):
                try:
                    return datetime.strptime(value, fmt)
                except ValueError:
                    pass
            raise ValueError("Ngày phải có dạng dd/mm/yyyy, ví dụ 01/10/2026.")

        def do_export(kind: str) -> None:
            try:
                start_dt = parse_date(start_entry.get())
                end_day = parse_date(end_entry.get())
                end_dt = end_day + timedelta(days=1)
                if end_dt <= start_dt:
                    raise ValueError("Đến ngày phải lớn hơn hoặc bằng Từ ngày.")
                status.configure(text="Đang lấy dữ liệu và tạo báo cáo...", text_color=YELLOW)
                win.update_idletasks()
                bundle = self.db.get_report_bundle(start_dt, end_dt)
                if not bundle.get("sessions"):
                    status.configure(text="Không có dữ liệu trong khoảng ngày đã chọn.", text_color=YELLOW)
                    return
                if kind == "excel":
                    path = export_report_excel(bundle, start_dt, end_dt)
                elif kind == "pdf":
                    path = export_report_pdf(bundle, start_dt, end_dt)
                elif kind == "json":
                    path = export_report_json(bundle, start_dt, end_dt)
                else:
                    path = export_report_csv(bundle, start_dt, end_dt)
                status.configure(text=f"Đã xuất: {Path(path).name}", text_color=GREEN)
                messagebox.showinfo("Xuất báo cáo thành công", f"Đã lưu trong thư mục outputs:\n{path}", parent=win)
                self.open_output_folder()
            except Exception as exc:
                status.configure(text=str(exc), text_color=RED)
                messagebox.showerror("Không thể xuất báo cáo", str(exc), parent=win)

        buttons = ctk.CTkFrame(win, fg_color="transparent")
        buttons.pack(fill="x", padx=28, pady=(2, 10))
        buttons.grid_columnconfigure((0, 1, 2, 3), weight=1)
        ctk.CTkButton(
            buttons, text="✦ EXCEL PRO", height=46, fg_color="#0D9B55", hover_color="#087A43",
            font=ctk.CTkFont(size=12, weight="bold"), command=lambda: do_export("excel")
        ).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        ctk.CTkButton(
            buttons, text="PDF", height=46, fg_color="#D04444", hover_color="#A92F2F",
            font=ctk.CTkFont(size=12, weight="bold"), command=lambda: do_export("pdf")
        ).grid(row=0, column=1, sticky="ew", padx=6)
        ctk.CTkButton(
            buttons, text="CSV", height=46, fg_color="#287BC1", hover_color="#1E609A",
            font=ctk.CTkFont(size=12, weight="bold"), command=lambda: do_export("csv")
        ).grid(row=0, column=2, sticky="ew", padx=6)
        ctk.CTkButton(
            buttons, text="JSON DỮ LIỆU SỐ", height=46, fg_color="#7156C6", hover_color="#5D46A8",
            font=ctk.CTkFont(size=12, weight="bold"), command=lambda: do_export("json")
        ).grid(row=0, column=3, sticky="ew", padx=(6, 0))

        ctk.CTkButton(
            win, text="Mở thư mục outputs", height=36, fg_color="#1F3953", hover_color="#2C4967",
            command=self.open_output_folder
        ).pack(fill="x", padx=28, pady=(0, 20))

    def open_output_folder(self) -> None:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(OUTPUT_DIR))
        except (AttributeError, OSError):
            messagebox.showinfo("Thư mục kết quả", str(OUTPUT_DIR))

    # ------------------------------------------------------------------
    # HISTORY PAGE
    # ------------------------------------------------------------------
    def _create_history_page(self):
        page = ctk.CTkFrame(self.container, fg_color=BG)
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(1, weight=1)

        head = ctk.CTkFrame(page, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew", padx=24, pady=(20, 10))
        head.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            head, text="Lịch sử nhận diện",
            text_color=TEXT,
            font=ctk.CTkFont(size=27, weight="bold")
        ).grid(row=0, column=0, sticky="w")

        ctk.CTkButton(
            head, text="Làm mới", width=100,
            command=self.refresh_history
        ).grid(row=0, column=1)

        card = ctk.CTkFrame(
            page, corner_radius=16, fg_color=CARD,
            border_width=1, border_color=BORDER
        )
        card.grid(row=1, column=0, sticky="nsew", padx=24, pady=(0, 22))
        card.grid_rowconfigure(0, weight=1)
        card.grid_columnconfigure(0, weight=1)

        columns = ("id", "source", "type", "total", "time")
        self.history_tree = ttk.Treeview(
            card, columns=columns, show="headings"
        )

        titles = {
            "id": "ID",
            "source": "Tệp nguồn",
            "type": "Loại",
            "total": "Tổng đối tượng",
            "time": "Thời gian",
        }
        for col, title in titles.items():
            self.history_tree.heading(col, text=title)

        self.history_tree.column("id", width=65, anchor="center")
        self.history_tree.column("source", width=430)
        self.history_tree.column("type", width=100, anchor="center")
        self.history_tree.column("total", width=140, anchor="center")
        self.history_tree.column("time", width=190, anchor="center")
        self.history_tree.grid(
            row=0, column=0, sticky="nsew", padx=16, pady=(16, 8)
        )

        actions = ctk.CTkFrame(card, fg_color="transparent")
        actions.grid(row=1, column=0, sticky="ew", padx=16, pady=(5, 16))

        ctk.CTkButton(
            actions, text="Xem chi tiết",
            command=self.show_selected_history_detail
        ).pack(side="left", padx=(0, 4))

        ctk.CTkButton(
            actions, text="Xuất báo cáo PRO",
            fg_color="#0D9B55", hover_color="#087A43",
            command=self.open_report_export_dialog
        ).pack(side="left", padx=(0, 4))

        ctk.CTkButton(
            actions, text="Xóa bản ghi",
            fg_color="#7F1D1D", hover_color="#991B1B",
            command=self.delete_selected_history
        ).pack(side="left")

        ctk.CTkButton(
            actions, text="Xóa toàn bộ lịch sử",
            fg_color="#6320B5", hover_color="#7E2BE2",
            command=self.clear_all_history
        ).pack(side="right")

        return page

    def refresh_history(self) -> None:
        if not hasattr(self, "history_tree"):
            return

        for item in self.history_tree.get_children():
            self.history_tree.delete(item)

        for row in self.db.get_history():
            created = row["created_at"]
            created_text = (
                created.strftime("%d/%m/%Y %H:%M:%S")
                if hasattr(created, "strftime")
                else str(created)
            )
            source_type = (
                "Camera" if row["source_type"] == "camera"
                else "Video" if row["source_type"] == "video"
                else "Ảnh"
            )
            self.history_tree.insert(
                "", "end",
                values=(
                    row["id"],
                    row["source_name"],
                    source_type,
                    row["total_objects"],
                    created_text,
                ),
            )

    def _selected_history_id(self) -> int | None:
        selected = self.history_tree.selection()
        if not selected:
            return None
        return int(self.history_tree.item(selected[0], "values")[0])

    def show_selected_history_detail(self) -> None:
        detection_id = self._selected_history_id()

        if detection_id is None:
            messagebox.showinfo("Thông báo", "Hãy chọn một bản ghi.")
            return

        rows = self.db.get_detail(detection_id)
        events = self.db.get_events(detection_id)
        text = "\n".join(
            f"{row['class_name']}: {row['quantity']} | "
            f"confidence TB {row['avg_confidence'] * 100:.1f}%"
            for row in rows
        ) or "Không có dữ liệu chi tiết."
        if events:
            text += "\n\nSỰ KIỆN QUA VẠCH"
            for event in events[:40]:
                text += (
                    f"\nTrack #{event['track_id']} • {event['class_name']} • "
                    f"{event['direction']} • frame {event['frame_index']} • "
                    f"{event['confidence'] * 100:.1f}%"
                )
            if len(events) > 40:
                text += f"\n... và {len(events) - 40} sự kiện khác"

        plates = self.db.get_plates(detection_id)
        if plates:
            text += "\n\nBIỂN SỐ NHẬN DIỆN"
            for plate in plates[:30]:
                text += (
                    f"\n{plate['plate_text']} • {plate['plate_color']} • "
                    f"{plate['vehicle_type']} • {plate['plate_category']}"
                )
            if len(plates) > 30:
                text += f"\n... và {len(plates) - 30} biển số khác"

        messagebox.showinfo(f"Chi tiết #{detection_id}", text)

    def delete_selected_history(self) -> None:
        detection_id = self._selected_history_id()

        if detection_id is None:
            messagebox.showinfo("Thông báo", "Hãy chọn một bản ghi.")
            return

        if messagebox.askyesno(
            "Xác nhận",
            f"Bạn có chắc muốn xóa bản ghi #{detection_id}?"
        ):
            ok, message = self.db.delete_detection(detection_id)
            if ok:
                self.refresh_history()
                self.refresh_home_dashboard()
            else:
                messagebox.showerror("Lỗi", message)

    def clear_all_history(self) -> None:
        if not messagebox.askyesno(
            "Xóa toàn bộ lịch sử",
            "Bạn có chắc muốn xóa toàn bộ lịch sử nhận diện trong SQL Server?"
        ):
            return

        ok, message = self.db.clear_history()
        if ok:
            self.refresh_history()
            self.refresh_home_dashboard()
            self.refresh_stats()
            messagebox.showinfo("Lịch sử", message)
        else:
            messagebox.showerror("Lỗi", message)

    # ------------------------------------------------------------------
    # STATS PAGE
    # ------------------------------------------------------------------
    def _open_benchmark(self):
        if self._processing_active:
            messagebox.showwarning("Benchmark", "Dừng nhận diện trước khi đánh giá AI.")
            return
        from .benchmark_dialog import BenchmarkDialog
        dialog = getattr(self, "_benchmark_dialog", None)
        if dialog is not None and dialog.winfo_exists():
            dialog.lift()
        else:
            self._benchmark_dialog = BenchmarkDialog(self)

    def _create_stats_page(self):
        page = ctk.CTkFrame(self.container, fg_color=BG)
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(1, weight=1)
        header = ctk.CTkFrame(page, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=22, pady=(18, 12))
        ctk.CTkLabel(header, text="BÁO CÁO & PHÂN TÍCH GIAO THÔNG",
                     text_color=TEXT, font=ctk.CTkFont(size=25, weight="bold")).pack(side="left")
        ctk.CTkButton(header, text="↻ Làm mới", width=110, height=36,
                      command=self.refresh_stats).pack(side="right", padx=(8, 0))
        ctk.CTkButton(header, text="↓ Xuất báo cáo", width=150, height=36,
                      fg_color="#13795B", hover_color="#0C6349",
                      command=self.open_report_export_dialog).pack(side="right")

        ctk.CTkButton(header, text="Đánh giá AI", width=112, height=36,
                      command=self._open_benchmark).pack(side="right", padx=8)

        self.stats_card = ctk.CTkScrollableFrame(
            page, corner_radius=16, fg_color=BG,
            border_width=0)
        self.stats_card.grid(row=1, column=0, sticky="nsew", padx=17, pady=(0, 15))
        self.stats_card.grid_columnconfigure((0, 1), weight=1, uniform="charts")
        return page

    @staticmethod
    def _safe_number(value, fallback=0):
        try:
            return float(value) if value is not None else fallback
        except (TypeError, ValueError):
            return fallback

    def _stats_chart(self, parent, title, subtitle, row, column, painter):
        card = ctk.CTkFrame(parent, fg_color=CARD, corner_radius=16,
                            border_width=1, border_color=BORDER)
        card.grid(row=row, column=column, padx=8, pady=9, sticky="nsew")
        ctk.CTkLabel(card, text=title, font=ctk.CTkFont(size=17, weight="bold"),
                     text_color=TEXT, anchor="w").pack(fill="x", padx=20, pady=(15, 2))
        ctk.CTkLabel(card, text=subtitle, font=ctk.CTkFont(size=12),
                     text_color=MUTED, anchor="w").pack(fill="x", padx=20, pady=(0, 9))
        canvas = Canvas(card, bg=CARD, highlightthickness=0, height=250)
        canvas.pack(fill="both", expand=True, padx=15, pady=(0, 15))
        def redraw(_event=None):
            w, h = canvas.winfo_width(), canvas.winfo_height()
            if w < 80 or h < 80:
                return
            canvas.delete("all")
            painter(canvas, w, h)
        canvas.bind("<Configure>", redraw)
        canvas.after_idle(redraw)
        return card

    def refresh_stats(self) -> None:
        """Vẽ số liệu từ SQL Server; không giả lập dữ liệu/accuracy."""
        if not hasattr(self, "stats_card"):
            return
        panel = self.stats_card
        for widget in panel.winfo_children():
            widget.destroy()
        rows = self.db.get_statistics()
        history = self.db.get_history(limit=1000)
        if not rows and not history:
            ctk.CTkLabel(panel,
                         text="Chưa có dữ liệu trong SQL Server. Hãy kiểm tra kết nối và thực hiện nhận diện.",
                         font=ctk.CTkFont(size=15), text_color=MUTED,
                         wraplength=730).grid(row=0, column=0, columnspan=2, padx=30, pady=50)
            return

        items = [(str(r.get("class_name", "Khác")),
                  max(0, int(self._safe_number(r.get("total_quantity")))),
                  max(0.0, min(1.0, self._safe_number(r.get("avg_confidence")))))
                 for r in rows]
        total = sum(n for _, n, _ in items)
        weighted_conf = (sum(n * conf for _, n, conf in items) / total * 100) if total else 0
        summary = [
            ("ĐỐI TƯỢNG ĐÃ GHI NHẬN", f"{total:,}", "Cộng từ các bản ghi SQL Server", BLUE),
            ("SỐ PHIÊN XỬ LÝ", f"{len(history):,}" + ("+" if len(history) == 1000 else ""),
             "Tối đa 1.000 phiên gần nhất", CYAN),
            ("LOẠI ĐỐI TƯỢNG", str(len(items)), "Các lớp có dữ liệu", GREEN),
            ("CONFIDENCE TB", f"{weighted_conf:.1f}%" if total else "—",
             "Điểm tin cậy TB, KHÔNG phải accuracy", YELLOW),
        ]
        kpi = ctk.CTkFrame(panel, fg_color="transparent")
        kpi.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 7))
        for k in range(4):
            kpi.grid_columnconfigure(k, weight=1, uniform="kpi")
        for idx, (title, num, subtitle, color) in enumerate(summary):
            card = ctk.CTkFrame(kpi, fg_color=CARD_2, corner_radius=13,
                                border_width=1, border_color=BORDER)
            card.grid(row=0, column=idx, sticky="nsew", padx=7, pady=4)
            ctk.CTkLabel(card, text=title, font=ctk.CTkFont(size=12, weight="bold"),
                         text_color=MUTED, anchor="w").pack(fill="x", padx=14, pady=(13, 2))
            ctk.CTkLabel(card, text=num, font=ctk.CTkFont(size=26, weight="bold"),
                         text_color=color, anchor="w").pack(fill="x", padx=14)
            ctk.CTkLabel(card, text=subtitle, font=ctk.CTkFont(size=11),
                         text_color=MUTED, anchor="w", wraplength=200).pack(fill="x", padx=14, pady=(0, 13))

        palette = [BLUE, GREEN, YELLOW, PURPLE, CYAN, PINK, RED]
        data = sorted(items, key=lambda x: x[1], reverse=True)
        def paint_bars(c, w, h):
            if not data:
                c.create_text(w//2, h//2, text="Chưa có dữ liệu", fill=MUTED)
                return
            top, bottom = 20, h-42
            highest = max(1, *(n for _, n, _ in data))
            gap = (w-45)/max(1, len(data))
            for i, (name, number, _) in enumerate(data):
                x = 30 + gap*(i+0.5)
                bar_h = (bottom-top-24)*number/highest
                c.create_rectangle(x-min(27, gap*.3), bottom-bar_h,
                                   x+min(27, gap*.3), bottom,
                                   fill=palette[i%len(palette)], outline="")
                c.create_text(x, max(12,bottom-bar_h-12), text=str(number),
                              fill=TEXT, font=("Segoe UI",11,"bold"))
                c.create_text(x, bottom+19, text=name[:13], fill="#E0EDFC",
                              font=("Segoe UI",10))
            c.create_line(22,bottom,w-10,bottom,fill=BORDER)
        self._stats_chart(panel, "01 · SỐ LƯỢNG THEO LOẠI", "Tổng đối tượng đã ghi nhận trong lịch sử",
                          1,0,paint_bars)

        def paint_donut(c,w,h):
            cx,cy = int(w*.35),int(h*.49)
            r = max(40,min(h*.36,w*.23))
            if total:
                angle = 90
                for i, (name, n, _) in enumerate(data):
                    sweep=360*n/total
                    if sweep:
                        c.create_arc(cx-r,cy-r,cx+r,cy+r,start=angle,extent=-sweep,
                                     style="arc",outline=palette[i%len(palette)],width=24)
                        angle -= sweep
            c.create_text(cx,cy-8,text=f"{total:,}",fill=TEXT,font=("Segoe UI",18,"bold"))
            c.create_text(cx,cy+17,text="đối tượng",fill=MUTED,font=("Segoe UI",10))
            for i,(name,n,_) in enumerate(data[:7]):
                y=24+i*29
                x=int(w*.63)
                c.create_oval(x,y-5,x+11,y+6,fill=palette[i%len(palette)],outline="")
                c.create_text(x+18,y,text=f"{name[:13]}  {n/total*100:.1f}%" if total else name,
                              anchor="w",fill=TEXT,font=("Segoe UI",11))
        self._stats_chart(panel,"02 · CƠ CẤU PHƯƠNG TIỆN","Tỷ trọng số đối tượng theo loại",
                          1,1,paint_donut)

        days = Counter()
        sources = Counter()
        for r in history:
            dt = r.get("created_at")
            try:
                if isinstance(dt,str):
                    dt = datetime.fromisoformat(dt)
                if dt and hasattr(dt,"strftime"):
                    days[dt.strftime("%Y-%m-%d")] += 1
            except (ValueError, TypeError):
                pass
            kind=str(r.get("source_type") or "khác").lower()
            sources[{"image":"Ảnh","video":"Video","camera":"Camera"}.get(kind,"Khác")]+=1
        dates=sorted(days)[-14:]
        def paint_timeline(c,w,h):
            if not dates:
                c.create_text(w//2,h//2,text="Chưa có ngày xử lý",fill=MUTED)
                return
            left,right,top,bottom=45,w-18,25,h-43
            scale=max(1,*(days[d] for d in dates))
            pts=[]
            for i,d in enumerate(dates):
                x=left+(right-left)*(i/max(1,len(dates)-1))
                y=bottom-(bottom-top)*days[d]/scale
                pts.extend((x,y))
                c.create_oval(x-4,y-4,x+4,y+4,fill=CYAN,outline="")
                c.create_text(x,y-15,text=str(days[d]),fill=TEXT,font=("Segoe UI",10,"bold"))
                if len(dates)<=7 or i%max(1,len(dates)//7)==0:
                    c.create_text(x,bottom+19,text=d[5:],fill=MUTED,font=("Segoe UI",10))
            if len(pts)>=4: c.create_line(*pts,fill=BLUE,width=3,smooth=False)
            c.create_line(left,bottom,right,bottom,fill=BORDER)
        self._stats_chart(panel,"03 · SỐ PHIÊN THEO NGÀY","14 ngày có dữ liệu gần nhất · tối đa 1.000 phiên",
                          2,0,paint_timeline)

        def paint_confidence(c,w,h):
            if not data: return
            left, right = max(100,int(w*.24)),w-70
            gap=min(34,(h-25)/max(1,len(data)))
            for i,(name,number,conf) in enumerate(data[:7]):
                y=26+i*gap
                c.create_text(left-12,y,text=name[:15],anchor="e",fill=TEXT,font=("Segoe UI",11))
                c.create_rectangle(left,y-8,right,y+8,fill=CARD_3,outline="")
                c.create_rectangle(left,y-8,left+(right-left)*conf,y+8,
                                   fill=palette[i%len(palette)],outline="")
                c.create_text(right+9,y,text=f"{conf*100:.1f}%",anchor="w",fill=TEXT,
                              font=("Segoe UI",10,"bold"))
        self._stats_chart(panel,"04 · ĐIỂM TIN CẬY TRUNG BÌNH",
                          "Confidence mô hình, không phản ánh tỷ lệ nhận diện đúng",
                          2,1,paint_confidence)

        def paint_sources(c,w,h):
            labels=["Ảnh","Video","Camera","Khác"]
            maximum=max(1,*(sources.values()))
            for i,name in enumerate(labels):
                y=42+i*49
                c.create_text(35,y,text=name,anchor="w",fill=TEXT,font=("Segoe UI",12,"bold"))
                x0,x1=132,w-78
                c.create_rectangle(x0,y-11,x1,y+10,fill=CARD_3,outline="")
                c.create_rectangle(x0,y-11,x0+(x1-x0)*sources[name]/maximum,y+10,
                                   fill=palette[i],outline="")
                c.create_text(w-60,y,text=str(sources[name]),fill=TEXT,
                              font=("Segoe UI",12,"bold"))
        self._stats_chart(panel,"05 · NGUỒN DỮ LIỆU","Số phiên theo ảnh / video / camera",
                          3,0,paint_sources)

        def paint_top(c,w,h):
            counts=Counter(str(r.get("source_name") or "Không xác định") for r in history)
            top_files=counts.most_common(5)
            if not top_files:
                c.create_text(w//2,h//2,text="Chưa có dữ liệu",fill=MUTED)
            for i,(filename,frequency) in enumerate(top_files):
                y=35+i*40
                c.create_text(20,y,text=f"{i+1:02d} · {filename[:42]}",
                              anchor="w",fill=TEXT,font=("Segoe UI",11))
                c.create_text(w-25,y,text=f"{frequency} phiên",anchor="e",
                              fill=CYAN,font=("Segoe UI",11,"bold"))
                c.create_line(18,y+17,w-18,y+17,fill=BORDER)
        self._stats_chart(panel,"06 · NGUỒN ĐƯỢC XỬ LÝ NHIỀU",
                          "5 tên tệp/nguồn xuất hiện nhiều nhất trong lịch sử",
                          3,1,paint_top)

        ctk.CTkLabel(panel, text="Nguồn: SQL Server · Tổng số đối tượng có thể gồm nhiều phiên xử lý của cùng nguồn. "
                             "Dữ liệu này không thay thế phép đo Precision / Recall / mAP.",
                     text_color=MUTED, font=ctk.CTkFont(size=12),
                     wraplength=1000, justify="left").grid(row=4,column=0,columnspan=2,
                                                              sticky="w",padx=14,pady=(7,20))

    # ------------------------------------------------------------------
    # SETTINGS PAGE
    # ------------------------------------------------------------------
    def _create_data_page(self):
        """Điểm vào tập trung cho dữ liệu, không nhân đôi logic SQL Server."""
        page = ctk.CTkFrame(self.container, fg_color=BG)
        content = ctk.CTkScrollableFrame(page, fg_color="transparent")
        content.pack(fill="both", expand=True, padx=24, pady=22)
        ctk.CTkLabel(content, text="Quản lý dữ liệu", text_color=TEXT,
                     font=ctk.CTkFont(size=25, weight="bold"), anchor="w").pack(fill="x")
        ctk.CTkLabel(content, text="Tra cứu, kiểm tra kết nối và xuất báo cáo từ dữ liệu thực.",
                     text_color=MUTED, font=ctk.CTkFont(size=13), anchor="w").pack(fill="x", pady=(4, 18))
        def add_action(title, description, button_text, callback):
            card = ctk.CTkFrame(content, fg_color=CARD, border_width=1,
                                border_color=BORDER, corner_radius=14)
            card.pack(fill="x", pady=7)
            header = ctk.CTkFrame(card, fg_color="transparent")
            header.pack(side="left", fill="both", expand=True, padx=20, pady=16)
            ctk.CTkLabel(header, text=title, text_color=TEXT, anchor="w",
                         font=ctk.CTkFont(size=15, weight="bold")).pack(fill="x")
            ctk.CTkLabel(header, text=description, text_color=MUTED, anchor="w",
                         font=ctk.CTkFont(size=12)).pack(fill="x", pady=(4, 0))
            ctk.CTkButton(card, text=button_text, width=156, height=38,
                          command=callback).pack(side="right", padx=20)
        add_action("Dữ liệu nhận diện", "Tra cứu bản ghi và xem ảnh, thời gian, biển số.",
                   "Xem lịch sử", lambda: self.show_page("history"))
        add_action("Kết nối SQL Server", "Kiểm tra kết nối thật trước khi lưu hoặc xem báo cáo.",
                   "Kiểm tra SQL", self.check_database_now)
        add_action("Báo cáo và thống kê", "Biểu đồ theo dữ liệu hiện có, không tạo số liệu giả.",
                   "Xem thống kê", lambda: self.show_page("stats"))
        add_action("Xuất dữ liệu", "Tạo báo cáo từ các bản ghi đã thu thập.",
                   "Xuất báo cáo", self.open_report_export_dialog)
        add_action("Thư mục đầu ra", "Mở các ảnh và video kết quả xử lý.",
                   "Mở thư mục", self.open_output_folder)
        return page

    def _create_settings_page(self):
        page = ctk.CTkFrame(self.container, fg_color=BG)
        page.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            page, text="Cài đặt",
            text_color=TEXT,
            font=ctk.CTkFont(size=27, weight="bold")
        ).grid(row=0, column=0, sticky="w", padx=24, pady=(20, 10))

        card = ctk.CTkFrame(
            page, fg_color=CARD, corner_radius=16,
            border_width=1, border_color=BORDER
        )
        card.grid(row=1, column=0, sticky="ew", padx=24, pady=(0, 12))
        card.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            card, text="Ngưỡng Confidence",
            text_color=TEXT, font=ctk.CTkFont(size=14, weight="bold")
        ).grid(row=0, column=0, sticky="w", padx=18, pady=(18, 5))

        setting_slider = ctk.CTkSlider(
            card, from_=0.35, to=0.90,
            number_of_steps=55, variable=self.conf_var,
            progress_color=CYAN
        )
        setting_slider.grid(row=0, column=1, sticky="ew", padx=18, pady=(18, 5))

        setting_value = ctk.CTkLabel(
            card, text=f"{self.conf_var.get():.2f}",
            text_color="#91C8F4", width=50
        )
        setting_value.grid(row=0, column=2, padx=(0, 18), pady=(18, 5))
        setting_slider.configure(
            command=lambda value: setting_value.configure(text=f"{value:.2f}")
        )

        ctk.CTkLabel(
            card,
            text="Model đang dùng",
            text_color=TEXT,
            font=ctk.CTkFont(size=14, weight="bold")
        ).grid(row=1, column=0, sticky="w", padx=18, pady=12)

        self.settings_model_label = ctk.CTkLabel(
            card,
            text=f"{self.detector.requested_model} • YOLO11",
            text_color=MUTED,
        )
        self.settings_model_label.grid(
            row=1, column=1, sticky="w", padx=18, pady=12
        )

        accuracy_text = (
            "V14 Modern UI Pro: CPU ưu tiên YOLO11s, CUDA ưu tiên YOLO11m; lọc box nhiều tầng + BoT-SORT + ANPR ràng buộc theo loại xe + nhận diện vạch/làn đường; "
            "video phát đồng thời với nhận diện. ANPR ưu tiên model biển số Việt Nam local/YOLO11 plate detector, "
            "OCR sửa phối cảnh + đa biến thể + consensus nhiều frame. CPU/GPU được điều chỉnh tự động; "
            "OCR chạy nền để preview video không bị chặn."
        )
        ctk.CTkLabel(
            card, text=accuracy_text, text_color="#8BC9FF",
            justify="left", wraplength=850
        ).grid(
            row=2, column=0, columnspan=3, sticky="w",
            padx=18, pady=(0, 16)
        )

        sql_card = ctk.CTkFrame(
            page, fg_color=CARD, corner_radius=16,
            border_width=1, border_color=BORDER
        )
        sql_card.grid(row=2, column=0, sticky="ew", padx=24, pady=12)

        ctk.CTkLabel(
            sql_card,
            text="Microsoft SQL Server",
            text_color=TEXT,
            font=ctk.CTkFont(size=16, weight="bold")
        ).pack(anchor="w", padx=18, pady=(18, 5))

        ctk.CTkLabel(
            sql_card,
            text="Thông tin kết nối lấy từ config.ini. "
                 "Bạn có thể kiểm tra lại kết nối trực tiếp từ đây.",
            text_color=MUTED,
            wraplength=760, justify="left"
        ).pack(anchor="w", padx=18, pady=(0, 12))

        row = ctk.CTkFrame(sql_card, fg_color="transparent")
        row.pack(fill="x", padx=18, pady=(0, 18))
        ctk.CTkButton(
            row, text="Kiểm tra SQL Server",
            command=self.check_database_now
        ).pack(side="left", padx=(0, 4))
        ctk.CTkButton(
            row, text="Mở thư mục kết quả",
            fg_color="#1F3953", hover_color="#2C4967",
            command=self.open_output_folder
        ).pack(side="left")

        return page

    # ------------------------------------------------------------------
    # ABOUT PAGE
    # ------------------------------------------------------------------
    def _create_about_page(self):
        page = ctk.CTkFrame(self.container, fg_color=BG)

        card = ctk.CTkFrame(
            page, corner_radius=20, fg_color=CARD,
            border_width=1, border_color=BORDER
        )
        card.pack(fill="both", expand=True, padx=24, pady=24)

        ctk.CTkLabel(
            card, text="YOLO Traffic Manager",
            text_color=TEXT,
            font=ctk.CTkFont(size=34, weight="bold")
        ).pack(pady=(65, 8))

        ctk.CTkLabel(
            card,
            text="Nhận diện và thống kê phương tiện giao thông bằng YOLO",
            font=ctk.CTkFont(size=17),
            text_color="#ADC9E1"
        ).pack()

        ctk.CTkLabel(
            card,
            text="PYTHON  •  YOLO11  •  OPENCV  •  ANPR  •  SQL SERVER",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#56A9FF"
        ).pack(pady=(15, 26))

        info = (
            "• YOLO11 nhận diện và phân loại phương tiện giao thông\n"
            "• Video vừa phát vừa nhận diện realtime; hỗ trợ Tạm dừng / Tiếp tục / Dừng\n"
            "• Camera hiển thị trực tiếp bounding box, Track ID và thống kê\n"
            "• ANPR biển số Việt Nam: detector + deskew + super-resolution + EasyOCR + voting nhiều frame\n"
            "• Phân loại màu biển Trắng / Vàng / Xanh và nhóm biển\n"
            "• ROI, BoT-SORT, đếm qua vạch và hướng A→B / B→A\n"
            "• Tự dùng CUDA/GPU khi khả dụng; OCR chạy thread riêng để giảm giật video\n"
            "• SQL Server lưu lịch sử, phương tiện, sự kiện và biển số\n"
            "• Excel/PDF PRO có KPI, biểu đồ cột, tròn và xu hướng tăng/giảm\n"
            "• CSV dùng cho dữ liệu thô; ảnh/video kết quả lưu trong outputs\n"
            "• Ứng dụng desktop, không sử dụng Web\n\n"
            "Nhóm 2 — Báo cáo Xử lý ảnh\n"
            "Sinh viên thực hiện: Phạm Quốc Huy — MSSV 232848 — DH23TIN01"
        )
        ctk.CTkLabel(
            card, text=info, justify="left",
            font=ctk.CTkFont(size=15), text_color="#BED5EC"
        ).pack(padx=40)

        return page

    # ------------------------------------------------------------------
    # SQL STATUS
    # ------------------------------------------------------------------
    def _initial_db_check(self) -> None:
        threading.Thread(target=self._db_check_worker, daemon=True).start()

    def _db_check_worker(self) -> None:
        ok, message = self.db.test_connection()
        self.after(
            0,
            lambda: self._update_db_status(ok, message, popup=False)
        )

    def check_database_now(self) -> None:
        threading.Thread(
            target=self._db_manual_check_worker, daemon=True
        ).start()

    def _db_manual_check_worker(self) -> None:
        ok, message = self.db.test_connection()
        self.after(
            0,
            lambda: self._update_db_status(ok, message, popup=True)
        )

    def _update_db_status(
        self, ok: bool, message: str, popup: bool
    ) -> None:
        if ok:
            self.db_side_status.configure(
                text="SQL Server: ● Đã kết nối", text_color=GREEN
            )
            if popup:
                messagebox.showinfo(
                    "SQL Server",
                    f"Kết nối thành công.\n\n{message}"
                )
        else:
            self.db_side_status.configure(
                text="SQL Server: ● Chưa kết nối", text_color=RED
            )
            if popup:
                messagebox.showerror(
                    "SQL Server",
                    "Kết nối thất bại.\n\n"
                    f"{message}\n\n"
                    "Hãy kiểm tra config.ini và Server name trong SSMS."
                )

    def on_closing(self) -> None:
        dialog = getattr(self, "_benchmark_dialog", None)
        if dialog is not None and dialog.winfo_exists() and (dialog.running() or dialog.log_path is not None):
            messagebox.showinfo("Benchmark", "Dừng benchmark và chờ kết thúc trước khi đóng ứng dụng.")
            return
        self._close_large_preview()
        self.camera_stop_event.set()
        self.video_stop_event.set()
        self.video_pause_event.clear()
        self.db.close()
        self.destroy()

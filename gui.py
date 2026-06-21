import customtkinter as ctk
from tkinter import messagebox, ttk
import threading
import time
import os
import re
import cv2
from datetime import date
from PIL import Image, ImageTk
from database import (
    register_student, mark_attendance, get_all_students,
    get_today_attendance, get_all_attendance, get_attendance_stats,
    export_csv_manual, delete_student, update_student, get_date_stats,
    get_absent_students, admin_exists, create_admin, verify_admin,
    get_admin_security, verify_security_answer, update_admin_password,
    get_daily_stats_range, get_department_stats, get_hourly_stats,
    get_analytics_summary
)
from take_images import generate_dataset
from train_model import train_system, train_new_student
from recognize import start_recognition

ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")

BG         = "#E8EEF8"
CARD       = "#FFFFFF"
DARK_BTN   = "#0F1629"
ACCENT     = "#1E3A8A"
MUTED      = "#6B7A99"
INPUT_BG   = "#F0F3FA"
BORDER     = "#DDE3EE"
SUCCESS    = "#16A34A"
WARNING    = "#B45309"
WARN_BG    = "#FFFBEB"
TAB_BG     = "#DCE3F0"
BADGE_FACE = "#DBEAFE"
BADGE_MAN  = "#FEF9C3"
BADGE_PRES = "#DCFCE7"

CAM_W = 420
CAM_H = 280


def _font(size=13, weight="normal"):
    return ctk.CTkFont(family="Segoe UI", size=size, weight=weight)


def validate_username(u):
    if len(u) != 8:
        return False, "Username must be exactly 8 characters."
    if not re.search(r'[A-Z]', u):
        return False, "Must contain at least one uppercase letter."
    if not re.search(r'[a-z]', u):
        return False, "Must contain at least one lowercase letter."
    if not re.search(r'[0-9]', u):
        return False, "Must contain at least one number."
    if not re.search(r'[@#$&]', u):
        return False, "Must contain at least one special character (@#$&)."
    return True, ""


def validate_password(p):
    if len(p) < 6:
        return False, "Password must be at least 6 characters."
    if len(p) > 10:
        return False, "Password must be at most 10 characters."
    return True, ""


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Face Recognition Attendance System")
        self.geometry("1100x780")
        self.minsize(900, 680)
        self.configure(fg_color=BG)
        self.resizable(True, True)

        self._attend_cap     = None
        self._attend_running = False
        self._reg_cap        = None
        self._reg_running    = False

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        if admin_exists():
            self._build_login()
        else:
            self._build_setup()

    def _on_close(self):
        self._attend_running = False
        self._reg_running    = False
        if self._attend_cap:
            self._attend_cap.release()
        if self._reg_cap:
            self._reg_cap.release()
        self.destroy()

    # ── SETUP ────────────────────────────────────────────────────────────────
    def _build_setup(self):
        self._setup_frame = ctk.CTkFrame(self, fg_color=BG)
        self._setup_frame.place(relx=0.5, rely=0.5, anchor="center")

        card = ctk.CTkFrame(self._setup_frame, fg_color=CARD, corner_radius=20,
                            border_width=1, border_color=BORDER, width=440, height=700)
        card.pack()
        card.pack_propagate(False)

        ctk.CTkLabel(card, text="Create Admin Account",
                     font=_font(22, "bold"), text_color=ACCENT).pack(pady=(28, 4))
        ctk.CTkLabel(card, text="Set your credentials to continue",
                     font=_font(13), text_color=MUTED).pack(pady=(0, 14))

        hint1 = ctk.CTkFrame(card, fg_color="#EFF6FF", corner_radius=10,
                             border_width=1, border_color="#BFDBFE")
        hint1.pack(fill="x", padx=36, pady=(0, 10))
        ctk.CTkLabel(hint1, text="Username: exactly 8 chars\nuppercase + lowercase + number + @#$&",
                     font=_font(11), text_color="#1E40AF", justify="left").pack(pady=7, padx=12, anchor="w")

        ctk.CTkLabel(card, text="Username", font=_font(13, "bold"), text_color="#1A2340").pack(anchor="w", padx=36)
        self._setup_user = ctk.CTkEntry(card, placeholder_text="e.g. Admin@1x",
                                        fg_color=INPUT_BG, border_color=BORDER, width=368, height=40, corner_radius=10)
        self._setup_user.pack(pady=(4, 10), padx=36)

        hint2 = ctk.CTkFrame(card, fg_color="#EFF6FF", corner_radius=10, border_width=1, border_color="#BFDBFE")
        hint2.pack(fill="x", padx=36, pady=(0, 10))
        ctk.CTkLabel(hint2, text="Password: 6–10 characters",
                     font=_font(11), text_color="#1E40AF").pack(pady=7, padx=12, anchor="w")

        ctk.CTkLabel(card, text="Password", font=_font(13, "bold"), text_color="#1A2340").pack(anchor="w", padx=36)
        self._setup_pass = ctk.CTkEntry(card, placeholder_text="Enter password (6–10 chars)",
                                        show="*", fg_color=INPUT_BG, border_color=BORDER, width=368, height=40, corner_radius=10)
        self._setup_pass.pack(pady=(4, 2), padx=36)

        self._setup_show = False
        def _toggle_setup():
            self._setup_show = not self._setup_show
            self._setup_pass.configure(show="" if self._setup_show else "*")
            _eye_setup.configure(text="🙈  Hide password" if self._setup_show else "👁  Show password")
        _eye_setup = ctk.CTkButton(card, text="👁  Show password",
                                   fg_color="transparent", text_color=MUTED,
                                   hover_color=INPUT_BG, font=_font(11),
                                   height=22, anchor="w", command=_toggle_setup)
        _eye_setup.pack(anchor="w", padx=36, pady=(0, 6))

        self._setup_err = ctk.CTkLabel(card, text="", font=_font(12), text_color="#DC2626", wraplength=360)
        self._setup_err.pack()

        # Security question
        sep = ctk.CTkFrame(card, fg_color=BORDER, height=1)
        sep.pack(fill="x", padx=36, pady=(8, 12))

        ctk.CTkLabel(card, text="Security Question (for password recovery)",
                     font=_font(12, "bold"), text_color="#1A2340").pack(anchor="w", padx=36)
        self._setup_question = ctk.CTkComboBox(card,
            values=[
                "What is your mother's maiden name?",
                "What was the name of your first pet?",
                "What city were you born in?",
                "What is your favourite teacher's name?",
                "What was the name of your first school?",
            ],
            fg_color=INPUT_BG, border_color=BORDER, width=368, height=40, corner_radius=10)
        self._setup_question.set("What is your mother's maiden name?")
        self._setup_question.pack(pady=(4, 10), padx=36)

        ctk.CTkLabel(card, text="Your Answer", font=_font(13, "bold"),
                     text_color="#1A2340").pack(anchor="w", padx=36)
        self._setup_answer = ctk.CTkEntry(card, placeholder_text="Enter your answer",
                                          fg_color=INPUT_BG, border_color=BORDER,
                                          width=368, height=40, corner_radius=10)
        self._setup_answer.pack(pady=(4, 8), padx=36)

        ctk.CTkButton(card, text="Create Account & Continue",
                      fg_color=DARK_BTN, hover_color="#1A2340",
                      font=_font(14, "bold"), height=44, corner_radius=10,
                      width=368, command=self._do_setup).pack(pady=(8, 20), padx=36)

    def _do_setup(self):
        u = self._setup_user.get().strip()
        p = self._setup_pass.get().strip()
        q = self._setup_question.get().strip()
        a = self._setup_answer.get().strip().lower()

        ok, msg = validate_username(u)
        if not ok:
            self._setup_err.configure(text=msg); return
        ok, msg = validate_password(p)
        if not ok:
            self._setup_err.configure(text=msg); return
        if not a:
            self._setup_err.configure(text="Please provide an answer to the security question.")
            return

        ok = create_admin(u, p, q, a)
        if not ok:
            self._setup_err.configure(text="Failed to create admin. Try again.")
            return
        self._setup_frame.place_forget()
        self._build_login()

    # ── LOGIN ─────────────────────────────────────────────────────────────────
    def _build_login(self):
        self._login_frame = ctk.CTkFrame(self, fg_color=BG)
        self._login_frame.place(relx=0.5, rely=0.5, anchor="center")

        card = ctk.CTkFrame(self._login_frame, fg_color=CARD, corner_radius=20,
                            border_width=1, border_color=BORDER, width=440, height=420)
        card.pack()
        card.pack_propagate(False)

        ctk.CTkLabel(card, text="Welcome Back", font=_font(22, "bold"), text_color=ACCENT).pack(pady=(28, 4))
        ctk.CTkLabel(card, text="Sign in to the attendance system", font=_font(13), text_color=MUTED).pack(pady=(0, 22))

        ctk.CTkLabel(card, text="Username", font=_font(13, "bold"), text_color="#1A2340").pack(anchor="w", padx=36)
        self._login_user = ctk.CTkEntry(card, placeholder_text="Enter username",
                                        fg_color=INPUT_BG, border_color=BORDER, width=368, height=40, corner_radius=10)
        self._login_user.pack(pady=(4, 12), padx=36)

        ctk.CTkLabel(card, text="Password", font=_font(13, "bold"), text_color="#1A2340").pack(anchor="w", padx=36)
        self._login_pass = ctk.CTkEntry(card, placeholder_text="Enter password",
                                        show="*", fg_color=INPUT_BG, border_color=BORDER, width=368, height=40, corner_radius=10)
        self._login_pass.pack(pady=(4, 2), padx=36)
        self._login_pass.bind("<Return>", lambda e: self._do_login())

        self._login_show = False
        def _toggle_login():
            self._login_show = not self._login_show
            self._login_pass.configure(show="" if self._login_show else "*")
            _eye_login.configure(text="🙈  Hide password" if self._login_show else "👁  Show password")
        _eye_login = ctk.CTkButton(card, text="👁  Show password",
                                   fg_color="transparent", text_color=MUTED,
                                   hover_color=INPUT_BG, font=_font(11),
                                   height=22, anchor="w", command=_toggle_login)
        _eye_login.pack(anchor="w", padx=36, pady=(0, 4))

        self._login_err = ctk.CTkLabel(card, text="", font=_font(12), text_color="#DC2626")
        self._login_err.pack()

        ctk.CTkButton(card, text="Sign In", fg_color=DARK_BTN, hover_color="#1A2340",
                      font=_font(14, "bold"), height=44, corner_radius=10,
                      width=368, command=self._do_login).pack(pady=(8, 8), padx=36)

        ctk.CTkButton(card, text="🔑  Forgot Password?",
                      fg_color="transparent", text_color=ACCENT,
                      hover_color=INPUT_BG, font=_font(12),
                      height=28, command=self._forgot_password).pack(pady=(0, 16))

    def _do_login(self):
        u = self._login_user.get().strip()
        p = self._login_pass.get().strip()
        if verify_admin(u, p):
            self._login_frame.place_forget()
            self._build_main()
        else:
            self._login_err.configure(text="Incorrect username or password.")

    def _forgot_password(self):
        """Open forgot password popup — verify security answer then reset password."""
        sec_data = get_admin_security()
        if sec_data is None:
            messagebox.showerror("Error", "No admin found. Please restart the application.")
            return

        popup = ctk.CTkToplevel(self)
        popup.title("Reset Password")
        popup.geometry("460x460")
        popup.resizable(False, False)
        popup.configure(fg_color=BG)
        popup.grab_set()

        card = ctk.CTkFrame(popup, fg_color=CARD, corner_radius=16,
                            border_width=1, border_color=BORDER)
        card.pack(fill="both", expand=True, padx=24, pady=24)

        ctk.CTkLabel(card, text="🔑  Reset Password",
                     font=_font(18, "bold"), text_color=ACCENT).pack(pady=(24, 4))
        ctk.CTkLabel(card, text="Answer your security question to reset your password",
                     font=_font(12), text_color=MUTED).pack(pady=(0, 20))

        # Show security question
        q_box = ctk.CTkFrame(card, fg_color="#EFF6FF", corner_radius=10,
                             border_width=1, border_color="#BFDBFE")
        q_box.pack(fill="x", padx=24, pady=(0, 16))
        ctk.CTkLabel(q_box, text=sec_data["sec_question"],
                     font=_font(12), text_color="#1E40AF",
                     wraplength=360).pack(pady=10, padx=12)

        ctk.CTkLabel(card, text="Your Answer", font=_font(13, "bold"),
                     text_color="#1A2340").pack(anchor="w", padx=24)
        answer_entry = ctk.CTkEntry(card, placeholder_text="Enter your answer",
                                    fg_color=INPUT_BG, border_color=BORDER,
                                    height=40, corner_radius=10)
        answer_entry.pack(fill="x", padx=24, pady=(4, 16))

        ctk.CTkLabel(card, text="New Password (6–10 chars)", font=_font(13, "bold"),
                     text_color="#1A2340").pack(anchor="w", padx=24)
        new_pass_entry = ctk.CTkEntry(card, placeholder_text="Enter new password",
                                      show="*", fg_color=INPUT_BG, border_color=BORDER,
                                      height=40, corner_radius=10)
        new_pass_entry.pack(fill="x", padx=24, pady=(4, 8))

        status_lbl = ctk.CTkLabel(card, text="", font=_font(12), wraplength=380)
        status_lbl.pack()

        def reset():
            ans  = answer_entry.get().strip().lower()
            newp = new_pass_entry.get().strip()

            if not verify_security_answer(ans):
                status_lbl.configure(text="❌ Wrong answer. Try again.", text_color="#DC2626")
                return

            ok, msg = validate_password(newp)
            if not ok:
                status_lbl.configure(text=msg, text_color=WARNING)
                return

            if update_admin_password(newp):
                status_lbl.configure(text="✓ Password reset successfully!", text_color=SUCCESS)
                popup.after(1500, popup.destroy)
            else:
                status_lbl.configure(text="Failed to reset password. Try again.", text_color="#DC2626")

        ctk.CTkButton(card, text="Reset Password",
                      fg_color=DARK_BTN, hover_color="#1A2340",
                      font=_font(13, "bold"), height=42, corner_radius=10,
                      command=reset).pack(fill="x", padx=24, pady=(8, 8))

        ctk.CTkButton(card, text="Cancel",
                      fg_color="transparent", text_color=MUTED,
                      hover_color=INPUT_BG, font=_font(12), height=30,
                      command=popup.destroy).pack()

    # ── MAIN SHELL ────────────────────────────────────────────────────────────
    def _build_main(self):
        hdr = ctk.CTkFrame(self, fg_color=BG)
        hdr.pack(fill="x", pady=(20, 0))
        ctk.CTkLabel(hdr, text="Face Recognition Attendance System",
                     font=_font(22, "bold"), text_color=ACCENT).pack()
        ctk.CTkLabel(hdr, text="Mark your attendance using face recognition or manual entry",
                     font=_font(13), text_color=MUTED).pack(pady=(2, 0))

        tab_bar = ctk.CTkFrame(self, fg_color=TAB_BG, corner_radius=14)
        tab_bar.pack(fill="x", padx=20, pady=12)
        tab_bar.columnconfigure((0, 1, 2), weight=1)

        self._tabs = {}
        self._tab_panels = {}
        for col, (key, label) in enumerate([
            ("attend",   "Mark Attendance"),
            ("register", "Register User"),
            ("records",  "Attendance Records"),
            ("analytics","Analytics Dashboard"),
        ]):
            btn = ctk.CTkButton(tab_bar, text=label,
                                fg_color=CARD if col == 0 else "transparent",
                                text_color="#1A2340" if col == 0 else MUTED,
                                hover_color=CARD, font=_font(13, "bold"),
                                height=40, corner_radius=10,
                                command=lambda k=key: self._switch_tab(k))
            btn.grid(row=0, column=col, padx=5, pady=5, sticky="ew")
            self._tabs[key] = btn

        self._content = ctk.CTkFrame(self, fg_color=BG)
        self._content.pack(fill="both", expand=True, padx=20, pady=(0, 10))

        self._build_attend_tab()
        self._build_register_tab()
        self._build_records_tab()
        self._build_analytics_tab()
        self._switch_tab("attend")

    def _switch_tab(self, key):
        for k, btn in self._tabs.items():
            btn.configure(fg_color=CARD if k == key else "transparent",
                          text_color="#1A2340" if k == key else MUTED)
        for k, panel in self._tab_panels.items():
            if k == key:
                panel.pack(fill="both", expand=True)
            else:
                panel.pack_forget()
        if key == "records":
            self._refresh_records()
        if key == "analytics":
            self._refresh_analytics()

    def _card(self, parent, **kw):
        return ctk.CTkFrame(parent, fg_color=CARD, corner_radius=14,
                            border_width=1, border_color=BORDER, **kw)

    # ── TAB 1: MARK ATTENDANCE ────────────────────────────────────────────────
    def _build_attend_tab(self):
        panel = ctk.CTkFrame(self._content, fg_color=BG)
        self._tab_panels["attend"] = panel

        today_str = date.today().strftime("%A, %d %B %Y")

        # ── Top stats bar ────────────────────────────────────────────────────
        stats_card = self._card(panel)
        stats_card.pack(fill="x", pady=(0, 12))

        sr = ctk.CTkFrame(stats_card, fg_color="transparent")
        sr.pack(fill="x", padx=20, pady=14)
        sr.grid_columnconfigure((0, 1, 2), weight=1, uniform="sr")

        # Date
        dc = ctk.CTkFrame(sr, fg_color="transparent")
        dc.grid(row=0, column=0)
        ctk.CTkLabel(dc, text="📅", font=_font(22)).pack()
        ctk.CTkLabel(dc, text=today_str, font=_font(13, "bold"), text_color=ACCENT).pack(pady=(2, 0))
        ctk.CTkLabel(dc, text="Today", font=_font(11), text_color=MUTED).pack()

        # Present
        pc = ctk.CTkFrame(sr, fg_color="transparent")
        pc.grid(row=0, column=1)
        self._attend_stat_present = ctk.CTkLabel(pc, text="0", font=_font(28, "bold"), text_color=SUCCESS)
        self._attend_stat_present.pack()
        ctk.CTkLabel(pc, text="Present Today", font=_font(11), text_color=MUTED).pack()

        # Absent
        ac = ctk.CTkFrame(sr, fg_color="transparent")
        ac.grid(row=0, column=2)
        self._attend_stat_absent = ctk.CTkLabel(ac, text="0", font=_font(28, "bold"), text_color="#DC2626")
        self._attend_stat_absent.pack()
        ctk.CTkLabel(ac, text="Absent Today", font=_font(11), text_color=MUTED).pack()

        # ── Main two-column layout ──────────────────────────────────────────
        main_row = ctk.CTkFrame(panel, fg_color="transparent")
        main_row.pack(fill="both", expand=True)
        main_row.grid_columnconfigure(0, weight=3)
        main_row.grid_columnconfigure(1, weight=2)

        # ── LEFT: Face Recognition Card ──────────────────────────────────────
        face_card = self._card(main_row)
        face_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self._face_card = face_card

        hdr = ctk.CTkFrame(face_card, fg_color="transparent")
        hdr.pack(fill="x", padx=20, pady=(16, 0))
        ctk.CTkLabel(hdr, text="📷  Face Recognition", font=_font(16, "bold"), text_color="#1A2340").pack(side="left")
        badge = ctk.CTkLabel(hdr, text="RECOMMENDED", fg_color="#DCFCE7", text_color="#16A34A",
                             corner_radius=6, font=_font(10, "bold"), width=100, height=22)
        badge.pack(side="right")

        ctk.CTkLabel(face_card, text="Fast & accurate — just look at the camera",
                     font=_font(12), text_color=MUTED, anchor="w").pack(anchor="w", padx=20, pady=(2, 12))

        self._attend_cam_lbl = ctk.CTkLabel(
            face_card, text="📸\n\nPosition your face in the frame",
            fg_color="#0F1629", corner_radius=14,
            width=CAM_W, height=CAM_H,
            font=_font(14), text_color="#8892A8"
        )
        self._attend_cam_lbl.pack(padx=20)

        self._attend_cam_btn = ctk.CTkButton(
            face_card, text="📷  Start Camera",
            fg_color=DARK_BTN, hover_color="#1A2340",
            font=_font(14, "bold"), height=46, corner_radius=12,
            command=self._toggle_attend_cam)
        self._attend_cam_btn.pack(fill="x", padx=20, pady=(12, 4))

        self._attend_status = ctk.CTkLabel(face_card, text="Ready", font=_font(12), text_color=MUTED)
        self._attend_status.pack(pady=(0, 4))

        ctk.CTkButton(face_card, text="⌨️  Camera not working? Use manual entry",
                      fg_color="transparent", text_color=ACCENT, hover_color=BG,
                      font=_font(12), height=28, command=self._show_manual_dialog).pack(pady=(0, 16))

        # ── RIGHT: Today's Attendance Card ───────────────────────────────────
        today_card = self._card(main_row)
        today_card.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        self._today_card = today_card

        thdr = ctk.CTkFrame(today_card, fg_color="transparent")
        thdr.pack(fill="x", padx=20, pady=(16, 8))
        ctk.CTkLabel(thdr, text="🗓  Today's Attendance", font=_font(16, "bold"), text_color="#1A2340").pack(side="left")
        self._today_count_lbl = ctk.CTkLabel(thdr, text="(0)", font=_font(14), text_color=MUTED)
        self._today_count_lbl.pack(side="left", padx=8)

        ctk.CTkButton(thdr, text="➕  Manual Entry",
                       fg_color="transparent", text_color=ACCENT,
                       border_width=1.5, border_color="#BFDBFE",
                       hover_color="#EFF6FF", font=_font(11, "bold"),
                       height=28, corner_radius=8,
                       command=self._show_manual_dialog).pack(side="right")

        self._today_scroll = ctk.CTkScrollableFrame(today_card, fg_color="transparent", height=340)
        self._today_scroll.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        self._today_frame = self._today_scroll

        ctk.CTkLabel(self._today_frame, text="No attendance marked yet today",
                     font=_font(13), text_color=MUTED).pack(pady=24)

        self._refresh_today()

    def _show_manual_dialog(self):
        dialog = ctk.CTkToplevel(self)
        dialog.title("Manual Attendance Entry")
        dialog.geometry("420x340")
        dialog.resizable(False, False)
        dialog.configure(fg_color=BG)
        dialog.grab_set()

        card = ctk.CTkFrame(dialog, fg_color=CARD, corner_radius=16,
                            border_width=1, border_color=BORDER)
        card.pack(fill="both", expand=True, padx=20, pady=20)

        ctk.CTkLabel(card, text="👤  Manual Entry", font=_font(18, "bold"), text_color=ACCENT).pack(pady=(20, 4))
        ctk.CTkLabel(card, text="Enter your details to mark attendance",
                     font=_font(12), text_color=MUTED).pack(pady=(0, 18))

        ctk.CTkLabel(card, text="Full Name", font=_font(13, "bold"), text_color="#1A2340").pack(anchor="w", padx=24)
        name_entry = ctk.CTkEntry(card, placeholder_text="Enter your name",
                                  fg_color=INPUT_BG, border_color=BORDER, height=38, corner_radius=10)
        name_entry.pack(fill="x", padx=24, pady=(4, 12))
        name_entry.focus()

        ctk.CTkLabel(card, text="Roll Number / Employee ID", font=_font(13, "bold"), text_color="#1A2340").pack(anchor="w", padx=24)
        roll_entry = ctk.CTkEntry(card, placeholder_text="Enter your roll number",
                                  fg_color=INPUT_BG, border_color=BORDER, height=38, corner_radius=10)
        roll_entry.pack(fill="x", padx=24, pady=(4, 8))
        roll_entry.bind("<Return>", lambda e: submit())

        status_lbl = ctk.CTkLabel(card, text="", font=_font(12))
        status_lbl.pack()

        def submit():
            name = name_entry.get().strip()
            roll = roll_entry.get().strip()
            if not name or not roll:
                status_lbl.configure(text="Please fill in both fields.", text_color=WARNING)
                return
            result, d, t = mark_attendance(roll, name, method="Manual")
            if result == "Marked":
                status_lbl.configure(text=f"✓ Marked for {name} at {t}", text_color=SUCCESS)
                self._refresh_today()
                dialog.after(1200, dialog.destroy)
            elif result == "Already Marked":
                status_lbl.configure(text=f"Already marked today for {name}.", text_color=WARNING)
            else:
                status_lbl.configure(text="Error marking attendance.", text_color="#DC2626")

        btn_row = ctk.CTkFrame(card, fg_color="transparent")
        btn_row.pack(fill="x", padx=24, pady=(8, 20))
        btn_row.columnconfigure(0, weight=1)
        btn_row.columnconfigure(1, weight=1)

        ctk.CTkButton(btn_row, text="✔  Mark Attendance", fg_color=DARK_BTN, hover_color="#1A2340",
                      font=_font(13, "bold"), height=40, corner_radius=10,
                      command=submit).grid(row=0, column=0, padx=(0, 6), sticky="ew")
        ctk.CTkButton(btn_row, text="Cancel", fg_color="transparent", text_color="#1A2340",
                      border_width=1.5, border_color=BORDER, hover_color=INPUT_BG,
                      font=_font(13), height=40, corner_radius=10,
                      command=dialog.destroy).grid(row=0, column=1, sticky="ew")

    def _toggle_attend_cam(self):
        if not self._attend_running:
            self._attend_running = True
            self._attend_cam_btn.configure(text="⏹  Stop Camera")
            self._attend_cam_lbl.configure(
                text="📷\n\nRecognition window opening...\nLook at the camera window that opens",
                image=None)
            self._attend_status.configure(
                text="Face recognition window is open — place your face in the green box",
                text_color=ACCENT)
            self._attend_thread = threading.Thread(
                target=self._run_recognition, daemon=True)
            self._attend_thread.start()
        else:
            self._attend_status.configure(
                text="Press Q in the camera window to stop.", text_color=MUTED)

    def _run_recognition(self):
        def callback(sid, name, status):
            msg   = f"✓ {name} — Attendance {status}" if status == "Marked" else f"{name} — Already marked today"
            color = SUCCESS if status == "Marked" else MUTED
            self.after(0, lambda: self._attend_status.configure(text=msg, text_color=color))
            self.after(0, self._refresh_today)

        result = start_recognition(ui_callback=callback)
        if not result:
            self.after(0, lambda: messagebox.showerror(
                "No Encodings",
                "No trained model found.\nPlease register users and train the model first."
            ))
        self._attend_running = False
        self.after(0, lambda: self._attend_cam_btn.configure(text="📷  Start Camera"))
        self.after(0, lambda: self._attend_cam_lbl.configure(
            text="📸\n\nPosition your face in the frame", image=None))

    def _refresh_today(self):
        records = get_today_attendance()
        students = get_all_students()
        present = len(records)
        absent = max(0, len(students) - present)
        self._today_count_lbl.configure(text=f"({present})")
        self._attend_stat_present.configure(text=str(present))
        self._attend_stat_absent.configure(text=str(absent))

        for w in self._today_frame.winfo_children():
            w.destroy()
        if not records:
            ctk.CTkLabel(self._today_frame, text="No attendance marked yet today",
                         font=_font(13), text_color=MUTED).pack(pady=24)
            return
        for r in records:
            row = ctk.CTkFrame(self._today_frame, fg_color=INPUT_BG, corner_radius=10)
            row.pack(fill="x", pady=3)
            row.columnconfigure(1, weight=1)

            initials = "".join(x[0].upper() for x in r["name"].split()[:2])
            ctk.CTkLabel(row, text=initials, width=38, height=38, fg_color="#DBEAFE",
                         text_color=ACCENT, corner_radius=19, font=_font(13, "bold")).grid(
                             row=0, column=0, padx=(10, 10), pady=8)

            info = ctk.CTkFrame(row, fg_color="transparent")
            info.grid(row=0, column=1, sticky="ew", pady=8)
            ctk.CTkLabel(info, text=r["name"], font=_font(13, "bold"), text_color="#1A2340", anchor="w").pack(anchor="w")
            ctk.CTkLabel(info, text=f"{r['student_id']}  ·  {r['time']}", font=_font(11), text_color=MUTED, anchor="w").pack(anchor="w")

            bc = BADGE_FACE if r["method"] == "Face Recognition" else BADGE_MAN
            bt = ACCENT if r["method"] == "Face Recognition" else "#854D0E"
            bl = "Face" if r["method"] == "Face Recognition" else "Manual"
            ctk.CTkLabel(row, text=bl, fg_color=bc, text_color=bt,
                         corner_radius=10, font=_font(11, "bold"), width=58, height=24).grid(
                             row=0, column=2, padx=(0, 12))

    # ── TAB 2: REGISTER USER ──────────────────────────────────────────────────
    def _build_register_tab(self):
        panel = ctk.CTkScrollableFrame(self._content, fg_color=BG)
        self._tab_panels["register"] = panel

        # ── Top: form + camera side by side ──────────────────────────────────
        top_card = self._card(panel)
        top_card.pack(fill="x", pady=(0, 10))

        ctk.CTkLabel(top_card, text="Register New User",
                     font=_font(15, "bold"), text_color="#1A2340").pack(anchor="w", padx=20, pady=(16, 12))

        # Two-column frame
        cols = ctk.CTkFrame(top_card, fg_color="transparent")
        cols.pack(fill="x", padx=20, pady=(0, 16))
        cols.columnconfigure(0, weight=1)
        cols.columnconfigure(1, weight=0)   # right column fixed width

        # ── LEFT: form fields ─────────────────────────────────────────────────
        left = ctk.CTkFrame(cols, fg_color="transparent")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 20))

        ctk.CTkLabel(left, text="Name", font=_font(13, "bold"), text_color="#1A2340").pack(anchor="w")
        self._reg_name = ctk.CTkEntry(left, placeholder_text="Enter name",
                                      fg_color=INPUT_BG, border_color=BORDER, height=38, corner_radius=10)
        self._reg_name.pack(fill="x", pady=(4, 10))

        ctk.CTkLabel(left, text="Roll Number / Employee ID", font=_font(13, "bold"), text_color="#1A2340").pack(anchor="w")
        self._reg_roll = ctk.CTkEntry(left, placeholder_text="Enter roll number",
                                      fg_color=INPUT_BG, border_color=BORDER, height=38, corner_radius=10)
        self._reg_roll.pack(fill="x", pady=(4, 10))

        ctk.CTkLabel(left, text="Department", font=_font(13, "bold"), text_color="#1A2340").pack(anchor="w")
        self._reg_dept = ctk.CTkComboBox(left,
            values=["Computer Science", "Electronics", "Mechanical", "Civil", "Business", "General"],
            fg_color=INPUT_BG, border_color=BORDER, height=38, corner_radius=10)
        self._reg_dept.set("Computer Science")
        self._reg_dept.pack(fill="x", pady=(4, 16))

        # Status / progress
        self._reg_status = ctk.CTkLabel(left, text="", font=_font(12), text_color=SUCCESS, wraplength=340)
        self._reg_status.pack(anchor="w", pady=(0, 6))

        self._prog_bar = ctk.CTkProgressBar(left, height=6, fg_color=BORDER, progress_color=ACCENT)
        self._prog_bar.set(0)
        self._prog_lbl = ctk.CTkLabel(left, text="", font=_font(11), text_color=MUTED)

        # Buttons
        ctk.CTkButton(left, text="👤  Register & Capture Face",
                      fg_color=DARK_BTN, hover_color="#1A2340",
                      font=_font(13, "bold"), height=44, corner_radius=10,
                      command=self._start_register).pack(fill="x", pady=(0, 8))

        ctk.CTkButton(left, text="🧠  Re-Train All Students",
                      fg_color=ACCENT, hover_color="#1E3A8A",
                      font=_font(13, "bold"), height=44, corner_radius=10,
                      command=self._run_training).pack(fill="x")
        ctk.CTkLabel(left, text="Use only if recognition fails or you deleted a student",
                     font=_font(10), text_color=MUTED, wraplength=320).pack(anchor="w", pady=(2,0))

        self._train_status = ctk.CTkLabel(left, text="", font=_font(12), text_color=SUCCESS)
        self._train_status.pack(anchor="w", pady=(8, 0))

        # ── RIGHT: fixed-size camera ──────────────────────────────────────────
        right = ctk.CTkFrame(cols, fg_color="transparent")
        right.grid(row=0, column=1, sticky="n", padx=(0, 0))

        ctk.CTkLabel(right, text="Capture Face Photo",
                     font=_font(13, "bold"), text_color="#1A2340").pack(anchor="w", pady=(0, 6))

        self._reg_cam_lbl = ctk.CTkLabel(
            right, text="📸",
            fg_color="#0F1629", corner_radius=10,
            width=CAM_W, height=CAM_H,
            font=_font(32), text_color="#8892A8"
        )
        self._reg_cam_lbl.pack(pady=(0, 8))

        self._reg_cam_btn = ctk.CTkButton(
            right, text="📷  Start Camera",
            fg_color=DARK_BTN, hover_color="#1A2340",
            font=_font(13, "bold"), height=44, corner_radius=10,
            width=CAM_W, command=self._toggle_reg_cam)
        self._reg_cam_btn.pack(fill="x")

        # ── Registered users list ─────────────────────────────────────────────
        user_card = self._card(panel)
        user_card.pack(fill="x", pady=(0, 10))

        hr = ctk.CTkFrame(user_card, fg_color="transparent")
        hr.pack(fill="x", padx=20, pady=(16, 8))
        ctk.CTkLabel(hr, text="Registered Users", font=_font(14, "bold"), text_color="#1A2340").pack(side="left")
        self._user_count_lbl = ctk.CTkLabel(hr, text="(0)", font=_font(13), text_color=MUTED)
        self._user_count_lbl.pack(side="left", padx=6)

        self._user_list_frame = ctk.CTkFrame(user_card, fg_color="transparent")
        self._user_list_frame.pack(fill="x", padx=20, pady=(0, 16))
        self._refresh_users()

    # ── REGISTER CAMERA ───────────────────────────────────────────────────────
    def _toggle_reg_cam(self):
        if not self._reg_running:
            self._reg_cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not self._reg_cap.isOpened():
                self._reg_cap = cv2.VideoCapture(0)
            if not self._reg_cap.isOpened():
                messagebox.showerror("Camera Error", "Could not open webcam.")
                return
            self._reg_running = True
            self._reg_cam_btn.configure(text="⏹  Stop Camera")
            self._update_reg_frame()
        else:
            self._reg_running = False
            if self._reg_cap:
                self._reg_cap.release()
                self._reg_cap = None
            self._reg_cam_btn.configure(text="📷  Start Camera")
            self._reg_cam_lbl.configure(text="📸", image=None)

    def _update_reg_frame(self):
        if not self._reg_running:
            return
        ret, frame = self._reg_cap.read()
        if ret:
            frame     = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img       = Image.fromarray(frame_rgb).resize((CAM_W, CAM_H), Image.LANCZOS)
            ctk_img   = ctk.CTkImage(light_image=img, size=(CAM_W, CAM_H))
            self._reg_cam_lbl.configure(image=ctk_img, text="")
            self._reg_cam_lbl._img = ctk_img
        self.after(33, self._update_reg_frame)

    def _start_register(self):
        name = self._reg_name.get().strip()
        roll = self._reg_roll.get().strip()
        dept = self._reg_dept.get()
        if not name or not roll:
            self._reg_status.configure(text="Please fill Name and Roll Number.", text_color=WARNING)
            return

        register_student(roll, name, dept)
        self._reg_status.configure(text=f"Opening capture window for {name}...", text_color=ACCENT)
        self._prog_bar.pack(fill="x", pady=(0, 4))
        self._prog_bar.set(0)
        self._prog_lbl.configure(text="0 / 9")
        self._prog_lbl.pack(anchor="e")

        def progress_cb(pct):
            self._prog_bar.set(pct / 100)
            self._prog_lbl.configure(text=f"{int(pct * 9 / 100)} / 9")

        # ── Release GUI camera NOW before starting thread ─────────────────────
        self._reg_running = False
        if self._reg_cap:
            self._reg_cap.release()
            self._reg_cap = None
        self._reg_cam_btn.configure(text="📷  Start Camera")
        self._reg_cam_lbl.configure(text="📸\n\nCapturing in progress...", image=None)

        def run():
            time.sleep(1.5)
            generate_dataset(roll, name, ui_callback=progress_cb)
            self.after(0, self._on_capture_done, name, roll)

        threading.Thread(target=run, daemon=True).start()

    def _release_reg_cam(self):
        self._reg_running = False
        if self._reg_cap:
            self._reg_cap.release()
            self._reg_cap = None
        self._reg_cam_btn.configure(text="📷  Start Camera")
        self._reg_cam_lbl.configure(text="📸\n\nCapturing in progress...", image=None)

    def _on_capture_done(self, name, roll):
        self._reg_status.configure(
            text=f"✓ {name} captured! Training model for this student...",
            text_color=ACCENT)
        self._prog_bar.pack_forget()
        self._prog_lbl.pack_forget()
        self._reg_name.delete(0, "end")
        self._reg_roll.delete(0, "end")
        self._refresh_users()

        # Auto incremental train for just this new student
        def _safe(t): return t.replace("/","-").replace("\\","-").replace(":","-").replace(" ","_")
        folder_name = f"{_safe(roll)}_{_safe(name)}"

        def run_train():
            ok, msg = train_new_student(folder_name)
            if ok:
                self.after(0, lambda: self._reg_status.configure(
                    text=f"✓ {name} registered and trained successfully!",
                    text_color=SUCCESS))
                self.after(0, lambda: self._train_status.configure(
                    text=f"✓ Model updated for {name}.", text_color=SUCCESS))
            else:
                self.after(0, lambda: self._reg_status.configure(
                    text=f"Captured but training failed: {msg}", text_color=WARNING))

        threading.Thread(target=run_train, daemon=True).start()

    def _run_training(self):
        self._train_status.configure(text="⏳ Training... please wait.", text_color=ACCENT)
        def run():
            result = train_system()
            ok, msg = result if isinstance(result, tuple) else (result, "")
            if ok:
                text  = f"✓ {msg}"
                color = SUCCESS
            else:
                text  = f"✗ {msg}"
                color = "#DC2626"
            self.after(0, lambda: self._train_status.configure(text=text, text_color=color))
        threading.Thread(target=run, daemon=True).start()

    def _edit_user(self, student):
        """Open a popup dialog to edit student details."""
        dialog = ctk.CTkToplevel(self)
        dialog.title("Edit User")
        dialog.geometry("460x500")
        dialog.minsize(460, 500)
        dialog.resizable(False, False)
        dialog.configure(fg_color=BG)
        dialog.grab_set()

        ctk.CTkLabel(dialog, text="Edit Student Details",
                     font=_font(16, "bold"), text_color=ACCENT).pack(pady=(24, 4))
        ctk.CTkLabel(dialog, text="Update the details below and click Save.",
                     font=_font(12), text_color=MUTED).pack(pady=(0, 20))

        card = ctk.CTkFrame(dialog, fg_color=CARD, corner_radius=14,
                            border_width=1, border_color=BORDER)
        card.pack(fill="x", padx=24, pady=(0, 16))

        ctk.CTkLabel(card, text="Full Name", font=_font(13, "bold"),
                     text_color="#1A2340").pack(anchor="w", padx=20, pady=(16, 0))
        name_entry = ctk.CTkEntry(card, fg_color=INPUT_BG, border_color=BORDER,
                                  height=38, corner_radius=10)
        name_entry.pack(fill="x", padx=20, pady=(4, 12))
        name_entry.insert(0, student["name"])

        ctk.CTkLabel(card, text="Roll Number / Employee ID", font=_font(13, "bold"),
                     text_color="#1A2340").pack(anchor="w", padx=20)
        roll_entry = ctk.CTkEntry(card, fg_color=INPUT_BG, border_color=BORDER,
                                  height=38, corner_radius=10)
        roll_entry.pack(fill="x", padx=20, pady=(4, 12))
        roll_entry.insert(0, student["student_id"])

        ctk.CTkLabel(card, text="Department", font=_font(13, "bold"),
                     text_color="#1A2340").pack(anchor="w", padx=20)
        dept_combo = ctk.CTkComboBox(card,
            values=["Computer Science", "Electronics", "Mechanical",
                    "Civil", "Business", "General"],
            fg_color=INPUT_BG, border_color=BORDER, height=38, corner_radius=10)
        dept_combo.set(student.get("department", "General"))
        dept_combo.pack(fill="x", padx=20, pady=(4, 16))

        status_lbl = ctk.CTkLabel(dialog, text="", font=_font(12))
        status_lbl.pack()

        def save():
            new_name = name_entry.get().strip()
            new_roll = roll_entry.get().strip()
            new_dept = dept_combo.get()
            if not new_name or not new_roll:
                status_lbl.configure(text="Name and Roll Number cannot be empty.",
                                     text_color=WARNING)
                return
            ok = update_student(student["student_id"], new_roll, new_name, new_dept)
            if ok:
                # Also rename dataset folder if roll/name changed
                def _safe(t): return t.replace("/","-").replace("\\","-").replace(":","-").replace(" ","_")
                old_folder = f"{_safe(student['student_id'])}_{_safe(student['name'])}"
                new_folder = f"{_safe(new_roll)}_{_safe(new_name)}"
                if old_folder != new_folder:
                    import shutil
                    old_path = os.path.join("dataset", old_folder)
                    new_path = os.path.join("dataset", new_folder)
                    if os.path.exists(old_path):
                        shutil.move(old_path, new_path)
                    # Remove old encodings — must retrain
                    enc_path = os.path.join("trainer", "encodings.pickle")
                    if os.path.exists(enc_path):
                        os.remove(enc_path)
                    self._train_status.configure(
                        text="Details updated. Please re-train the model.",
                        text_color=WARNING)

                status_lbl.configure(text="✓ Saved successfully!", text_color=SUCCESS)
                self._refresh_users()
                dialog.after(1000, dialog.destroy)
            else:
                status_lbl.configure(text="Failed to save. Try again.", text_color="#DC2626")

        btn_row = ctk.CTkFrame(dialog, fg_color="transparent")
        btn_row.pack(fill="x", padx=24, pady=(8, 0))
        btn_row.columnconfigure(0, weight=1)
        btn_row.columnconfigure(1, weight=1)

        ctk.CTkButton(btn_row, text="💾  Save Changes",
                      fg_color=DARK_BTN, hover_color="#1A2340",
                      font=_font(13, "bold"), height=42, corner_radius=10,
                      command=save).grid(row=0, column=0, padx=(0, 6), sticky="ew")
        ctk.CTkButton(btn_row, text="Cancel",
                      fg_color="transparent", text_color="#1A2340",
                      border_width=1.5, border_color=BORDER,
                      hover_color=INPUT_BG, font=_font(13), height=42, corner_radius=10,
                      command=dialog.destroy).grid(row=0, column=1, sticky="ew")

    def _delete_user(self, student_id, name, folder_name):
        confirm = messagebox.askyesno(
            "Delete User",
            f"Delete '{name}' ({student_id})?\n\nThis will also remove:\n• Their face dataset images\n• Their attendance records"
        )
        if not confirm:
            return
        delete_student(student_id)
        import shutil
        dataset_path = os.path.join("dataset", folder_name)
        if os.path.exists(dataset_path):
            shutil.rmtree(dataset_path)
        enc_path = os.path.join("trainer", "encodings.pickle")
        if os.path.exists(enc_path):
            os.remove(enc_path)
        self._refresh_users()
        self._train_status.configure(
            text="User deleted. Please re-train the model.", text_color=WARNING)

    def _refresh_users(self):
        students = get_all_students()
        self._user_count_lbl.configure(text=f"({len(students)})")
        for w in self._user_list_frame.winfo_children():
            w.destroy()
        if not students:
            ctk.CTkLabel(self._user_list_frame, text="No users registered yet",
                         font=_font(13), text_color=MUTED).pack(pady=16)
            return
        for s in students:
            def _safe(t): return t.replace("/","-").replace("\\","-").replace(":","-").replace(" ","_")
            folder_name = f"{_safe(s['student_id'])}_{_safe(s['name'])}"

            row = ctk.CTkFrame(self._user_list_frame, fg_color=INPUT_BG, corner_radius=10)
            row.pack(fill="x", pady=4)
            row.columnconfigure(1, weight=1)

            initials = "".join(x[0].upper() for x in s["name"].split()[:2])
            ctk.CTkLabel(row, text=initials, width=38, height=38, fg_color="#DBEAFE",
                         text_color=ACCENT, corner_radius=19,
                         font=_font(12, "bold")).grid(row=0, column=0, padx=(12, 10), pady=10)

            info = ctk.CTkFrame(row, fg_color="transparent")
            info.grid(row=0, column=1, sticky="ew", pady=10)
            ctk.CTkLabel(info, text=s["name"], font=_font(13, "bold"),
                         text_color="#1A2340", anchor="w").pack(anchor="w")
            ctk.CTkLabel(info, text=f"{s['student_id']} · {s['department']}",
                         font=_font(11), text_color=MUTED, anchor="w").pack(anchor="w")

            # Edit button
            ctk.CTkButton(row, text="✏  Edit",
                          fg_color="#EFF6FF", text_color=ACCENT,
                          hover_color="#DBEAFE", font=_font(11, "bold"),
                          width=72, height=32, corner_radius=8,
                          command=lambda student=dict(s): self._edit_user(student)).grid(
                              row=0, column=2, padx=(0, 6))

            # Delete button
            ctk.CTkButton(row, text="🗑  Delete",
                          fg_color="#FEE2E2", text_color="#DC2626",
                          hover_color="#FECACA", font=_font(11, "bold"),
                          width=80, height=32, corner_radius=8,
                          command=lambda sid=s["student_id"], n=s["name"], fn=folder_name:
                              self._delete_user(sid, n, fn)).grid(
                                  row=0, column=3, padx=(0, 12))



    # ── TAB 3: ATTENDANCE RECORDS ─────────────────────────────────────────────
    def _build_records_tab(self):
        panel = ctk.CTkScrollableFrame(self._content, fg_color=BG)
        self._tab_panels["records"] = panel

        # Stats card
        stats_card = self._card(panel)
        stats_card.pack(fill="x", pady=(0, 10))

        shdr = ctk.CTkFrame(stats_card, fg_color="transparent")
        shdr.pack(fill="x", padx=20, pady=(16, 10))
        ctk.CTkLabel(shdr, text="Attendance Overview", font=_font(14, "bold"),
                     text_color="#1A2340").pack(side="left")
        ctk.CTkButton(shdr, text="⬇  Export CSV", fg_color="transparent", text_color="#1A2340",
                      border_width=1.5, border_color=BORDER, hover_color=INPUT_BG,
                      font=_font(12), height=32, corner_radius=10,
                      command=self._export_csv).pack(side="right")

        stat_row = ctk.CTkFrame(stats_card, fg_color="transparent")
        stat_row.pack(fill="x", padx=20, pady=(0, 16))
        stat_row.columnconfigure((0, 1, 2), weight=1)

        self._stat_labels = {}
        self._stat_card_labels = {}

        for i, (key, label, color) in enumerate([
            ("present", "Students Present", SUCCESS),
            ("absent",  "Students Absent",  "#DC2626"),
            ("students","Registered Users", MUTED),
        ]):
            cell = ctk.CTkFrame(stat_row, fg_color=INPUT_BG, corner_radius=12)
            cell.grid(row=0, column=i, padx=6, sticky="ew")
            n = ctk.CTkLabel(cell, text="0", font=_font(26, "bold"), text_color="#1A2340")
            n.pack(pady=(12, 2))
            sub = ctk.CTkLabel(cell, text=label, font=_font(12), text_color=color)
            sub.pack(pady=(0, 12))
            self._stat_labels[key]      = n
            self._stat_card_labels[key] = sub

        # ── Date Filter card ──────────────────────────────────────────────────
        filter_card = self._card(panel)
        filter_card.pack(fill="x", pady=(0, 10))

        frow = ctk.CTkFrame(filter_card, fg_color="transparent")
        frow.pack(fill="x", padx=20, pady=14)

        ctk.CTkLabel(frow, text="🗓  Filter by Date:",
                     font=_font(13, "bold"), text_color="#1A2340").pack(side="left")

        self._filter_date_lbl = ctk.CTkLabel(
            frow, text="All Dates",
            font=_font(13), text_color=ACCENT,
            fg_color="#EFF6FF", corner_radius=8,
            width=120, height=30)
        self._filter_date_lbl.pack(side="left", padx=10)

        ctk.CTkButton(frow, text="📅  Pick Date",
                      fg_color=DARK_BTN, hover_color="#1A2340",
                      font=_font(12, "bold"), height=34, corner_radius=8, width=120,
                      command=self._open_calendar).pack(side="left", padx=(0, 8))

        ctk.CTkButton(frow, text="✕  Clear Filter",
                      fg_color="transparent", text_color=MUTED,
                      border_width=1.5, border_color=BORDER,
                      hover_color=INPUT_BG, font=_font(12),
                      height=34, corner_radius=8, width=110,
                      command=self._clear_date_filter).pack(side="left")

        self._selected_date_filter = None   # None = show all

        # History card
        hist_card = self._card(panel)
        hist_card.pack(fill="x", pady=(0, 10))

        hdr_row = ctk.CTkFrame(hist_card, fg_color="transparent")
        hdr_row.pack(fill="x", padx=20, pady=(16, 8))
        ctk.CTkLabel(hdr_row, text="Attendance History",
                     font=_font(14, "bold"), text_color="#1A2340").pack(side="left")
        ctk.CTkLabel(hdr_row, text="Grouped by date — latest first",
                     font=_font(11), text_color=MUTED).pack(side="left", padx=10)

        self._hist_container = ctk.CTkFrame(hist_card, fg_color="transparent")
        self._hist_container.pack(fill="x", padx=20, pady=(0, 16))

        self._empty_lbl = ctk.CTkLabel(hist_card, text="No attendance records yet",
                                        font=_font(13), text_color=MUTED)

        # Absent students card
        absent_card = self._card(panel)
        absent_card.pack(fill="x", pady=(0, 10))

        absent_hdr = ctk.CTkFrame(absent_card, fg_color="transparent")
        absent_hdr.pack(fill="x", padx=20, pady=(16, 8))
        ctk.CTkLabel(absent_hdr, text="❌  Absent Students",
                     font=_font(14, "bold"), text_color="#DC2626").pack(side="left")
        self._absent_count_lbl = ctk.CTkLabel(absent_hdr, text="(0)",
                                               font=_font(13), text_color=MUTED)
        self._absent_count_lbl.pack(side="left", padx=6)

        self._absent_container = ctk.CTkFrame(absent_card, fg_color="transparent")
        self._absent_container.pack(fill="x", padx=20, pady=(0, 16))
        self._absent_empty_lbl = ctk.CTkLabel(
            self._absent_container,
            text="All registered students are present!",
            font=_font(13), text_color=SUCCESS)

        # Treeview style
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Att.Treeview", background=CARD, foreground="#1A2340",
                         rowheight=32, fieldbackground=CARD, borderwidth=0,
                         font=("Segoe UI", 11))
        style.configure("Att.Treeview.Heading", background="#F0F3FA", foreground=MUTED,
                         font=("Segoe UI", 11, "bold"), relief="flat")
        style.map("Att.Treeview",
                  background=[("selected", "#DBEAFE")],
                  foreground=[("selected", ACCENT)])

    def _open_calendar(self):
        """Open a popup calendar to pick a date."""
        try:
            from tkcalendar import Calendar
        except ImportError:
            messagebox.showerror("Missing Library",
                "tkcalendar not installed.\nRun: pip install tkcalendar")
            return

        popup = ctk.CTkToplevel(self)
        popup.title("Pick a Date")
        popup.geometry("320x320")
        popup.resizable(False, False)
        popup.configure(fg_color=CARD)
        popup.grab_set()

        ctk.CTkLabel(popup, text="Select Date",
                     font=_font(14, "bold"), text_color=ACCENT).pack(pady=(16, 8))

        today = date.today()
        cal = Calendar(popup,
                       selectmode="day",
                       year=today.year, month=today.month, day=today.day,
                       date_pattern="yyyy-mm-dd",
                       background="#1E3A8A", foreground="white",
                       headersbackground="#0F1629", headersforeground="white",
                       selectbackground="#1E3A8A", selectforeground="white",
                       normalbackground="white", normalforeground="#1A2340",
                       weekendbackground="#F0F3FA", weekendforeground="#1A2340",
                       othermonthbackground="#E8EEF8", othermonthforeground=MUTED,
                       font=("Segoe UI", 11),
                       borderwidth=0)
        cal.pack(padx=16, pady=4, fill="both", expand=True)

        def apply():
            chosen = cal.get_date()   # returns "yyyy-mm-dd"
            self._selected_date_filter = chosen
            self._filter_date_lbl.configure(text=chosen)
            popup.destroy()
            self._refresh_records()

        ctk.CTkButton(popup, text="✔  Show This Date",
                      fg_color=DARK_BTN, hover_color="#1A2340",
                      font=_font(13, "bold"), height=40, corner_radius=10,
                      command=apply).pack(fill="x", padx=16, pady=(8, 16))

    def _clear_date_filter(self):
        self._selected_date_filter = None
        self._filter_date_lbl.configure(text="All Dates")
        self._refresh_records()

    def _refresh_records(self):
        f = self._selected_date_filter   # None = all, or 'YYYY-MM-DD'

        # ── Update stat cards ─────────────────────────────────────────────────
        target_date = f if f else date.today().strftime("%Y-%m-%d")
        stats    = get_date_stats(filter_date=target_date) if f else get_date_stats()
        present  = stats.get("present", stats.get("today", 0))
        students = stats.get("students", 0)
        absent   = max(0, students - present)

        self._stat_labels["present"].configure(text=str(present))
        self._stat_labels["absent"].configure(text=str(absent))
        self._stat_labels["students"].configure(text=str(students))
        self._stat_card_labels["present"].configure(
            text=f"Present ({target_date})" if f else "Today Present")
        self._stat_card_labels["absent"].configure(
            text=f"Absent ({target_date})" if f else "Today Absent")

        # ── Clear previous history ─────────────────────────────────────────────
        for w in self._hist_container.winfo_children():
            w.destroy()

        records = get_all_attendance()

        # Apply date filter
        if f:
            records = [r for r in records if r["date"] == f]

        if not records:
            if f:
                self._empty_lbl.configure(text=f"No attendance records for {f}")
            else:
                self._empty_lbl.configure(text="No attendance records yet")
            self._empty_lbl.pack(pady=16)
            return
        self._empty_lbl.pack_forget()

        # Group by date
        from collections import OrderedDict
        grouped = OrderedDict()
        for r in records:
            d = r["date"]
            if d not in grouped:
                grouped[d] = []
            grouped[d].append(r)

        today_str = date.today().strftime("%Y-%m-%d")

        for date_key, day_records in grouped.items():
            date_label = f"📅  {date_key}"
            if date_key == today_str:
                date_label += "  (Today)"

            date_hdr = ctk.CTkFrame(self._hist_container,
                                     fg_color=INPUT_BG, corner_radius=10)
            date_hdr.pack(fill="x", pady=(8, 2))

            hrow = ctk.CTkFrame(date_hdr, fg_color="transparent")
            hrow.pack(fill="x", padx=14, pady=8)
            ctk.CTkLabel(hrow, text=date_label, font=_font(13, "bold"),
                         text_color=ACCENT).pack(side="left")
            ctk.CTkLabel(hrow,
                         text=f"{len(day_records)} student{'s' if len(day_records) != 1 else ''} present",
                         font=_font(12), text_color=SUCCESS).pack(side="right")

            cols = ("#", "Name", "Roll/ID", "Time", "Method", "Status")
            tree = ttk.Treeview(self._hist_container, columns=cols,
                                 show="headings", style="Att.Treeview",
                                 height=len(day_records))
            for col, w in zip(cols, [40, 200, 130, 100, 130, 90]):
                tree.heading(col, text=col)
                tree.column(col, width=w,
                             anchor="center" if col in ("#", "Time", "Status") else "w")
            tree.tag_configure("face",   background="#EFF6FF")
            tree.tag_configure("manual", background="#FEFCE8")

            for i, r in enumerate(day_records, 1):
                tag = "face" if r["method"] == "Face Recognition" else "manual"
                m   = "Face Recog." if r["method"] == "Face Recognition" else "Manual"
                tree.insert("", "end",
                            values=(i, r["name"], r["student_id"],
                                    r["time"], m, "Present"),
                            tags=(tag,))
            tree.pack(fill="x", padx=0, pady=(0, 4))

        # ── Absent students section ────────────────────────────────────────────
        for w in self._absent_container.winfo_children():
            w.destroy()

        absent_date = f if f else date.today().strftime("%Y-%m-%d")
        absent_list = get_absent_students(absent_date)
        self._absent_count_lbl.configure(text=f"({len(absent_list)})")

        if not absent_list:
            ctk.CTkLabel(self._absent_container,
                         text="✓  All registered students are present!",
                         font=_font(13), text_color=SUCCESS).pack(pady=10)
        else:
            # Absent table
            cols_a = ("#", "Name", "Roll/ID", "Department")
            tree_a = ttk.Treeview(self._absent_container, columns=cols_a,
                                   show="headings", style="Att.Treeview",
                                   height=min(len(absent_list), 8))
            for col, w in zip(cols_a, [40, 200, 130, 180]):
                tree_a.heading(col, text=col)
                tree_a.column(col, width=w,
                               anchor="center" if col == "#" else "w")
            tree_a.tag_configure("absent", background="#FEF2F2")

            for i, s in enumerate(absent_list, 1):
                tree_a.insert("", "end",
                              values=(i, s["name"], s["student_id"], s["department"]),
                              tags=("absent",))
            tree_a.pack(fill="x", pady=(0, 4))

    def _export_csv(self):
        path = export_csv_manual()
        messagebox.showinfo("Exported", f"Saved to:\n{os.path.abspath(path)}")

    # ── TAB 4: ANALYTICS DASHBOARD ───────────────────────────────────────────
    def _build_analytics_tab(self):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        self._mpl_canvases = []

        panel = ctk.CTkScrollableFrame(self._content, fg_color=BG)
        self._tab_panels["analytics"] = panel

        ctk.CTkLabel(panel, text="📊  Analytics Dashboard",
                     font=_font(20, "bold"), text_color=ACCENT).pack(anchor="w", pady=(0, 2))
        ctk.CTkLabel(panel, text="Attendance trends, department breakdown & peak hour analysis",
                     font=_font(12), text_color=MUTED, anchor="w").pack(anchor="w", pady=(0, 12))

        # ── Date range filter ─────────────────────────────────────────────────
        filter_card = self._card(panel)
        filter_card.pack(fill="x", pady=(0, 12))

        frow = ctk.CTkFrame(filter_card, fg_color="transparent")
        frow.pack(fill="x", padx=20, pady=12)

        from datetime import datetime, timedelta
        today_dt = date.today()
        default_from = (today_dt - timedelta(days=30)).strftime("%Y-%m-%d")
        default_to = today_dt.strftime("%Y-%m-%d")

        ctk.CTkLabel(frow, text="From:", font=_font(13, "bold"), text_color="#1A2340").pack(side="left")
        self._ana_from = ctk.CTkEntry(frow, width=120, height=34,
                                       fg_color=INPUT_BG, border_color=BORDER, corner_radius=8)
        self._ana_from.pack(side="left", padx=(6, 4))
        self._ana_from.insert(0, default_from)

        ctk.CTkButton(frow, text="📅", width=34, height=34,
                      fg_color="transparent", text_color="#1A2340",
                      border_width=1, border_color=BORDER, hover_color=INPUT_BG,
                      font=_font(14), corner_radius=8,
                      command=lambda: self._pick_ana_date(self._ana_from)).pack(side="left")

        ctk.CTkLabel(frow, text="To:", font=_font(13, "bold"), text_color="#1A2340").pack(side="left", padx=(12, 0))
        self._ana_to = ctk.CTkEntry(frow, width=120, height=34,
                                     fg_color=INPUT_BG, border_color=BORDER, corner_radius=8)
        self._ana_to.pack(side="left", padx=(6, 4))
        self._ana_to.insert(0, default_to)

        ctk.CTkButton(frow, text="📅", width=34, height=34,
                      fg_color="transparent", text_color="#1A2340",
                      border_width=1, border_color=BORDER, hover_color=INPUT_BG,
                      font=_font(14), corner_radius=8,
                      command=lambda: self._pick_ana_date(self._ana_to)).pack(side="left")

        ctk.CTkButton(frow, text="🔄  Refresh", fg_color=DARK_BTN, hover_color="#1A2340",
                      font=_font(12, "bold"), height=34, corner_radius=8, width=110,
                      command=self._refresh_analytics).pack(side="right")

        # ── Summary cards ─────────────────────────────────────────────────────
        summary_card = self._card(panel)
        summary_card.pack(fill="x", pady=(0, 12))

        sr = ctk.CTkFrame(summary_card, fg_color="transparent")
        sr.pack(fill="x", padx=16, pady=14)
        sr.grid_columnconfigure((0, 1, 2, 3), weight=1, uniform="sum")

        self._ana_summary_labels = {}
        for i, (key, icon, label) in enumerate([
            ("students", "👥", "Registered Students"),
            ("avg_pct", "📈", "Average Attendance"),
            ("today", "✅", "Present Today"),
            ("records", "📋", "Total Records"),
        ]):
            cell = ctk.CTkFrame(sr, fg_color=INPUT_BG, corner_radius=10)
            cell.grid(row=0, column=i, padx=4, sticky="ew")
            ctk.CTkLabel(cell, text=icon, font=_font(16)).pack(pady=(10, 0))
            num = ctk.CTkLabel(cell, text="—", font=_font(22, "bold"), text_color="#1A2340")
            num.pack(pady=(2, 0))
            cap = ctk.CTkLabel(cell, text=label, font=_font(10), text_color=MUTED)
            cap.pack(pady=(0, 10))
            self._ana_summary_labels[key] = num

        # ── Daily trend chart ─────────────────────────────────────────────────
        trend_card = self._card(panel)
        trend_card.pack(fill="x", pady=(0, 12))
        ctk.CTkLabel(trend_card, text="📈  Daily Attendance Trend",
                     font=_font(14, "bold"), text_color="#1A2340").pack(anchor="w", padx=20, pady=(14, 4))
        self._ana_trend_lbl = ctk.CTkLabel(trend_card, text="Loading...", font=_font(12), text_color=MUTED)
        self._ana_trend_lbl.pack(anchor="w", padx=20, pady=(0, 4))
        self._ana_trend_frame = ctk.CTkFrame(trend_card, fg_color="transparent")
        self._ana_trend_frame.pack(fill="x", padx=16, pady=(0, 14))

        # ── Bottom row: Dept + Hourly ─────────────────────────────────────────
        bottom = ctk.CTkFrame(panel, fg_color="transparent")
        bottom.pack(fill="x")
        bottom.grid_columnconfigure(0, weight=1)
        bottom.grid_columnconfigure(1, weight=1)

        dept_card = self._card(bottom)
        dept_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6), pady=(0, 12))
        ctk.CTkLabel(dept_card, text="🧑‍🤝‍🧑  Department Distribution",
                     font=_font(14, "bold"), text_color="#1A2340").pack(anchor="w", padx=20, pady=(14, 4))
        self._ana_dept_lbl = ctk.CTkLabel(dept_card, text="Loading...", font=_font(12), text_color=MUTED)
        self._ana_dept_lbl.pack(anchor="w", padx=20, pady=(0, 4))
        self._ana_dept_frame = ctk.CTkFrame(dept_card, fg_color="transparent")
        self._ana_dept_frame.pack(fill="x", padx=16, pady=(0, 14))

        hour_card = self._card(bottom)
        hour_card.grid(row=0, column=1, sticky="nsew", padx=(6, 0), pady=(0, 12))
        ctk.CTkLabel(hour_card, text="⏰  Peak Attendance Hours",
                     font=_font(14, "bold"), text_color="#1A2340").pack(anchor="w", padx=20, pady=(14, 4))
        self._ana_hour_lbl = ctk.CTkLabel(hour_card, text="Loading...", font=_font(12), text_color=MUTED)
        self._ana_hour_lbl.pack(anchor="w", padx=20, pady=(0, 4))
        self._ana_hour_frame = ctk.CTkFrame(hour_card, fg_color="transparent")
        self._ana_hour_frame.pack(fill="x", padx=16, pady=(0, 14))

    def _pick_ana_date(self, entry):
        try:
            from tkcalendar import Calendar
        except ImportError:
            messagebox.showerror("Missing Library",
                "tkcalendar not installed.\nRun: pip install tkcalendar")
            return
        popup = ctk.CTkToplevel(self)
        popup.title("Pick a Date")
        popup.geometry("320x320")
        popup.resizable(False, False)
        popup.configure(fg_color=CARD)
        popup.grab_set()
        ctk.CTkLabel(popup, text="Select Date",
                     font=_font(14, "bold"), text_color=ACCENT).pack(pady=(16, 8))
        today = date.today()
        cal = Calendar(popup, selectmode="day",
                       year=today.year, month=today.month, day=today.day,
                       date_pattern="yyyy-mm-dd",
                       background="#1E3A8A", foreground="white",
                       headersbackground="#0F1629", headersforeground="white",
                       selectbackground="#1E3A8A", selectforeground="white",
                       normalbackground="white", normalforeground="#1A2340",
                       weekendbackground="#F0F3FA", weekendforeground="#1A2340",
                       font=("Segoe UI", 11), borderwidth=0)
        cal.pack(padx=16, pady=4, fill="both", expand=True)
        def apply():
            entry.delete(0, "end"); entry.insert(0, cal.get_date()); popup.destroy()
        ctk.CTkButton(popup, text="✔  Select",
                      fg_color=DARK_BTN, hover_color="#1A2340",
                      font=_font(13, "bold"), height=40, corner_radius=10,
                      command=apply).pack(fill="x", padx=16, pady=(8, 16))

    def _refresh_analytics(self):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.ticker import FuncFormatter

        # Clear old canvases
        for canvas in getattr(self, "_mpl_canvases", []):
            try:
                canvas.get_tk_widget().destroy()
            except Exception:
                pass
        self._mpl_canvases = []

        from_date = self._ana_from.get().strip()
        to_date = self._ana_to.get().strip()
        if not from_date or not to_date:
            messagebox.showwarning("Date Range", "Please set From and To dates.")
            return

        # ── Summary stats ──────────────────────────────────────────────────────
        summary = get_analytics_summary()
        self._ana_summary_labels["students"].configure(text=str(summary["total_students"]))
        self._ana_summary_labels["avg_pct"].configure(text=f"{summary['avg_pct']}%")
        self._ana_summary_labels["today"].configure(text=str(summary["today_present"]))
        self._ana_summary_labels["records"].configure(text=str(summary["total_records"]))

        # ── Daily trend chart ──────────────────────────────────────────────────
        trend_data = get_daily_stats_range(from_date, to_date)
        for w in self._ana_trend_frame.winfo_children():
            w.destroy()

        if not trend_data or all(d["total"] == 0 for d in trend_data):
            self._ana_trend_lbl.configure(text="No data available for this range.", text_color=MUTED)
        else:
            self._ana_trend_lbl.configure(text=f"{len(trend_data)} days shown", text_color=MUTED)
            fig = Figure(figsize=(9, 2.8), dpi=100, facecolor=CARD)
            fig.subplots_adjust(left=0.05, right=0.98, top=0.92, bottom=0.22)
            ax = fig.add_subplot(111)
            dates = [d["date"][5:] for d in trend_data]
            pcts = [d["pct"] for d in trend_data]
            ax.fill_between(range(len(dates)), pcts, alpha=0.15, color="#1E3A8A")
            ax.plot(range(len(dates)), pcts, color="#1E3A8A", linewidth=2, marker="o", markersize=4)
            ax.set_xticks(range(0, len(dates), max(1, len(dates) // 8)))
            ax.set_xticklabels([dates[i] for i in range(0, len(dates), max(1, len(dates) // 8))],
                               fontsize=8, color=MUTED)
            ax.set_ylabel("Attendance %", fontsize=9, color=MUTED)
            ax.set_ylim(0, 105)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}%"))
            ax.tick_params(axis="y", labelsize=8, colors=MUTED)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.grid(axis="y", alpha=0.3, color="#DDE3EE")
            ax.set_facecolor(CARD)
            fig.patch.set_facecolor(CARD)
            canvas = FigureCanvasTkAgg(fig, master=self._ana_trend_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="x")
            self._mpl_canvases.append(canvas)

        # ── Department pie chart ───────────────────────────────────────────────
        dept_data = get_department_stats()
        for w in self._ana_dept_frame.winfo_children():
            w.destroy()

        if not dept_data or all(d["registered"] == 0 for d in dept_data):
            self._ana_dept_lbl.configure(text="No departments found.", text_color=MUTED)
        else:
            self._ana_dept_lbl.configure(text="Today's attendance by department", text_color=MUTED)
            fig = Figure(figsize=(4.2, 2.8), dpi=100, facecolor=CARD)
            fig.subplots_adjust(left=0.02, right=0.6, top=0.92, bottom=0.05)
            ax = fig.add_subplot(111)
            labels = [d["department"] for d in dept_data]
            sizes = [d["present"] for d in dept_data]
            colors_cycle = ["#1E3A8A", "#2563EB", "#3B82F6", "#60A5FA", "#93C5FD", "#BFDBFE"]
            wedges, texts, autotexts = ax.pie(
                sizes, labels=None, autopct="%1.0f%%",
                colors=colors_cycle[:len(sizes)],
                startangle=90, pctdistance=0.75,
                textprops={"fontsize": 8, "color": "#1A2340"})
            for at in autotexts:
                at.set_fontsize(8)
                at.set_color("white")
                at.set_fontweight("bold")
            legend_labels = [f"{l}  ({s})" for l, s in zip(labels, sizes) if s > 0]
            if legend_labels:
                ax.legend(wedges[:len(legend_labels)], legend_labels,
                          loc="center left", bbox_to_anchor=(1, 0.5),
                          fontsize=8, frameon=False)
            fig.patch.set_facecolor(CARD)
            canvas = FigureCanvasTkAgg(fig, master=self._ana_dept_frame)
            canvas.draw()
            canvas.get_tk_widget().pack()
            self._mpl_canvases.append(canvas)

        # ── Hourly bar chart ───────────────────────────────────────────────────
        hour_data = get_hourly_stats()
        for w in self._ana_hour_frame.winfo_children():
            w.destroy()

        if not hour_data:
            self._ana_hour_lbl.configure(text="No attendance data for today.", text_color=MUTED)
        else:
            self._ana_hour_lbl.configure(text="Today's attendance by hour", text_color=MUTED)
            fig = Figure(figsize=(4.2, 2.8), dpi=100, facecolor=CARD)
            fig.subplots_adjust(left=0.12, right=0.97, top=0.92, bottom=0.15)
            ax = fig.add_subplot(111)
            hours = [f"{h['hour']:02d}:00" for h in hour_data]
            counts = [h["count"] for h in hour_data]
            bars = ax.bar(range(len(hours)), counts, color="#3B82F6", width=0.6, edgecolor="white", linewidth=0.5)
            ax.set_xticks(range(len(hours)))
            ax.set_xticklabels(hours, fontsize=7, rotation=30, color=MUTED)
            ax.tick_params(axis="y", labelsize=8, colors=MUTED)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.grid(axis="y", alpha=0.3, color="#DDE3EE")
            ax.set_facecolor(CARD)
            fig.patch.set_facecolor(CARD)
            canvas = FigureCanvasTkAgg(fig, master=self._ana_hour_frame)
            canvas.draw()
            canvas.get_tk_widget().pack()
            self._mpl_canvases.append(canvas)
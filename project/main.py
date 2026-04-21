import os
import datetime
import json
import pickle
import re
import sys
import uuid

import cv2
import face_recognition
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QFont, QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

import util
from test import test


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Face Attendance - PyQt")
        self.resize(1320, 760)

        self.db_dir = "./db"
        self.settings_path = "./settings.json"
        self.classes_path = "./classes.json"
        self.attendance_dir = "./attendance"

        os.makedirs(self.db_dir, exist_ok=True)
        os.makedirs(self.attendance_dir, exist_ok=True)

        self.settings = self._load_settings()
        self.classes = self._load_classes()
        self.current_class_id = self.classes[0]["id"] if self.classes else None
        self.current_frame = None

        self._build_ui()
        self._refresh_class_selector()
        self._init_camera()

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(12)

        left = QVBoxLayout()
        title = QLabel("Face Attendance System")
        title.setFont(QFont("Segoe UI", 20, QFont.Bold))
        subtitle = QLabel("Class-based attendance with face recognition")
        subtitle.setStyleSheet("color: #4b5563;")
        self.video_label = QLabel("Starting camera...")
        self.video_label.setMinimumSize(900, 640)
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background: #111827; color: #d1d5db; border-radius: 8px;")
        left.addWidget(title)
        left.addWidget(subtitle)
        left.addWidget(self.video_label, 1)
        outer.addLayout(left, 3)

        right_box = QWidget()
        right_box.setStyleSheet("background: white; border: 1px solid #d1d5db; border-radius: 10px;")
        right = QVBoxLayout(right_box)
        right.setContentsMargins(14, 14, 14, 14)
        right.setSpacing(10)

        header = QLabel("Quick Actions")
        header.setFont(QFont("Segoe UI", 14, QFont.Bold))
        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet("color: #2563eb;")

        self.class_combo = QComboBox()
        self.class_combo.currentIndexChanged.connect(self._on_class_selected)

        mark_present_btn = QPushButton("Mark Present")
        mark_absent_btn = QPushButton("Mark Absent")
        register_btn = QPushButton("Register New User")
        dashboard_btn = QPushButton("Class Dashboard")
        attendance_btn = QPushButton("Class Attendance")
        export_btn = QPushButton("Export Attendance")
        finalize_btn = QPushButton("Finalize Session")
        manage_classes_btn = QPushButton("Manage Classes")
        manage_users_btn = QPushButton("Manage Users")
        settings_btn = QPushButton("Settings")

        mark_present_btn.clicked.connect(self.mark_present)
        mark_absent_btn.clicked.connect(self.mark_absent)
        register_btn.clicked.connect(self.register_new_user)
        dashboard_btn.clicked.connect(self.open_dashboard)
        attendance_btn.clicked.connect(self.open_logs_viewer)
        export_btn.clicked.connect(self.export_logs)
        finalize_btn.clicked.connect(self.finalize_current_session)
        manage_classes_btn.clicked.connect(self.open_class_manager)
        manage_users_btn.clicked.connect(self.open_user_manager)
        settings_btn.clicked.connect(self.open_settings_window)

        mark_present_btn.setStyleSheet("background:#16a34a;color:white;padding:10px;border-radius:6px;")
        mark_absent_btn.setStyleSheet("background:#dc2626;color:white;padding:10px;border-radius:6px;")

        for btn in [register_btn, dashboard_btn, attendance_btn, export_btn, finalize_btn, manage_classes_btn, manage_users_btn, settings_btn]:
            btn.setStyleSheet("padding:9px;")

        right.addWidget(header)
        right.addWidget(self.status_label)
        right.addWidget(QLabel("Active Class"))
        right.addWidget(self.class_combo)
        right.addWidget(mark_present_btn)
        right.addWidget(mark_absent_btn)
        right.addWidget(register_btn)
        right.addWidget(dashboard_btn)
        right.addWidget(attendance_btn)
        right.addWidget(export_btn)
        right.addWidget(finalize_btn)
        right.addWidget(manage_classes_btn)
        right.addWidget(manage_users_btn)
        right.addWidget(settings_btn)
        right.addStretch(1)
        outer.addWidget(right_box, 1)

    def _init_camera(self):
        self.cap = cv2.VideoCapture(int(self.settings.get("camera_index", 0)))
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._update_frame)
        self.timer.start(30)

    def _update_frame(self):
        if not hasattr(self, "cap"):
            return
        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.video_label.setText("Camera frame unavailable")
            return
        self.current_frame = frame
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(img).scaled(
            self.video_label.width(), self.video_label.height(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.video_label.setPixmap(pix)

    def _load_settings(self):
        defaults = {"camera_index": 0}
        if not os.path.exists(self.settings_path):
            return defaults
        try:
            with open(self.settings_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            defaults.update(data)
        except (OSError, json.JSONDecodeError):
            pass
        return defaults

    def _save_settings(self):
        with open(self.settings_path, "w", encoding="utf-8") as f:
            json.dump(self.settings, f, indent=2)

    def _load_classes(self):
        if not os.path.exists(self.classes_path):
            return []
        try:
            with open(self.classes_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data.get("classes", [])
        except (OSError, json.JSONDecodeError):
            return []

    def _save_classes(self):
        with open(self.classes_path, "w", encoding="utf-8") as f:
            json.dump({"classes": self.classes}, f, indent=2)

    def _refresh_class_selector(self):
        self.class_combo.blockSignals(True)
        self.class_combo.clear()
        for c in self.classes:
            self.class_combo.addItem(f'{c["name"]} ({c["date"]})', c["id"])
        if self.current_class_id:
            idx = self.class_combo.findData(self.current_class_id)
            if idx >= 0:
                self.class_combo.setCurrentIndex(idx)
        self.class_combo.blockSignals(False)
        self._set_status(self._current_class_label())

    def _on_class_selected(self, idx):
        if idx < 0:
            return
        class_id = self.class_combo.itemData(idx)
        self.current_class_id = class_id
        self._set_status(self._current_class_label())

    def _get_current_class(self):
        for c in self.classes:
            if c["id"] == self.current_class_id:
                return c
        return None

    def _parse_hhmm(self, value, fallback):
        if not isinstance(value, str):
            return fallback
        try:
            hour, minute = value.split(":", 1)
            return datetime.time(int(hour), int(minute))
        except (ValueError, TypeError):
            return fallback

    def _is_session_locked(self):
        class_item = self._get_current_class()
        if not class_item:
            return True
        if class_item.get("finalized", False):
            return True

        now = datetime.datetime.now()
        class_date_text = class_item.get("date", now.date().isoformat())
        try:
            class_date = datetime.date.fromisoformat(class_date_text)
        except ValueError:
            class_date = now.date()
        start_time = self._parse_hhmm(class_item.get("start_time", "00:00"), datetime.time(0, 0))
        end_time = self._parse_hhmm(class_item.get("end_time", "23:59"), datetime.time(23, 59))

        session_start = datetime.datetime.combine(class_date, start_time)
        session_end = datetime.datetime.combine(class_date, end_time)
        if session_end < session_start:
            session_end = session_end + datetime.timedelta(days=1)

        # Lock only after end; before start users may prepare.
        return now > session_end

    def _ensure_session_open(self):
        if not self._ensure_active_class():
            return False
        if self._is_session_locked():
            QMessageBox.warning(
                self,
                "Session locked",
                "This class session is closed/finalized. Attendance is locked.",
            )
            return False
        return True

    def _current_class_label(self):
        c = self._get_current_class()
        if not c:
            return "No class selected"
        start_time = c.get("start_time", "00:00")
        end_time = c.get("end_time", "23:59")
        locked = " [Locked]" if self._is_session_locked() else ""
        return f'Active: {c["name"]} ({c["date"]} {start_time}-{end_time}){locked}'

    def _class_attendance_path(self, class_id):
        return os.path.join(self.attendance_dir, f"{class_id}.csv")

    def _read_logs(self):
        rows = []
        if not self.current_class_id:
            return rows
        path = self._class_attendance_path(self.current_class_id)
        if not os.path.exists(path):
            return rows
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                name, ts, status = line.split(",", 2)
                try:
                    dt = datetime.datetime.fromisoformat(ts)
                except ValueError:
                    continue
                rows.append((name, dt, status))
        return rows

    def _write_logs(self, rows):
        if not self.current_class_id:
            return
        path = self._class_attendance_path(self.current_class_id)
        with open(path, "w", encoding="utf-8") as f:
            for name, dt, status in rows:
                f.write(f"{name},{dt.isoformat()},{status}\n")

    def _sanitize_username(self, name):
        name = name.strip()
        return name if re.fullmatch(r"[A-Za-z0-9_]+", name) else None

    def _set_status(self, text):
        self.status_label.setText(text)

    def _ensure_active_class(self):
        if self.current_class_id:
            return True
        QMessageBox.warning(self, "Select class", "Please create/select a class first.")
        return False

    def _record_status(self, name, status):
        logs = self._read_logs()
        existing = None
        for i, (n, _dt, s) in enumerate(logs):
            if n == name:
                existing = (i, s)
                break
        if existing and existing[1] == status:
            QMessageBox.information(self, "Already marked", f'{name} is already "{status}".')
            return False

        now = datetime.datetime.now()
        if existing:
            logs[existing[0]] = (name, now, status)
        else:
            logs.append((name, now, status))
        logs.sort(key=lambda r: r[1], reverse=True)
        self._write_logs(logs)
        c = self._get_current_class()
        if c:
            self._set_status(f'{c["name"]}: {name} -> {status}')
        return True

    def mark_present(self):
        if not self._ensure_session_open():
            return
        if self.current_frame is None:
            QMessageBox.warning(self, "Camera", "No frame available from camera.")
            return

        spoof = test(image=self.current_frame, model_dir=None, device_id=0)
        if spoof != 1:
            QMessageBox.warning(self, "Access Denied", "Spoof detected.")
            return

        name = util.recognize(self.current_frame, self.db_dir)
        if name in ["unknown_person", "no_persons_found"]:
            QMessageBox.warning(self, "Unknown user", "Face not recognized.")
            return

        if self._record_status(name, "present"):
            QMessageBox.information(self, "Marked", f"{name} marked present.")

    def mark_absent(self):
        if not self._ensure_session_open():
            return
        users = [f[:-7] for f in sorted(os.listdir(self.db_dir)) if f.endswith(".pickle")]
        if not users:
            QMessageBox.warning(self, "No users", "No registered users found.")
            return
        name, ok = QInputDialog.getItem(self, "Mark Absent", "Select user:", users, 0, False)
        if not ok:
            return
        if self._record_status(name, "absent"):
            QMessageBox.information(self, "Marked", f"{name} marked absent.")

    def register_new_user(self):
        if self.current_frame is None:
            QMessageBox.warning(self, "Camera", "No frame available from camera.")
            return

        name, ok = QInputDialog.getText(self, "Register User", "Username (letters/numbers/_):")
        if not ok:
            return
        name = self._sanitize_username(name)
        if not name:
            QMessageBox.warning(self, "Invalid", "Use only letters, numbers, and underscore.")
            return

        user_file = os.path.join(self.db_dir, f"{name}.pickle")
        if os.path.exists(user_file):
            QMessageBox.warning(self, "Exists", f'User "{name}" already exists.')
            return

        encodings = face_recognition.face_encodings(self.current_frame)
        if len(encodings) == 0:
            QMessageBox.warning(self, "No face", "No face detected.")
            return
        if len(encodings) > 1:
            QMessageBox.warning(self, "Multiple faces", "Only one face should be visible.")
            return

        with open(user_file, "wb") as f:
            pickle.dump(encodings[0], f)
        QMessageBox.information(self, "Registered", f"{name} registered successfully.")

    def _collect_session_summary(self):
        class_item = self._get_current_class()
        if not class_item:
            return None
        logs = self._read_logs()
        present_names = {name for name, _dt, status in logs if status == "present"}
        absent_names = {name for name, _dt, status in logs if status == "absent"}
        users = [f[:-7] for f in sorted(os.listdir(self.db_dir)) if f.endswith(".pickle")]

        # Auto-mark absentees: anyone registered and not present.
        auto_absent = [u for u in users if u not in present_names and u not in absent_names]
        for name in auto_absent:
            logs.append((name, datetime.datetime.now(), "absent"))
        logs.sort(key=lambda r: r[1], reverse=True)
        self._write_logs(logs)

        final_present = sorted({name for name, _dt, status in logs if status == "present"})
        final_absent = sorted({name for name, _dt, status in logs if status == "absent"})

        summary = {
            "class_id": class_item["id"],
            "class_name": class_item["name"],
            "date": class_item.get("date"),
            "start_time": class_item.get("start_time", "00:00"),
            "end_time": class_item.get("end_time", "23:59"),
            "finalized_at": datetime.datetime.now().isoformat(),
            "present_count": len(final_present),
            "absent_count": len(final_absent),
            "auto_marked_absent_count": len(auto_absent),
            "present_students": final_present,
            "absent_students": final_absent,
        }
        summary_path = os.path.join(self.attendance_dir, f'{class_item["id"]}_summary.json')
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        return summary, summary_path

    def finalize_current_session(self):
        if not self._ensure_active_class():
            return
        class_item = self._get_current_class()
        if class_item.get("finalized", False):
            QMessageBox.information(self, "Already finalized", "This class session is already finalized.")
            return

        summary_data = self._collect_session_summary()
        if summary_data is None:
            return
        summary, summary_path = summary_data
        class_item["finalized"] = True
        self._save_classes()
        self._refresh_class_selector()
        QMessageBox.information(
            self,
            "Session finalized",
            (
                f'Class: {summary["class_name"]}\n'
                f'Present: {summary["present_count"]}\n'
                f'Absent: {summary["absent_count"]}\n'
                f'Auto-marked absent: {summary["auto_marked_absent_count"]}\n\n'
                f"Summary saved to:\n{summary_path}"
            ),
        )

    def open_dashboard(self):
        if not self._ensure_active_class():
            return
        logs = self._read_logs()
        c = self._get_current_class()
        present = sum(1 for _, _, s in logs if s == "present")
        absent = sum(1 for _, _, s in logs if s == "absent")
        text = (
            f'Class: {c["name"]}\nDate: {c["date"]}\n'
            f'Start-End: {c.get("start_time", "00:00")} - {c.get("end_time", "23:59")}\n'
            f'Finalized: {"Yes" if c.get("finalized", False) else "No"}\n'
            f"Total records: {len(logs)}\nPresent: {present}\nAbsent: {absent}"
        )
        QMessageBox.information(self, "Class Dashboard", text)

    def open_logs_viewer(self):
        if not self._ensure_active_class():
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Class Attendance")
        dialog.resize(760, 500)
        layout = QVBoxLayout(dialog)

        table = QTableWidget()
        rows = self._read_logs()
        table.setRowCount(len(rows))
        table.setColumnCount(3)
        table.setHorizontalHeaderLabels(["Name", "Timestamp", "Status"])
        for i, (name, dt, status) in enumerate(rows):
            table.setItem(i, 0, QTableWidgetItem(name))
            table.setItem(i, 1, QTableWidgetItem(dt.isoformat(sep=" ", timespec="seconds")))
            table.setItem(i, 2, QTableWidgetItem(status))
        table.resizeColumnsToContents()
        layout.addWidget(table)
        dialog.exec_()

    def export_logs(self):
        if not self._ensure_active_class():
            return
        rows = self._read_logs()
        if not rows:
            QMessageBox.information(self, "No data", "No attendance to export.")
            return
        c = self._get_current_class()
        default_name = f'{c["name"]}_{c["date"]}.csv'
        path, _ = QFileDialog.getSaveFileName(self, "Export Attendance", default_name, "CSV Files (*.csv)")
        if not path:
            return
        with open(path, "w", encoding="utf-8") as f:
            f.write("name,timestamp,status\n")
            for name, dt, status in rows:
                f.write(f"{name},{dt.isoformat()},{status}\n")
        QMessageBox.information(self, "Exported", f"Saved to:\n{path}")

    def open_class_manager(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Manage Classes")
        dialog.resize(620, 420)
        layout = QHBoxLayout(dialog)

        list_widget = QListWidget()
        layout.addWidget(list_widget, 2)

        right = QVBoxLayout()
        form = QFormLayout()
        name_edit = QLineEdit()
        date_edit = QLineEdit(datetime.date.today().isoformat())
        start_time_edit = QLineEdit("09:00")
        end_time_edit = QLineEdit("10:00")
        form.addRow("Class name", name_edit)
        form.addRow("Date (YYYY-MM-DD)", date_edit)
        form.addRow("Start (HH:MM)", start_time_edit)
        form.addRow("End (HH:MM)", end_time_edit)
        right.addLayout(form)

        def refresh_list():
            list_widget.clear()
            for c in self.classes:
                text = f'{c["name"]} - {c["date"]} {c.get("start_time", "00:00")}-{c.get("end_time", "23:59")}'
                if c["id"] == self.current_class_id:
                    text += " [Active]"
                if c.get("finalized", False):
                    text += " [Finalized]"
                item = QListWidgetItem(text)
                item.setData(Qt.UserRole, c["id"])
                list_widget.addItem(item)

        def create_class():
            name = name_edit.text().strip()
            date_text = date_edit.text().strip()
            start_text = start_time_edit.text().strip()
            end_text = end_time_edit.text().strip()
            if not name:
                QMessageBox.warning(dialog, "Invalid", "Class name is required.")
                return
            try:
                datetime.date.fromisoformat(date_text)
            except ValueError:
                QMessageBox.warning(dialog, "Invalid", "Date must be YYYY-MM-DD.")
                return
            try:
                self._parse_hhmm(start_text, None)
                self._parse_hhmm(end_text, None)
                if self._parse_hhmm(start_text, None) is None or self._parse_hhmm(end_text, None) is None:
                    raise ValueError
            except ValueError:
                QMessageBox.warning(dialog, "Invalid", "Start/End time must be HH:MM.")
                return
            class_item = {
                "id": str(uuid.uuid4())[:8],
                "name": name,
                "date": date_text,
                "start_time": start_text,
                "end_time": end_text,
                "finalized": False,
                "created_at": datetime.datetime.now().isoformat(),
            }
            self.classes.append(class_item)
            self.current_class_id = class_item["id"]
            self._save_classes()
            self._refresh_class_selector()
            refresh_list()

        def set_active():
            item = list_widget.currentItem()
            if not item:
                return
            self.current_class_id = item.data(Qt.UserRole)
            self._refresh_class_selector()
            refresh_list()

        def delete_class():
            item = list_widget.currentItem()
            if not item:
                return
            class_id = item.data(Qt.UserRole)
            self.classes = [c for c in self.classes if c["id"] != class_id]
            if self.current_class_id == class_id:
                self.current_class_id = self.classes[0]["id"] if self.classes else None
            path = self._class_attendance_path(class_id)
            if os.path.exists(path):
                os.remove(path)
            self._save_classes()
            self._refresh_class_selector()
            refresh_list()

        create_btn = QPushButton("Create Class")
        active_btn = QPushButton("Set Active")
        delete_btn = QPushButton("Delete Class")
        create_btn.clicked.connect(create_class)
        active_btn.clicked.connect(set_active)
        delete_btn.clicked.connect(delete_class)

        right.addWidget(create_btn)
        right.addWidget(active_btn)
        right.addWidget(delete_btn)
        right.addStretch(1)
        layout.addLayout(right, 1)
        refresh_list()
        dialog.exec_()

    def open_user_manager(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Manage Users")
        dialog.resize(420, 420)
        layout = QVBoxLayout(dialog)
        list_widget = QListWidget()
        layout.addWidget(list_widget)

        def refresh_users():
            list_widget.clear()
            for file_name in sorted(os.listdir(self.db_dir)):
                if file_name.endswith(".pickle"):
                    list_widget.addItem(file_name[:-7])

        def delete_selected():
            item = list_widget.currentItem()
            if not item:
                return
            user = item.text()
            path = os.path.join(self.db_dir, f"{user}.pickle")
            if os.path.exists(path):
                os.remove(path)
            refresh_users()

        delete_btn = QPushButton("Delete Selected User")
        delete_btn.clicked.connect(delete_selected)
        layout.addWidget(delete_btn)
        refresh_users()
        dialog.exec_()

    def open_settings_window(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Settings")
        dialog.resize(300, 160)
        layout = QFormLayout(dialog)
        camera_edit = QLineEdit(str(self.settings.get("camera_index", 0)))
        layout.addRow("Camera index", camera_edit)

        def save():
            try:
                cam = int(camera_edit.text().strip())
            except ValueError:
                QMessageBox.warning(dialog, "Invalid", "Camera index must be an integer.")
                return
            self.settings["camera_index"] = cam
            self._save_settings()
            if hasattr(self, "cap"):
                self.cap.release()
            self._init_camera()
            dialog.accept()

        save_btn = QPushButton("Save")
        save_btn.clicked.connect(save)
        layout.addRow(save_btn)
        dialog.exec_()

    def closeEvent(self, event):
        if hasattr(self, "timer"):
            self.timer.stop()
        if hasattr(self, "cap"):
            self.cap.release()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

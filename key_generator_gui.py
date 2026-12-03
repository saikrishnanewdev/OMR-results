"""
OMR Evaluation System - Standalone License Key Generator GUI
=============================================================
Developer tool (keep private; do not distribute to clients).
Generates machine-locked activation keys for:
  - 1 Month (30 days)
  - 3 Months (90 days)
  - 6 Months (180 days)
  - 1 Year (365 days)
  - Lifetime (Perpetual)
  - Custom Days
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path
from PySide6.QtWidgets import (
    QApplication, QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QLineEdit, QComboBox, QSpinBox, QPushButton, QFrame
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QIcon

from app.security.license_manager import generate_license_key, get_machine_id


class KeyGeneratorDialog(QDialog):
    """Standalone dark-themed developer key generator UI."""

    DURATIONS = [
        ("1 Month (30 Days)", 30),
        ("3 Months (90 Days)", 90),
        ("6 Months (180 Days)", 180),
        ("1 Year (365 Days)", 365),
        ("Lifetime (Perpetual)", None),
        ("Custom Days...", -1),
    ]

    def __init__(self):
        super().__init__()
        self.setWindowTitle("OMR Evaluation System - License Key Generator")
        self.setFixedSize(520, 410)
        icon_path = Path(__file__).parent / "resources" / "app_icon.ico"
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))
        self._setup_ui()

    def _setup_ui(self):
        self.setStyleSheet("""
            QDialog { background-color: #161B22; color: #C9D1D9; }
            QLabel { color: #C9D1D9; font-size: 12px; }
            QLineEdit, QComboBox, QSpinBox {
                background-color: #0D1117; color: #E6EDF3;
                border: 1px solid #30363D; border-radius: 5px; padding: 7px 10px;
                font-size: 12px;
            }
            QComboBox QAbstractItemView {
                background-color: #0D1117;
                color: #E6EDF3;
                selection-background-color: #1F6FEB;
                selection-color: #FFFFFF;
                border: 1px solid #30363D;
                outline: 0;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(12)

        hdr = QFrame()
        hdr.setStyleSheet("background-color: #21262D; border-radius: 6px; padding: 6px;")
        hb = QHBoxLayout(hdr)
        lbl_h = QLabel("OMR LICENSE KEY GENERATOR (DEVELOPER TOOL)")
        lbl_h.setFont(QFont("Segoe UI", 11, QFont.Bold))
        lbl_h.setStyleSheet("color: #58A6FF;")
        hb.addWidget(lbl_h)
        layout.addWidget(hdr)

        layout.addWidget(QLabel("Client Machine ID (e.g. OMR-XXXX-XXXX-XXXX):"))
        mid_row = QHBoxLayout()
        self.txt_mid = QLineEdit()
        self.txt_mid.setFont(QFont("Consolas", 11, QFont.Bold))
        self.txt_mid.setPlaceholderText("OMR-XXXX-XXXX-XXXX")
        self.txt_mid.textChanged.connect(self._on_mid_changed)
        mid_row.addWidget(self.txt_mid, stretch=1)

        btn_local = QPushButton("Use This PC")
        btn_local.setStyleSheet("background-color: #21262D; color: #C9D1D9; border: 1px solid #30363D; border-radius: 5px; padding: 7px 12px;")
        btn_local.clicked.connect(lambda: self.txt_mid.setText(get_machine_id()))
        mid_row.addWidget(btn_local)
        layout.addLayout(mid_row)

        layout.addWidget(QLabel("License Validity Duration:"))
        dur_row = QHBoxLayout()
        self.cmb_dur = QComboBox()
        for label, _ in self.DURATIONS:
            self.cmb_dur.addItem(label)
        self.cmb_dur.currentIndexChanged.connect(self._on_dur_changed)
        dur_row.addWidget(self.cmb_dur, stretch=1)

        self.spn_days = QSpinBox()
        self.spn_days.setRange(1, 3650)
        self.spn_days.setValue(30)
        self.spn_days.setSuffix(" days")
        self.spn_days.setVisible(False)
        dur_row.addWidget(self.spn_days)
        layout.addLayout(dur_row)

        self.btn_gen = QPushButton("Generate License Key")
        self.btn_gen.setStyleSheet(
            "background-color: #238636; color: #FFFFFF; border-radius: 5px; "
            "padding: 10px; font-weight: bold; font-size: 13px;"
        )
        self.btn_gen.clicked.connect(self._generate)
        layout.addWidget(self.btn_gen)

        layout.addWidget(QLabel("Generated License Key (Send to Client):"))
        out_row = QHBoxLayout()
        self.txt_out = QLineEdit()
        self.txt_out.setReadOnly(True)
        self.txt_out.setFont(QFont("Consolas", 12, QFont.Bold))
        self.txt_out.setStyleSheet(
            "background-color: #0D1117; color: #3FB950; border: 1px solid #30363D; "
            "border-radius: 5px; padding: 8px 10px;"
        )
        out_row.addWidget(self.txt_out, stretch=1)

        self.btn_copy = QPushButton("Copy Key")
        self.btn_copy.setStyleSheet("background-color: #21262D; color: #C9D1D9; border: 1px solid #30363D; border-radius: 5px; padding: 8px 14px; font-weight: bold;")
        self.btn_copy.clicked.connect(self._copy_key)
        out_row.addWidget(self.btn_copy)
        layout.addLayout(out_row)

        self.lbl_info = QLabel("")
        self.lbl_info.setWordWrap(True)
        self.lbl_info.setStyleSheet("color: #8B949E; font-size: 11px;")
        layout.addWidget(self.lbl_info)
        layout.addStretch()

    def _on_mid_changed(self, text: str):
        upper = text.upper()
        if text != upper:
            pos = self.txt_mid.cursorPosition()
            self.txt_mid.setText(upper)
            self.txt_mid.setCursorPosition(pos)

    def _on_dur_changed(self, idx: int):
        _, days = self.DURATIONS[idx]
        self.spn_days.setVisible(days == -1)

    def _generate(self):
        mid = self.txt_mid.text().strip().upper()
        if not mid:
            self.lbl_info.setText("Please enter a valid Client Machine ID.")
            self.lbl_info.setStyleSheet("color: #F85149; font-size: 11px;")
            return

        label, days = self.DURATIONS[self.cmb_dur.currentIndex()]
        if days == -1:
            days = self.spn_days.value()
            label = f"{days} Days"

        key = generate_license_key(mid, days=days)
        self.txt_out.setText(key)
        self.btn_copy.setText("Copy Key")
        if days is None:
            self.lbl_info.setText(f"Lifetime key generated for {mid} (never expires).")
        else:
            exp_date = (datetime.now() + timedelta(days=days)).strftime("%Y-%m-%d")
            self.lbl_info.setText(f"{label} key generated for {mid} (expires end of {exp_date}).")
        self.lbl_info.setStyleSheet("color: #3FB950; font-size: 11px;")

    def _copy_key(self):
        k = self.txt_out.text().strip()
        if k:
            QApplication.clipboard().setText(k)
            self.btn_copy.setText("Copied!")


def main():
    app = QApplication(sys.argv)
    dlg = KeyGeneratorDialog()
    dlg.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

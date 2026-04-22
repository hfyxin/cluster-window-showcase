"""
Clustering Showcase — entry point.

Run with:
    python main.py
"""
import sys

from PyQt6.QtWidgets import QApplication

from ui.main_window import MainWindow


def main() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("Clustering Showcase")
    app.setApplicationDisplayName("Clustering Showcase")

    window = MainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()

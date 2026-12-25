"""Native library browser. Scanning and inference run off the GUI thread."""

import shutil
import sqlite3
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from PIL import Image
from PySide6.QtCore import (
    QDate,
    QEventLoop,
    QLocale,
    QLockFile,
    QRectF,
    QSettings,
    QSize,
    QStandardPaths,
    Qt,
    QThread,
    QUrl,
    Signal,
)
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressDialog,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from facearchive.duplicates import find_duplicates
from facearchive.export import export_person, preview_person
from facearchive.library import Library
from facearchive.scanner import open_scaled, scan
from facearchive.similarity import scan_similarity, similar_photos

PAGE_SIZE = 160
SCAN_ISSUE_LIMIT = 100
ID_ROLE = Qt.ItemDataRole.UserRole


BUNDLED_MODELS = Path(__file__).resolve().parent / "models"


class ScanThread(QThread):
    update = Signal(int, int, int)
    duplicate_update = Signal(int)
    similarity_update = Signal(int)
    result = Signal(str, object, int)

    def __init__(self, library, recognize, parent, *, duplicates=False, similarity=False):
        super().__init__(parent)
        self.library = library
        self.recognize = recognize
        self.duplicates = duplicates
        self.similarity = similarity
        self.cancelled = Event()

    def run(self):
        issues = []
        issue_count = 0

        def report_issue(stage, path, error):
            nonlocal issue_count
            issue_count += 1
            if len(issues) < SCAN_ISSUE_LIMIT:
                location = f" · {path}" if path else ""
                issues.append(f"{stage}{location}\n{error}")

        try:
            engine = None
            if self.recognize:
                models = self.library.directory / "models"
                models = BUNDLED_MODELS if BUNDLED_MODELS.is_dir() else models
                try:
                    from facearchive.recognition import Recognition

                    engine = Recognition(models)
                except (ImportError, OSError, ValueError) as error:
                    report_issue("Face recognition unavailable", models, error)
            visited, indexed, errors = scan(
                self.library,
                self.cancelled.is_set,
                self.update.emit,
                engine,
                report_issue=report_issue,
            )
            hashed = None
            if self.duplicates and not self.cancelled.is_set():
                before = issue_count
                self.duplicate_update.emit(0)
                hashed = find_duplicates(
                    self.library, self.cancelled.is_set, self.duplicate_update.emit, report_issue
                )
                errors += issue_count - before
            similar = None
            if self.similarity and not self.cancelled.is_set():
                before = issue_count
                self.similarity_update.emit(0)
                similar = scan_similarity(
                    self.library, self.cancelled.is_set, self.similarity_update.emit, report_issue
                )
                errors += issue_count - before
            status = "Stopped" if self.cancelled.is_set() else "Scan finished"
            message = f"{status} · {visited} visited · {indexed} updated · {errors} file errors"
            if hashed is not None:
                message += f" · {hashed} files hashed"
            if similar is not None:
                message += f" · {similar} visual hashes updated"
            if self.recognize and engine is None:
                message += " · Face recognition unavailable"
        except Exception as error:
            message = "Scan failed"
            report_issue("Scan stopped unexpectedly", None, error)
        self.result.emit(message, issues, issue_count)


class SimilarityThread(QThread):
    def __init__(self, library, photo, parent):
        super().__init__(parent)
        self.library = library
        self.photo = photo
        self.cancelled = Event()
        self.matches = None
        self.error = None

    def run(self):
        try:
            self.matches = similar_photos(self.library, self.photo, self.cancelled.is_set)
        except (sqlite3.Error, ValueError) as error:
            self.error = str(error)


class ExportThread(QThread):
    update = Signal(int, int)

    def __init__(self, library, person, destination, parent):
        super().__init__(parent)
        self.library = library
        self.person = person
        self.destination = destination
        self.cancelled = Event()
        self.result = None
        self.error = None

    def run(self):
        try:
            self.result = export_person(
                self.library,
                self.person,
                self.destination,
                self.cancelled.is_set,
                self.update.emit,
            )
        except (OSError, ValueError, sqlite3.Error) as error:
            self.error = str(error)


class Window(QMainWindow):
    def __init__(self, library):
        super().__init__()
        self.library = library
        self.worker = None
        self.export_worker = None
        self.scan_report = ""
        self.pages = [None]
        self.next_cursor = None
        self.setWindowTitle("FaceArchive")
        self.scan_details = QPushButton("Scan details")
        self.scan_details.clicked.connect(self.show_scan_details)
        self.scan_details.setEnabled(False)
        self.statusBar().addPermanentWidget(self.scan_details)
        self.resize(1050, 720)
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        toolbar = QHBoxLayout()
        layout.addLayout(toolbar)
        self.add = self.button(toolbar, "Add folder", self.add_folder)
        self.remove = self.button(toolbar, "Remove folder", self.remove_folder)
        self.scan_button = self.button(toolbar, "Scan", self.start_scan)
        self.stop = self.button(toolbar, "Stop", self.cancel_scan)
        self.stop.setEnabled(False)
        self.recognize = QCheckBox("Recognize faces")
        toolbar.addWidget(self.recognize)
        self.find_copies = QCheckBox("Find exact duplicates")
        toolbar.addWidget(self.find_copies)
        self.find_similar = QCheckBox("Find similar photos")
        toolbar.addWidget(self.find_similar)
        self.button(toolbar, "Model folder", self.show_models)
        filters = QHBoxLayout()
        layout.addLayout(filters)
        self.folders = QComboBox()
        self.people = QComboBox()
        self.also_people = QComboBox()
        self.also_people.setAccessibleName("Second person")
        filters.addWidget(self.folders, 1)
        filters.addWidget(self.people, 1)
        filters.addWidget(self.also_people, 1)
        self.rename_button = self.button(filters, "Name person", self.rename_person)
        self.merge_button = self.button(filters, "Merge person", self.merge_person)
        self.export_button = self.button(filters, "Export person", self.export_selected_person)
        self.grid = QListWidget()
        self.grid.setViewMode(QListView.ViewMode.IconMode)
        self.grid.setResizeMode(QListView.ResizeMode.Adjust)
        self.grid.setMovement(QListView.Movement.Static)
        self.grid.setIconSize(QSize(150, 130))
        self.grid.setGridSize(QSize(168, 160))
        self.grid.itemActivated.connect(self.open_photo)
        layout.addWidget(self.grid, 1)
        paging = QHBoxLayout()
        layout.addLayout(paging)
        self.button(paging, "First page", self.refresh_grid)
        self.previous_page = self.button(paging, "Previous page", self.go_back)
        self.next_page = self.button(paging, "Next page", self.go_forward)
        self.months = QComboBox()
        self.months.setAccessibleName("Capture month")
        self.months.currentIndexChanged.connect(self.refresh_grid)
        paging.addWidget(self.months)
        self.only_copies = QCheckBox("Show duplicates only")
        self.only_copies.toggled.connect(self.refresh_grid)
        paging.addWidget(self.only_copies)
        self.folders.currentIndexChanged.connect(self.refresh_grid)
        self.people.currentIndexChanged.connect(self.refresh_grid)
        self.also_people.currentIndexChanged.connect(self.refresh_grid)
        self.refresh_filters()

    @staticmethod
    def button(layout, label, slot):
        button = QPushButton(label)
        button.clicked.connect(slot)
        layout.addWidget(button)
        return button

    def refresh_filters(self):
        with self.library.connect() as db:
            folders = db.execute("SELECT * FROM folders ORDER BY path").fetchall()
        people = [
            (f"{row['name'] or 'Person ' + str(row['id'])} ({row['total']})", row["id"])
            for row in self.library.people()
        ]
        for combo, label, items in (
            (self.folders, "All folders", [(row["path"], row["id"]) for row in folders]),
            (self.people, "All people", people),
            (self.also_people, "Also contains…", people),
            (
                self.months,
                "All dates",
                [
                    (
                        QLocale().toString(
                            QDate.fromString(month + "-01", "yyyy-MM-dd"), "MMMM yyyy"
                        ),
                        month,
                    )
                    for month in self.library.capture_months()
                ],
            ),
        ):
            selected = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            combo.addItem(label, None)
            for title, value in items:
                combo.addItem(title, value)
            combo.setCurrentIndex(max(0, combo.findData(selected)))
            combo.blockSignals(False)
        self.refresh_grid()

    def refresh_grid(self):
        self.pages = [None]
        self.load_page()

    def go_back(self):
        if len(self.pages) > 1:
            self.pages.pop()
            self.load_page()

    def go_forward(self):
        if self.next_cursor is not None:
            self.pages.append(self.next_cursor)
            self.load_page()

    def load_page(self):
        folder, person = self.folders.currentData(), self.people.currentData()
        self.remove.setEnabled(folder is not None and self.worker is None)
        self.rename_button.setEnabled(person is not None and self.worker is None)
        self.merge_button.setEnabled(person is not None and self.worker is None)
        self.export_button.setEnabled(person is not None and self.worker is None)
        if person is None or person == self.also_people.currentData():
            self.also_people.blockSignals(True)
            self.also_people.setCurrentIndex(0)
            self.also_people.blockSignals(False)
        self.also_people.setEnabled(person is not None)
        month = self.months.currentData()
        also = self.also_people.currentData()
        duplicates = self.only_copies.isChecked()
        if month is None:
            photos = self.library.photos(
                self.pages[-1],
                PAGE_SIZE + 1,
                folder,
                person,
                also_person=also,
                duplicates=duplicates,
            )
        else:
            people = tuple(identity for identity in (person, also) if identity is not None)
            photos = self.library.timeline(
                month,
                self.pages[-1],
                PAGE_SIZE + 1,
                folder,
                people,
                duplicates=duplicates,
            )
        self.grid.clear()
        for photo in photos[:PAGE_SIZE]:
            path = Path(photo["path"])
            item = QListWidgetItem(
                QIcon(str(self.library.thumbnails / photo["thumbnail"])), path.name
            )
            tip = str(path)
            if photo["captured_on"]:
                tip += f"\nTimeline date: {photo['captured_on']}"
            item.setToolTip(tip)
            item.setData(ID_ROLE, (photo["id"], str(path)))
            self.grid.addItem(item)
        self.next_cursor = None
        if len(photos) > PAGE_SIZE:
            last = photos[PAGE_SIZE - 1]
            self.next_cursor = (last["captured_on"], last["id"]) if month else last["id"]
        self.previous_page.setEnabled(len(self.pages) > 1)
        self.next_page.setEnabled(self.next_cursor is not None)

    def add_folder(self):
        chosen = QFileDialog.getExistingDirectory(self, "Add photo folder")
        if chosen:
            try:
                self.library.add_folder(Path(chosen))
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, "Cannot add folder", str(error))
                return
            self.refresh_filters()
            self.start_scan()

    def remove_folder(self):
        folder = self.folders.currentData()
        answer = QMessageBox.question(self, "Remove folder", "Remove this folder from the index?")
        if folder is not None and answer == QMessageBox.StandardButton.Yes:
            self.library.remove_folder(folder)
            self.refresh_filters()

    def show_models(self):
        models = self.library.directory / "models"
        models.mkdir(exist_ok=True)
        QMessageBox.information(
            self,
            "Model folder",
            f"{models}\n\nSource installations can copy the README’s ONNX files here.",
        )

    def start_scan(self):
        if self.worker is not None:
            return
        self.worker = ScanThread(
            self.library,
            self.recognize.isChecked(),
            self,
            duplicates=self.find_copies.isChecked(),
            similarity=self.find_similar.isChecked(),
        )
        self.worker.duplicate_update.connect(self.show_hash_progress)
        self.worker.similarity_update.connect(self.show_similarity_progress)
        self.worker.update.connect(self.show_progress)
        self.worker.result.connect(self.show_result)
        self.worker.finished.connect(self.scan_finished)
        self.stop.setEnabled(True)
        self.add.setEnabled(False)
        self.scan_button.setEnabled(False)
        self.scan_details.setEnabled(False)
        self.statusBar().showMessage("Scanning…")
        self.refresh_grid()
        self.worker.start()

    def show_result(self, message, issues, issue_count):
        self.statusBar().showMessage(message)
        sections = [message, *issues]
        if issue_count > len(issues):
            sections.append(f"{issue_count - len(issues)} additional issues omitted.")
        self.scan_report = "\n\n".join(sections)
        self.scan_details.setEnabled(True)

    def show_scan_details(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Scan details")
        dialog.resize(720, 460)
        layout = QVBoxLayout(dialog)
        report = QPlainTextEdit(self.scan_report)
        report.setReadOnly(True)
        layout.addWidget(report)
        self.button(layout, "Close", dialog.accept)
        dialog.exec()

    def show_hash_progress(self, hashed):
        self.statusBar().showMessage(f"Finding exact duplicates · {hashed} files hashed")

    def show_similarity_progress(self, hashed):
        self.statusBar().showMessage(f"Finding visual similarities · {hashed} hashes updated")

    def show_progress(self, visited, indexed, errors):
        self.statusBar().showMessage(f"{visited} visited · {indexed} updated · {errors} errors")

    def cancel_scan(self):
        if self.worker is not None:
            self.worker.cancelled.set()

    def scan_finished(self):
        self.worker.deleteLater()
        self.worker = None
        self.stop.setEnabled(False)
        self.add.setEnabled(True)
        self.scan_button.setEnabled(True)
        self.refresh_filters()

    def export_selected_person(self):
        person = self.people.currentData()
        if person is None or self.worker is not None:
            return
        try:
            preview = preview_person(self.library, person)
        except (OSError, sqlite3.Error, ValueError) as error:
            QMessageBox.warning(self, "Cannot preview export", str(error))
            return
        settings = QSettings("FaceArchive", "FaceArchive")
        downloads_path = QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.DownloadLocation
        )
        downloads = Path(downloads_path) if downloads_path else Path.home() / "Downloads"
        default_parent = downloads / "FaceArchive"
        remembered = Path(settings.value("export/destination", str(default_parent)))
        initial = remembered if remembered.is_dir() else default_parent
        try:
            initial.mkdir(parents=True, exist_ok=True)
        except OSError:
            initial = downloads
        chosen = QFileDialog.getExistingDirectory(
            self,
            "Copy entire person album to…",
            str(initial),
            QFileDialog.Option.ShowDirsOnly,
        )
        if not chosen:
            return
        required = preview.bytes_required
        units = ("B", "KB", "MB", "GB", "TB")
        amount = float(required)
        unit = units[0]
        for candidate in units:
            unit = candidate
            if amount < 1024 or candidate == units[-1]:
                break
            amount /= 1024
        try:
            free = shutil.disk_usage(chosen).free
            space_note = f"\nAvailable space: {free / (1024**3):.2f} GB"
            if free < required:
                space_note += "\nWarning: available space is below the estimate."
        except OSError:
            space_note = "\nAvailable space could not be checked."
        answer = QMessageBox.question(
            self,
            "Review album export",
            f"Export the complete person album?\n\n"
            f"Photos: {preview.photos:,}\n"
            f"Estimated original size: {amount:.2f} {unit}"
            f"{space_note}\n\n"
            f"Destination: {chosen}\n\n"
            "Originals will be copied into a new subfolder; source photos will not be changed.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        settings.setValue("export/destination", chosen)
        worker = ExportThread(self.library, person, chosen, self)
        self.export_worker = worker
        progress = QProgressDialog("Copying the entire person album…", "Cancel", 0, 0, self)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.canceled.connect(worker.cancelled.set)
        worker.update.connect(
            lambda copied, skipped: progress.setLabelText(
                f"Copied {copied} photos · {skipped} skipped"
            )
        )
        loop = QEventLoop()
        worker.finished.connect(loop.quit)
        progress.show()
        worker.start()
        loop.exec()
        worker.wait()
        self.export_worker = None
        progress.close()
        if worker.error:
            QMessageBox.warning(self, "Export failed", worker.error)
        elif worker.result:
            result = worker.result
            status = "Export stopped" if result.cancelled else "Export finished"
            message = QMessageBox(self)
            message.setWindowTitle(status)
            message.setText(
                f"{result.copied} copied · {result.skipped} skipped\n{result.directory}\n"
                "Originals are unchanged. Skipped photos may need a new scan."
            )
            open_button = message.addButton("Open folder", QMessageBox.ButtonRole.ActionRole)
            message.addButton(QMessageBox.StandardButton.Close)
            message.exec()
            if message.clickedButton() is open_button:
                if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(result.directory))):
                    QMessageBox.warning(
                        self,
                        "Cannot open export folder",
                        f"Open this folder manually:\n{result.directory}",
                    )
        worker.deleteLater()

    def rename_person(self):
        name, accepted = QInputDialog.getText(self, "Name person", "Name")
        if accepted:
            self.library.rename(self.people.currentData(), name)
            self.refresh_filters()

    def choose_person(self, title, exclude=None):
        choices = {
            f"{row['name'] or 'Unnamed'} [#{row['id']}]": row["id"]
            for row in self.library.people()
            if row["id"] != exclude
        }
        if not choices:
            QMessageBox.information(self, title, "There are no destination people.")
            return None
        choice, accepted = QInputDialog.getItem(
            self, title, "Destination", list(choices), editable=False
        )
        return choices[choice] if accepted else None

    def merge_person(self):
        source = self.people.currentData()
        target = self.choose_person("Merge into person", source)
        if target is not None:
            self.library.merge(source, target)
            self.refresh_filters()

    def open_photo(self, item):
        photo, path = item.data(ID_ROLE)
        dialog = QDialog(self)
        dialog.setWindowTitle(Path(path).name)
        layout = QVBoxLayout(dialog)
        preview = QLabel()
        preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        screen = self.screen().availableGeometry()
        size = max(160, min(1000, screen.width() - 100, screen.height() - 260))
        original = None
        try:
            image = open_scaled(path, size)
            from PIL.ImageQt import ImageQt

            original = QPixmap.fromImage(ImageQt(image))
            preview.setPixmap(original)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            preview.setText(f"Cannot open photo · {error}")
        layout.addWidget(preview)
        copies = self.library.exact_copies(photo, 51)
        if copies:
            self.button(layout, "Show exact copies", lambda: self.show_exact_copies(copies, dialog))
        similar_button = self.button(
            layout, "Review similar photos", lambda: self.show_similar_photos(photo, dialog)
        )
        similar_button.setEnabled(self.worker is None)
        faces = QComboBox()
        layout.addWidget(faces)
        actions = QHBoxLayout()
        layout.addLayout(actions)

        def highlight():
            if original is None:
                return
            box = faces.currentData(ID_ROLE + 1)
            canvas = original.copy()
            if box is not None:
                x, y, w, h = box
                with QPainter(canvas) as painter:
                    painter.setPen(QPen(QColor("#00d4ff"), 3))
                    painter.drawRect(
                        QRectF(
                            x * canvas.width(),
                            y * canvas.height(),
                            w * canvas.width(),
                            h * canvas.height(),
                        )
                    )
            preview.setPixmap(canvas)

        def reload_faces():
            faces.clear()
            with self.library.connect() as db:
                rows = db.execute(
                    """
                    SELECT f.*, p.name FROM faces f LEFT JOIN people p ON p.id = f.person_id
                    WHERE f.photo_id = ? ORDER BY f.x, f.y
                """,
                    (photo,),
                ).fetchall()
            for index, row in enumerate(rows, 1):
                label = row["name"] or (
                    f"Person {row['person_id']}" if row["person_id"] else "Unassigned"
                )
                if row["rejected"]:
                    label = "Dismissed"
                faces.addItem(
                    f"Face {index} · {label} · ({row['x']:.0%}, {row['y']:.0%})", row["id"]
                )
                faces.setItemData(
                    index - 1, tuple(row[k] for k in ("x", "y", "w", "h")), ID_ROLE + 1
                )
            highlight()

        def edit(action):
            face = faces.currentData()
            if face is None or self.worker is not None:
                return
            if action == "move":
                target = self.choose_person("Assign face")
                if target is None:
                    return
                self.library.correct(face, target)
            else:
                self.library.correct(face, split=action == "split", reject=action == "dismiss")
            reload_faces()
            self.refresh_filters()

        faces.currentIndexChanged.connect(highlight)
        reload_faces()
        for label, action in (
            ("Assign", "move"),
            ("Split to new person", "split"),
            ("Dismiss", "dismiss"),
            ("Unassign", "unassign"),
        ):
            button = self.button(actions, label, lambda checked=False, action=action: edit(action))
            button.setEnabled(self.worker is None and faces.count() > 0)
        dialog.exec()

    def show_similar_photos(self, photo, parent):
        if self.worker is not None:
            return
        worker = SimilarityThread(self.library, photo, parent)
        progress = QProgressDialog("Searching cached visual hashes…", "Cancel", 0, 0, parent)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.canceled.connect(worker.cancelled.set)
        loop = QEventLoop()
        worker.finished.connect(loop.quit)
        progress.show()
        worker.start()
        loop.exec()
        worker.wait()
        was_cancelled = worker.cancelled.is_set()
        progress.close()
        if was_cancelled:
            return
        if worker.error:
            QMessageBox.warning(parent, "Similarity search failed", worker.error)
            return
        if worker.matches is None:
            QMessageBox.information(
                parent, "Similar photos", "Enable Find similar photos and scan first."
            )
            return
        dialog = QDialog(parent)
        dialog.setWindowTitle("Review visually similar photos")
        dialog.resize(690, 460)
        layout = QVBoxLayout(dialog)
        layout.addWidget(
            QLabel("Candidates from the last scan. A similar hash does not prove duplication.")
        )
        if not worker.matches:
            layout.addWidget(QLabel("No similar cached photos found."))
        else:
            results = QListWidget()
            results.setIconSize(QSize(100, 80))
            for delta, _, path, thumbnail in worker.matches[:50]:
                item = QListWidgetItem(
                    QIcon(str(self.library.thumbnails / thumbnail)),
                    f"{Path(path).name} · {delta} differing bits",
                )
                item.setToolTip(path)
                results.addItem(item)
            layout.addWidget(results)
            if len(worker.matches) > 50:
                layout.addWidget(QLabel("Showing the closest 50 candidates."))
        self.button(layout, "Close", dialog.accept)
        dialog.exec()

    def show_exact_copies(self, copies, parent):
        dialog = QDialog(parent)
        dialog.setWindowTitle("Exact copies")
        dialog.resize(690, 360)
        layout = QVBoxLayout(dialog)
        paths = "\n".join(row["path"] for row in copies[:50])
        if len(copies) > 50:
            paths += "\nAdditional copies are listed in the duplicate gallery."
        report = QPlainTextEdit(paths)
        report.setReadOnly(True)
        layout.addWidget(report)
        self.button(layout, "Close", dialog.accept)
        dialog.exec()

    def closeEvent(self, event):
        if self.worker is not None:
            self.cancel_scan()
            self.statusBar().showMessage("Stopping scan. Close the window when it finishes.")
            event.ignore()
        elif self.export_worker is not None and self.export_worker.isRunning():
            self.export_worker.cancelled.set()
            self.statusBar().showMessage("Stopping export. Close the window when it finishes.")
            event.ignore()
        else:
            event.accept()


def run_window(app, directory, check_bundle=False):
    try:
        directory.mkdir(parents=True, exist_ok=True)
        lock = QLockFile(str(directory / "instance.lock"))
        lock.setStaleLockTime(0)
        if not lock.tryLock(0):
            if not check_bundle:
                QMessageBox.warning(None, "FaceArchive", "The library is already open or locked.")
            return 1
        window = Window(Library(directory))
    except (OSError, RuntimeError, sqlite3.Error) as error:
        if not check_bundle:
            QMessageBox.critical(None, "Cannot open library", str(error))
        return 1
    window.show()
    if check_bundle:
        from facearchive.recognition import Recognition

        app.processEvents()
        window.close()
        try:
            Recognition(BUNDLED_MODELS).check_models()
        except (OSError, ValueError, RuntimeError):
            return 1
        return 0
    return app.exec()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("FaceArchive")
    if sys.argv[1:] == ["--check-bundle"]:
        with TemporaryDirectory(prefix="facearchive-check-") as temporary:
            return run_window(app, Path(temporary), check_bundle=True)
    directory = Path(
        QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)
    )
    return run_window(app, directory)


if __name__ == "__main__":
    sys.exit(main())

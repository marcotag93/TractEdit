from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtWidgets import QLabel


class ElidedLabel(QLabel):
    def __init__(self) -> None:
        super().__init__()
        self._full_text = ""

    def setText(self, text: str) -> None:
        self._full_text = text
        self.setAccessibleName(text)
        self._elide_text()

    def _elide_text(self) -> None:
        super().setText(self.fontMetrics().elidedText(
            self._full_text, Qt.TextElideMode.ElideMiddle, self.contentsRect().width(),
        ))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._elide_text()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange:
            self._elide_text()

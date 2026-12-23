"""Gavetas flutuantes do cabeçalho para memória persistente e controles do HUD."""

from __future__ import annotations

from collections.abc import Callable

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from memoria import Fato, MAX_CARACTERES_FATO, MAX_FATOS
from ui_estilo import (
    ACC,
    ACC_SOFT,
    BORDER,
    BORDER_B,
    DRAWER_RGBA,
    GREEN,
    PANEL2_RGBA,
    PRI,
    PRI_DIM,
    TEXT,
    TEXT_DIM,
    TEXT_MED,
    WHITE,
)


def _estilo_btn_gaveta(*, cor: str = TEXT_MED, hover_cor: str = PRI) -> str:
    return f"""
        QPushButton {{
            background: {PANEL2_RGBA};
            color: {cor};
            border: 1px solid {BORDER};
            border-radius: 4px;
            padding: 0 8px;
            text-align: left;
        }}
        QPushButton:hover {{
            border-color: {hover_cor};
            color: {WHITE};
        }}
        QPushButton:disabled {{
            color: {TEXT_DIM};
        }}
    """


class GavetaMemoria(QWidget):
    """Gaveta flutuante para visualizar, adicionar e remover fatos de memoria.db."""

    def __init__(
        self,
        parent: QWidget,
        *,
        on_adicionar: Callable[[str], None],
        on_remover: Callable[[int], None],
        on_apagar_tudo: Callable[[], None],
        on_fechar: Callable[[], None],
    ) -> None:
        super().__init__(parent)
        self._on_adicionar = on_adicionar
        self._on_remover = on_remover
        self._on_apagar_tudo = on_apagar_tudo
        self._on_fechar = on_fechar

        self.setObjectName("GavetaMemoria")
        self.setFixedWidth(300)
        self.setStyleSheet(
            f"""
            QWidget#GavetaMemoria {{
                background: {DRAWER_RGBA};
                border: 1px solid {BORDER_B};
                border-radius: 6px;
            }}
            """
        )
        self.hide()

        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 10)
        lay.setSpacing(6)

        hdr = QHBoxLayout()
        hdr.setSpacing(6)
        self._lbl_titulo = QLabel(f"◈ MEMÓRIA (0/{MAX_FATOS})")
        self._lbl_titulo.setFont(QFont("Courier New", 8, QFont.Weight.Bold))
        self._lbl_titulo.setStyleSheet(f"color: {PRI}; background: transparent;")
        hdr.addWidget(self._lbl_titulo)
        hdr.addStretch()

        btn_fechar = QPushButton("✕")
        btn_fechar.setFixedSize(20, 20)
        btn_fechar.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        btn_fechar.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_fechar.setStyleSheet(
            f"""
            QPushButton {{
                background: transparent; color: {TEXT_DIM};
                border: 1px solid {BORDER}; border-radius: 3px;
            }}
            QPushButton:hover {{ color: {WHITE}; border-color: {PRI}; }}
            """
        )
        btn_fechar.clicked.connect(self._on_fechar)
        hdr.addWidget(btn_fechar)
        lay.addLayout(hdr)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet(f"color: {BORDER};")
        lay.addWidget(sep)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setMaximumHeight(220)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setStyleSheet(
            f"""
            QScrollArea {{ background: transparent; border: none; }}
            QScrollBar:vertical {{ background: transparent; width: 6px; border: none; }}
            QScrollBar::handle:vertical {{ background: {BORDER_B}; border-radius: 3px; min-height: 18px; }}
            """
        )
        self._scroll.viewport().setStyleSheet("background: transparent;")

        self._lista_widget = QWidget()
        self._lista_widget.setStyleSheet("background: transparent;")
        self._lista_lay = QVBoxLayout(self._lista_widget)
        self._lista_lay.setContentsMargins(0, 0, 2, 0)
        self._lista_lay.setSpacing(4)
        self._scroll.setWidget(self._lista_widget)
        lay.addWidget(self._scroll)

        self._lbl_aviso = QLabel("")
        self._lbl_aviso.setFont(QFont("Segoe UI", 8))
        self._lbl_aviso.setWordWrap(True)
        self._lbl_aviso.setStyleSheet(f"color: {ACC_SOFT}; background: transparent;")
        self._lbl_aviso.hide()
        lay.addWidget(self._lbl_aviso)

        linha_add = QHBoxLayout()
        linha_add.setSpacing(5)
        self._input_fato = QLineEdit()
        self._input_fato.setMaxLength(MAX_CARACTERES_FATO)
        self._input_fato.setPlaceholderText("Lembrar fato curto...")
        self._input_fato.setFixedHeight(28)
        self._input_fato.setFont(QFont("Segoe UI", 8))
        self._input_fato.setStyleSheet(
            f"""
            QLineEdit {{
                background: {PANEL2_RGBA}; color: {TEXT};
                border: 1px solid {BORDER}; border-radius: 4px; padding: 2px 8px;
            }}
            QLineEdit:focus {{ border: 1px solid {PRI}; }}
            """
        )
        self._input_fato.returnPressed.connect(self._enviar_fato)
        linha_add.addWidget(self._input_fato, stretch=1)

        self._btn_add = QPushButton("+")
        self._btn_add.setFixedSize(28, 28)
        self._btn_add.setFont(QFont("Consolas", 11, QFont.Weight.Bold))
        self._btn_add.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_add.setStyleSheet(
            f"""
            QPushButton {{
                background: {PANEL2_RGBA}; color: {PRI};
                border: 1px solid {BORDER_B}; border-radius: 4px;
            }}
            QPushButton:hover {{ border-color: {PRI}; color: {WHITE}; }}
            QPushButton:disabled {{ color: {TEXT_DIM}; }}
            """
        )
        self._btn_add.clicked.connect(self._enviar_fato)
        linha_add.addWidget(self._btn_add)
        lay.addLayout(linha_add)

        self._btn_apagar_tudo = QPushButton("⚠  APAGAR TUDO")
        self._btn_apagar_tudo.setFixedHeight(26)
        self._btn_apagar_tudo.setFont(QFont("Courier New", 8, QFont.Weight.Bold))
        self._btn_apagar_tudo.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_apagar_tudo.setStyleSheet(
            f"""
            QPushButton {{
                background: {PANEL2_RGBA}; color: {ACC_SOFT};
                border: 1px solid {BORDER}; border-radius: 4px;
            }}
            QPushButton:hover {{ border-color: {ACC}; color: {WHITE}; }}
            QPushButton:disabled {{ color: {TEXT_DIM}; }}
            """
        )
        self._btn_apagar_tudo.clicked.connect(self._on_apagar_tudo)
        lay.addWidget(self._btn_apagar_tudo)

    def _enviar_fato(self) -> None:
        texto = self._input_fato.text().strip()
        self._input_fato.clear()
        self._on_adicionar(texto)

    def _limpar_lista(self) -> None:
        while self._lista_lay.count():
            item = self._lista_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

    def recarregar(
        self,
        fatos: list[Fato],
        *,
        disponivel: bool,
        max_fatos: int = MAX_FATOS,
        aviso: str = "",
    ) -> None:
        """Atualiza lista de fatos, avisos e estado dos controles da gaveta."""
        self._lbl_titulo.setText(f"◈ MEMÓRIA ({len(fatos)}/{max_fatos})")
        self._limpar_lista()

        if not disponivel:
            lbl = QLabel("Memória indisponível nesta sessão.")
            lbl.setFont(QFont("Segoe UI", 8))
            lbl.setStyleSheet(f"color: {TEXT_DIM}; background: transparent; padding: 6px 2px;")
            self._lista_lay.addWidget(lbl)
        elif not fatos:
            lbl = QLabel("Nenhum fato salvo ainda.")
            lbl.setFont(QFont("Segoe UI", 8))
            lbl.setStyleSheet(f"color: {TEXT_DIM}; background: transparent; padding: 6px 2px;")
            self._lista_lay.addWidget(lbl)
        else:
            for idx, fato in enumerate(fatos, start=1):
                card = QWidget()
                card.setObjectName("FatoCard")
                card.setStyleSheet(
                    f"""
                    QWidget#FatoCard {{
                        background: {PANEL2_RGBA};
                        border: 1px solid {BORDER};
                        border-radius: 4px;
                    }}
                    """
                )
                row = QHBoxLayout(card)
                row.setContentsMargins(7, 5, 5, 5)
                row.setSpacing(6)

                lbl_num = QLabel(f"{idx}.")
                lbl_num.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
                lbl_num.setStyleSheet(f"color: {PRI_DIM}; background: transparent;")
                lbl_num.setAlignment(Qt.AlignmentFlag.AlignTop)
                row.addWidget(lbl_num)

                lbl_txt = QLabel(fato.texto)
                lbl_txt.setFont(QFont("Segoe UI", 8))
                lbl_txt.setWordWrap(True)
                lbl_txt.setStyleSheet(f"color: {TEXT}; background: transparent;")
                row.addWidget(lbl_txt, stretch=1)

                btn_del = QPushButton("✕")
                btn_del.setFixedSize(22, 22)
                btn_del.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
                btn_del.setCursor(Qt.CursorShape.PointingHandCursor)
                btn_del.setToolTip("Esquecer este fato")
                btn_del.setStyleSheet(
                    f"""
                    QPushButton {{
                        background: transparent; color: {TEXT_DIM};
                        border: 1px solid {BORDER}; border-radius: 3px;
                    }}
                    QPushButton:hover {{ color: {ACC_SOFT}; border-color: {ACC}; }}
                    """
                )
                btn_del.clicked.connect(lambda _=False, n=idx: self._on_remover(n))
                row.addWidget(btn_del, alignment=Qt.AlignmentFlag.AlignTop)
                self._lista_lay.addWidget(card)

        if aviso:
            self._lbl_aviso.setText(aviso)
            self._lbl_aviso.show()
        else:
            self._lbl_aviso.hide()

        self._input_fato.setEnabled(disponivel)
        self._btn_add.setEnabled(disponivel)
        self._btn_apagar_tudo.setEnabled(disponivel)
        self.adjustSize()


class GavetaControles(QWidget):
    """Gaveta flutuante de atalhos e preferências visuais do HUD."""

    def __init__(
        self,
        parent: QWidget,
        *,
        on_maos_livres: Callable[[], None],
        on_mudo: Callable[[], None],
        on_modo_hud: Callable[[], None],
        on_telemetria: Callable[[], None],
        on_scanline: Callable[[], None],
        on_tempos: Callable[[], None],
        on_limpar_log: Callable[[], None],
        on_tela_cheia: Callable[[], None],
        on_fechar: Callable[[], None],
    ) -> None:
        super().__init__(parent)
        self.setObjectName("GavetaControles")
        self.setFixedWidth(235)
        self.setStyleSheet(
            f"""
            QWidget#GavetaControles {{
                background: {DRAWER_RGBA};
                border: 1px solid {BORDER_B};
                border-radius: 6px;
            }}
            """
        )
        self.hide()

        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 10)
        lay.setSpacing(5)

        hdr = QHBoxLayout()
        lbl = QLabel("◈ CONTROLES HUD")
        lbl.setFont(QFont("Courier New", 8, QFont.Weight.Bold))
        lbl.setStyleSheet(f"color: {PRI}; background: transparent;")
        hdr.addWidget(lbl)
        hdr.addStretch()

        btn_fechar = QPushButton("✕")
        btn_fechar.setFixedSize(20, 20)
        btn_fechar.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        btn_fechar.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_fechar.setStyleSheet(
            f"""
            QPushButton {{
                background: transparent; color: {TEXT_DIM};
                border: 1px solid {BORDER}; border-radius: 3px;
            }}
            QPushButton:hover {{ color: {WHITE}; border-color: {PRI}; }}
            """
        )
        btn_fechar.clicked.connect(on_fechar)
        hdr.addWidget(btn_fechar)
        lay.addLayout(hdr)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet(f"color: {BORDER};")
        lay.addWidget(sep)

        def _criar_btn(cb: Callable[[], None]) -> QPushButton:
            btn = QPushButton()
            btn.setFixedHeight(28)
            btn.setFont(QFont("Courier New", 8))
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(_estilo_btn_gaveta())
            btn.clicked.connect(cb)
            lay.addWidget(btn)
            return btn

        self._btn_escuta = _criar_btn(on_maos_livres)
        self._btn_voz = _criar_btn(on_mudo)
        self._btn_modo_hud = _criar_btn(on_modo_hud)
        self._btn_telemetria = _criar_btn(on_telemetria)
        self._btn_scanline = _criar_btn(on_scanline)
        self._btn_tempos = _criar_btn(on_tempos)

        self._btn_limpar = _criar_btn(on_limpar_log)
        self._btn_limpar.setText("🧹  LIMPAR REGISTRO")

        self._btn_fullscreen = _criar_btn(on_tela_cheia)
        self.adjustSize()

    def sincronizar(
        self,
        *,
        escuta_ativa: bool,
        mic_disponivel: bool,
        mudo: bool,
        voz_ativa: bool,
        modo_hud: str = "avatar",
        telemetria_visivel: bool,
        scanline_ativo: bool,
        tempos_ativo: bool,
        tela_cheia: bool,
    ) -> None:
        """Atualiza textos, cores e estados dos botões da gaveta."""
        self._btn_escuta.setEnabled(mic_disponivel)
        self._btn_escuta.setText(f"🎙  ESCUTA CONTÍNUA: {'ON' if escuta_ativa else 'OFF'}")
        self._btn_escuta.setStyleSheet(
            _estilo_btn_gaveta(cor=GREEN if escuta_ativa else TEXT_MED, hover_cor=GREEN)
        )

        self._btn_voz.setEnabled(voz_ativa)
        if not voz_ativa:
            self._btn_voz.setText("🔇  VOZ: OFF")
            self._btn_voz.setStyleSheet(_estilo_btn_gaveta(cor=TEXT_DIM))
        elif mudo:
            self._btn_voz.setText("🔇  VOZ: MUDO")
            self._btn_voz.setStyleSheet(_estilo_btn_gaveta(cor=ACC_SOFT, hover_cor=ACC))
        else:
            self._btn_voz.setText("🔊  VOZ: ATIVA")
            self._btn_voz.setStyleSheet(_estilo_btn_gaveta(cor=PRI))

        self._btn_modo_hud.setText(
            f"👁  MODO HUD [F6]: {'AVATAR' if modo_hud == 'avatar' else 'NÚCLEO'}"
        )
        self._btn_modo_hud.setStyleSheet(_estilo_btn_gaveta(cor=PRI))

        self._btn_telemetria.setText(
            f"📊  TELEMETRIA [F5]: {'ON' if telemetria_visivel else 'OFF'}"
        )
        self._btn_telemetria.setStyleSheet(
            _estilo_btn_gaveta(cor=PRI if telemetria_visivel else TEXT_MED)
        )

        self._btn_scanline.setText(f"📺  TV CRT: {'ON' if scanline_ativo else 'OFF'}")
        self._btn_scanline.setStyleSheet(
            _estilo_btn_gaveta(cor=PRI if scanline_ativo else TEXT_MED)
        )

        self._btn_tempos.setText(f"⏱  MÉTRICAS TEMPO: {'ON' if tempos_ativo else 'OFF'}")
        self._btn_tempos.setStyleSheet(
            _estilo_btn_gaveta(cor=PRI if tempos_ativo else TEXT_MED)
        )

        self._btn_fullscreen.setText(
            f"⛶  TELA CHEIA [F11]: {'ON' if tela_cheia else 'OFF'}"
        )
        self.adjustSize()

"""Interface gráfica translúcida (PyQt6) da Lain inspirada no HUD do Ultron."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import math
import queue
import sys
import threading
import time

from PyQt6.QtCore import QLineF, QPoint, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
    QRadialGradient,
    QShortcut,
    QTextCursor,
)
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from acoes import detectar_acao, formatar_acao
from executor import (
    ErroExecucaoAcao,
    ErroValidacaoAcao,
    executar_plano,
    formatar_comando,
    preparar_acao,
    registrar_log,
)
from exemplos import ExemploEscolhido
from llm import ErroOllama, MODELO, enviar_mensagem
from memoria import ErroValidacaoMemoria, GerenciadorMemoria, MAX_CARACTERES_FATO, MAX_FATOS
from microfone import (
    EscutaContinua,
    FiltroEco,
    GerenciadorMicrofone,
    MODELO_WHISPER,
    MODELOS_WHISPER_VALIDOS,
    SEM_FALA_TIMEOUT_SEGUNDOS,
    decidir_confirmacao_voz,
)
from ui_avatar import AvatarLain
from ui_crt import OverlayTvCrt
from ui_estilo import (
    ACC,
    ACC_SOFT,
    ALPHA_FUNDO,
    AMBER,
    BANNER_RGBA,
    BORDER,
    BORDER_ACC,
    BORDER_B,
    CHECKED_GREEN_RGBA,
    CHECKED_PRI_RGBA,
    CYAN_SOFT,
    FONTE_MONO,
    GREEN,
    HOVER_ACC_RGBA,
    HOVER_PRI_RGBA,
    LOG_RGBA,
    OPACIDADE_FUNDO,
    PANEL2_RGBA,
    PANEL_RGBA,
    PRI,
    PRI_DIM,
    PRI_GHO,
    TEXT,
    TEXT_DIM,
    TEXT_MED,
    WHITE,
    bg_qcolor,
    qcol,
)
from ui_gavetas import GavetaControles, GavetaMemoria
from ui_telemetria import ColetorTelemetria, PainelTelemetria
from ui_visemas import PASSO_VISEMA_S, gerar_trilha_visemas
from voz import GerenciadorVoz


class _TurnoCancelado(Exception):
    """Exceção interna para interromper o streaming LLM imediatamente ao cancelar."""


class _FundoTranslucido(QWidget):
    """Widget raiz que pinta o fundo com opacidade real (0.75) preservando conteúdo nítido."""

    def __init__(
        self,
        parent: QWidget | None = None,
        on_resize: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_resize = on_resize

    def resizeEvent(self, evento) -> None:  # type: ignore[override]
        super().resizeEvent(evento)
        if self._on_resize is not None:
            self._on_resize()

    def paintEvent(self, _evento) -> None:  # type: ignore[override]
        pintor = QPainter(self)
        if not pintor.isActive():
            return
        pintor.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        pintor.fillRect(self.rect(), bg_qcolor(ALPHA_FUNDO))
        pintor.end()


class HudCanvas(QWidget):
    """Canvas central estilo Wired/NAVI: anéis giratórios, espectro circular, status e waveform."""

    clicado = pyqtSignal()
    estado_mudou = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMouseTracking(True)
        self.setMinimumSize(320, 320)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._estado = "ONLINE"
        self._mudo = False
        self._falando = False
        self._crt_glitch = False
        self._crt_interferencia = 0.0
        self._modo_hud = "avatar"
        self._avatar = AvatarLain()

        self._tick = 0
        self._fase_nucleo = 0.0
        self._ultimo_passo = time.monotonic()
        self._piscar = True
        self._piscar_tick = 0
        self._paint_tick = 0

        self._nivel_ao_vivo = 0.0
        self._nivel_exibido = 0.0
        self._envelope_ativo: tuple[list[float], float, float] | None = None
        self._visemas_ativos: tuple[list[tuple[float, float, float]], float, float] | None = None
        self._visemas_recebidos_em = 0.0
        self._visema_abertura = 0.0
        self._visema_largura = 0.0

        self._cursor_x = 0.0
        self._cursor_y = 0.0
        self._cursor_alvo_x = 0.0
        self._cursor_alvo_y = 0.0

        self._grade_cache: QPixmap | None = None
        self._grade_chave: tuple[int, int] | None = None

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._passo)
        self._timer.start(16)

    @property
    def estado(self) -> str:
        return self._estado

    @property
    def modo_hud(self) -> str:
        return self._modo_hud

    def definir_modo_hud(self, modo: str) -> None:
        self._modo_hud = "nucleo" if modo == "nucleo" else "avatar"
        self.update()

    def definir_sinal_crt(self, glitch: bool, interferencia: float) -> None:
        """Recebe o sinal global de glitch/interferência do overlay CRT da janela."""
        g = bool(glitch)
        interf = max(0.0, min(1.0, float(interferencia)))
        if g != self._crt_glitch or abs(interf - self._crt_interferencia) > 0.02:
            self._crt_glitch = g
            self._crt_interferencia = interf
            if self._na_tela():
                self.update()

    def definir_estado(self, estado: str) -> None:
        novo = estado.upper()
        mudou = novo != self._estado
        self._estado = novo
        self._falando = self._estado == "SPEAKING"
        if mudou:
            self.estado_mudou.emit(self._estado)
        self.update()

    def definir_mudo(self, mudo: bool) -> None:
        self._mudo = mudo
        if mudo:
            self._envelope_ativo = None
            self._visemas_ativos = None
            self._visema_abertura = 0.0
            self._visema_largura = 0.0
            self._falando = False
        self.update()

    def set_audio_level(self, nivel: float) -> None:
        """Atualiza o nível instantâneo de áudio (0.0 a 1.0)."""
        try:
            lv = max(0.0, min(1.0, float(nivel)))
        except (TypeError, ValueError):
            return
        if lv > self._nivel_ao_vivo:
            self._nivel_ao_vivo = lv

    def push_visemes(
        self,
        frames: Sequence[tuple[float, float, float]],
        passo_s: float = PASSO_VISEMA_S,
    ) -> None:
        """Recebe trilha de visemas (nivel, abertura, largura) sincronizada a 50 Hz."""
        agora = time.monotonic()
        lista = [
            (
                max(0.0, min(1.0, float(lv))),
                max(0.0, min(1.0, float(ab))),
                max(-1.0, min(1.0, float(lg))),
            )
            for lv, ab, lg in frames
        ]
        self._visemas_ativos = (lista, agora, max(0.01, float(passo_s)))
        self._visemas_recebidos_em = agora
        mudou = self._estado != "SPEAKING"
        self._estado = "SPEAKING"
        self._falando = True
        if mudou:
            self.estado_mudou.emit(self._estado)
        self.update()

    def push_envelope(self, envelope: Sequence[float], passo_s: float = 0.05) -> None:
        """Recebe envelope RMS de fallback caso a trilha de visemas não esteja ativa."""
        if (
            self._visemas_ativos is not None
            and (time.monotonic() - self._visemas_recebidos_em) < 0.2
        ):
            mudou = self._estado != "SPEAKING"
            self._estado = "SPEAKING"
            self._falando = True
            if mudou:
                self.estado_mudou.emit(self._estado)
            self.update()
            return
        valores = [max(0.0, min(1.0, float(v))) for v in envelope]
        self._envelope_ativo = (valores, time.monotonic(), max(0.01, float(passo_s)))
        mudou = self._estado != "SPEAKING"
        self._estado = "SPEAKING"
        self._falando = True
        if mudou:
            self.estado_mudou.emit(self._estado)
        self.update()

    def limpar_envelope(self) -> None:
        self._envelope_ativo = None
        self._visemas_ativos = None
        self._visema_abertura = 0.0
        self._visema_largura = 0.0
        self._falando = False
        if self._estado == "SPEAKING":
            self._estado = "ONLINE"
            self.estado_mudou.emit(self._estado)
        self.update()

    def mouseMoveEvent(self, evento) -> None:  # type: ignore[override]
        super().mouseMoveEvent(evento)
        w = max(1, self.width())
        h = max(1, self.height())
        pos = evento.position()
        self._cursor_alvo_x = max(-1.0, min(1.0, (pos.x() - w / 2.0) / (w / 2.0)))
        self._cursor_alvo_y = max(-1.0, min(1.0, (pos.y() - h / 2.0) / (h / 2.0)))

    def mousePressEvent(self, evento) -> None:  # type: ignore[override]
        self.clicado.emit()
        super().mousePressEvent(evento)

    def leaveEvent(self, evento) -> None:  # type: ignore[override]
        super().leaveEvent(evento)
        self._cursor_alvo_x = 0.0
        self._cursor_alvo_y = 0.0

    def _criar_grade(self, w: int, h: int) -> QPixmap:
        pm = QPixmap(max(1, w), max(1, h))
        pm.fill(Qt.GlobalColor.transparent)
        gp = QPainter(pm)
        gp.setPen(QPen(qcol(PRI_GHO, 180), 1))
        for x in range(24, w, 44):
            for y in range(24, h, 44):
                gp.drawPoint(x, y)
        gp.end()
        return pm

    def _na_tela(self) -> bool:
        try:
            if not self.isVisible():
                return False
            win = self.window()
            return not (win.isMinimized() or win.isHidden())
        except Exception:
            return True

    def _passo(self) -> None:
        self._tick += 1
        agora = time.monotonic()
        dt = max(0.0, min(0.10, agora - self._ultimo_passo))
        self._ultimo_passo = agora
        self._fase_nucleo += dt

        self._cursor_x += (self._cursor_alvo_x - self._cursor_x) * 0.12
        self._cursor_y += (self._cursor_alvo_y - self._cursor_y) * 0.12

        if self._visemas_ativos is not None:
            quadros, t0, passo_s = self._visemas_ativos
            idx = int((agora - t0) / passo_s)
            if 0 <= idx < len(quadros):
                lv, ab, lg = quadros[idx]
                if lv > self._nivel_ao_vivo:
                    self._nivel_ao_vivo = lv
                self._visema_abertura = ab
                self._visema_largura = lg
            elif idx >= len(quadros):
                self._visemas_ativos = None
                self._visema_abertura = 0.0
                self._visema_largura = 0.0
        elif self._envelope_ativo is not None:
            valores, t0, passo_s = self._envelope_ativo
            idx = int((agora - t0) / passo_s)
            if 0 <= idx < len(valores):
                lv = valores[idx]
                if lv > self._nivel_ao_vivo:
                    self._nivel_ao_vivo = lv
                self._visema_abertura = lv * 0.7 if self._falando else 0.0
                self._visema_largura = 0.0
            elif idx >= len(valores):
                self._envelope_ativo = None
                self._visema_abertura = 0.0
                self._visema_largura = 0.0
        else:
            self._visema_abertura = 0.0
            self._visema_largura = 0.0

        self._nivel_ao_vivo *= 0.85
        self._nivel_exibido += (self._nivel_ao_vivo - self._nivel_exibido) * 0.45

        self._avatar.passo(
            dt,
            nivel=self._nivel_exibido,
            abertura=self._visema_abertura,
            largura=self._visema_largura,
            falando=self._falando,
            estado=self._estado,
            mudo=self._mudo,
            cursor_x=self._cursor_x,
            cursor_y=self._cursor_y,
        )

        self._piscar_tick += 1
        piscou = False
        if self._piscar_tick >= 36:
            self._piscar = not self._piscar
            self._piscar_tick = 0
            piscou = True

        self._paint_tick = (self._paint_tick + 1) % 6
        ativo = (
            self._falando
            or self._avatar.animando_rapido
            or self._nivel_exibido > 0.02
            or self._estado in ("THINKING", "LISTENING")
            or self._crt_glitch
            or self._crt_interferencia > 0.02
        )
        if piscou or (self._paint_tick % 2 == 0 if ativo else self._paint_tick % 3 == 0):
            if self._na_tela():
                self.update()

    def _cores_estado(self) -> tuple[QColor, QColor]:
        if self._mudo:
            return qcol(PRI_DIM, 150), qcol(PRI_DIM, 120)
        if self._falando:
            return qcol(PRI), qcol(CYAN_SOFT)
        if self._estado == "THINKING":
            return qcol(PRI), qcol(AMBER)
        if self._estado == "LISTENING":
            return qcol(PRI), qcol(GREEN)
        if self._estado == "LISTENING_IDLE":
            return qcol(PRI), qcol(GREEN, 160)
        return qcol(PRI), qcol(PRI_DIM)

    def _desenhar_moldura_tatica(
        self, p: QPainter, cx: float, cy: float, r: float, w: float, h: float
    ) -> None:
        if w > 60 and h > 60:
            margem, braco = min(w, h) * 0.04, min(w, h) * 0.055
            p.setPen(QPen(qcol(PRI_DIM, 130), 1.3))
            for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
                bx = (w / 2.0) + sx * (w / 2.0 - margem)
                by = (h / 2.0) + sy * (h / 2.0 - margem)
                p.drawLine(QLineF(bx, by, bx - sx * braco, by))
                p.drawLine(QLineF(bx, by, bx, by - sy * braco))

        p.setPen(QPen(qcol(PRI_DIM, 45), 1))
        gap = r * 0.86 if self._modo_hud == "avatar" else r * 0.65
        p.drawLine(QLineF(0, cy, cx - gap, cy))
        p.drawLine(QLineF(cx + gap, cy, w, cy))
        p.drawLine(QLineF(cx, 0, cx, cy - gap))
        p.drawLine(QLineF(cx, cy + gap, cx, h))

    def _desenhar_nucleo(
        self, p: QPainter, cx: float, cy: float, r: float, w: float, h: float, glitch: bool
    ) -> None:
        main, acc = self._cores_estado()
        amp = self._nivel_exibido
        t = self._fase_nucleo
        vivo = (self._falando or self._estado == "LISTENING" or amp > 0.04) and not self._mudo

        p.setBrush(Qt.BrushStyle.NoBrush)

        # 1. Aura radial translúcida (alpha direto para funcionar sobre fundo 0.75)
        fator = 1.0 + 0.50 * amp + (0.18 if self._falando else 0.0)
        p.setPen(Qt.PenStyle.NoPen)
        for raio_f, alpha_base in ((0.72, 68), (0.36, 85)):
            gr = r * raio_f
            grad = QRadialGradient(cx, cy, gr)
            a0 = min(220, int(alpha_base * fator))
            grad.setColorAt(0.00, QColor(main.red(), main.green(), main.blue(), a0))
            grad.setColorAt(0.50, QColor(main.red(), main.green(), main.blue(), int(a0 * 0.42)))
            grad.setColorAt(1.00, QColor(0, 0, 0, 0))
            p.setBrush(QBrush(grad))
            p.drawEllipse(QRectF(cx - gr, cy - gr, gr * 2, gr * 2))
        p.setBrush(Qt.BrushStyle.NoBrush)

        # 2. Cantoneiras táticas no canvas
        if w > 60 and h > 60:
            margem, braco = min(w, h) * 0.04, min(w, h) * 0.055
            p.setPen(QPen(qcol(PRI_DIM, 130), 1.3))
            for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
                bx = (w / 2.0) + sx * (w / 2.0 - margem)
                by = (h / 2.0) + sy * (h / 2.0 - margem)
                p.drawLine(QLineF(bx, by, bx - sx * braco, by))
                p.drawLine(QLineF(bx, by, bx, by - sy * braco))

        # 3. Mira interrompida no núcleo
        p.setPen(QPen(qcol(PRI_DIM, 45), 1))
        gap = r * 0.65
        p.drawLine(QLineF(0, cy, cx - gap, cy))
        p.drawLine(QLineF(cx + gap, cy, w, cy))
        p.drawLine(QLineF(cx, 0, cx, cy - gap))
        p.drawLine(QLineF(cx, cy + gap, cx, h))

        # 4. Círculos externos + 72 graduações
        for rr, alfa in ((1.00, 90), (0.93, 45)):
            rad = r * rr
            p.setPen(QPen(QColor(main.red(), main.green(), main.blue(), alfa), 1))
            p.drawEllipse(QRectF(cx - rad, cy - rad, rad * 2, rad * 2))

        maiores, menores = [], []
        for i in range(72):
            ang = math.radians(i * 5.0)
            ca, sa = math.cos(ang), math.sin(ang)
            if i % 3 == 0:
                maiores.append(
                    QLineF(cx + ca * r * 0.885, cy + sa * r * 0.885, cx + ca * r * 0.985, cy + sa * r * 0.985)
                )
            else:
                menores.append(
                    QLineF(cx + ca * r * 0.945, cy + sa * r * 0.945, cx + ca * r * 0.985, cy + sa * r * 0.985)
                )
        p.setPen(QPen(QColor(main.red(), main.green(), main.blue(), 110), 1.3))
        p.drawLines(maiores)
        p.setPen(QPen(QColor(main.red(), main.green(), main.blue(), 50), 1))
        p.drawLines(menores)

        # 5. Arcos giratórios por estado
        vel = 1.0 + (1.8 if self._estado == "THINKING" else 0.0) + (1.2 if self._falando else 0.0)
        arcos = (
            (0.955, 118, 2, +1, acc, 190, 2.0),
            (0.845, 82, 3, -1, main, 105, 1.3),
            (0.760, 150, 1, +1, acc, 125, 1.6),
            (0.660, 64, 4, -1, main, 75, 1.1),
            (0.545, 128, 2, +1, main, 85, 1.2),
        )
        for k, (rr, span, qtd, direcao, cor, alfa, esp) in enumerate(arcos):
            rad = r * rr
            p.setPen(QPen(QColor(cor.red(), cor.green(), cor.blue(), alfa), esp))
            caixa = QRectF(cx - rad, cy - rad, rad * 2, rad * 2)
            base = (t * vel * (9 + k * 6) * direcao) % 360.0
            for seg in range(qtd):
                p.drawArc(caixa, int((base + seg * (360.0 / qtd)) * 16), int(span * 16))

        # 6. Anel de espectro de voz (60 barras)
        ring = r * 0.415
        barras = []
        for i in range(60):
            ang = math.radians(i * 6.0)
            ca, sa = math.cos(ang), math.sin(ang)
            ond = 0.5 + 0.5 * math.sin(t * 2.4 + i * 0.42)
            repouso = 0.018 + 0.012 * math.sin(t * 1.2 + i * 0.7)
            alt = r * (repouso + (amp * 0.20 * ond if vivo else 0.0))
            barras.append(QLineF(cx + ca * ring, cy + sa * ring, cx + ca * (ring + alt), cy + sa * (ring + alt)))
        cor_spec = acc if vivo else main
        p.setPen(QPen(QColor(cor_spec.red(), cor_spec.green(), cor_spec.blue(), int(70 + 150 * amp)), 1.6))
        p.drawLines(barras)

        # 7. Anel interno + nome "LAIN"
        interno = r * 0.355
        p.setPen(QPen(QColor(acc.red(), acc.green(), acc.blue(), int(85 + 135 * amp)), 1.5))
        p.drawEllipse(QRectF(cx - interno, cy - interno, interno * 2, interno * 2))

        espaco = max(1.5, r * 0.022)
        fsz = max(10, int(r * 0.115))
        fonte = QFont("Courier New", fsz, QFont.Weight.Bold)
        fonte.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, espaco)
        p.setFont(fonte)
        cor_txt = qcol(ACC if glitch else WHITE, int(175 + 80 * min(1.0, amp * 1.8)))
        p.setPen(QPen(cor_txt, 1))
        dx_glitch = 2.0 if glitch else 0.0
        p.drawText(QRectF(cx - r + dx_glitch, cy - fsz, r * 2, fsz * 2), Qt.AlignmentFlag.AlignCenter, "LAIN")

        if glitch:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(qcol(ACC, 55)))
            p.drawRect(QRectF(cx - r * 0.75, cy - r * 0.22, r * 1.5, 3.0))
            p.drawRect(QRectF(cx - r * 0.60, cy + r * 0.18, r * 1.2, 2.0))

    def paintEvent(self, _evento) -> None:  # type: ignore[override]
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height()
        chave_grade = (w, h)
        if self._grade_cache is None or self._grade_chave != chave_grade:
            self._grade_cache = self._criar_grade(w, h)
            self._grade_chave = chave_grade
        p.drawPixmap(0, 0, self._grade_cache)

        sy_status = h * 0.80
        banda_t = 14.0
        banda_h = max(80.0, sy_status - 14.0 - banda_t)
        r = min(w * (0.44 if self._modo_hud == "avatar" else 0.40), banda_h / 2.0)
        cx = (w / 2.0) + self._cursor_x * 4.0
        cy = banda_t + banda_h / 2.0 + self._cursor_y * 3.0

        glitch = self._crt_glitch
        interferencia = self._crt_interferencia

        if self._modo_hud == "avatar":
            self._desenhar_moldura_tatica(p, cx, cy, r, float(w), banda_h)
            main, acc = self._cores_estado()
            self._avatar.desenhar(
                p,
                cx,
                cy,
                r,
                main,
                acc,
                glitch=glitch,
                interferencia=interferencia,
            )
        else:
            self._desenhar_nucleo(p, cx, cy, r, float(w), banda_h, glitch)

        p.setPen(QPen(qcol(PRI_DIM, 130), 1))
        p.setFont(QFont("Courier New", 7, QFont.Weight.Bold))
        p.drawText(
            QRectF(24, 22, 160, 14),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
            "L-07 // NAVI",
        )
        p.drawText(
            QRectF(max(24, w - 184), 22, 160, 14),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop,
            "WIRED // LOCAL",
        )

        # Texto de status
        if self._mudo:
            txt, cor = "⊘  VOZ SILENCIADA", qcol(PRI_DIM)
        elif self._falando:
            txt, cor = "●  FALANDO", qcol(PRI)
        elif self._estado == "LISTENING":
            simb = "●" if self._piscar else "○"
            txt, cor = f"{simb}  OUVINDO", qcol(GREEN)
        elif self._estado == "LISTENING_IDLE":
            simb = "●" if self._piscar else "○"
            txt, cor = f"{simb}  ESCUTANDO", qcol(GREEN)
        elif self._estado == "THINKING":
            simb = "◈" if self._piscar else "◇"
            txt, cor = f"{simb}  PENSANDO", qcol(AMBER)
        else:
            simb = "●" if self._piscar else "○"
            txt, cor = f"{simb}  CONECTADA", qcol(PRI)

        p.setPen(QPen(cor, 1))
        p.setFont(QFont("Consolas", 10, QFont.Weight.Bold))
        p.drawText(QRectF(0, sy_status, w, 24), Qt.AlignmentFlag.AlignCenter, txt)

        # Waveform de 36 barras
        wy = sy_status + 28.0
        n_barras, bw = 36, max(5, min(8, int((w * 0.72) / 36)))
        wx0 = (w - n_barras * bw) / 2.0
        amp = self._nivel_exibido
        meio = (n_barras - 1) / 2.0
        p.setPen(Qt.PenStyle.NoPen)
        for i in range(n_barras):
            if self._mudo and self._estado != "LISTENING":
                alt, cl = 2, qcol(PRI_DIM, 90)
            else:
                env = (1.0 - abs(i - meio) / meio) ** 0.7
                brilho = 0.55 + 0.45 * math.sin(self._tick * 0.18 + i * 0.7)
                repouso = 3.0 + 2.0 * math.sin(self._tick * 0.09 + i * 0.6)
                alt = int(max(2, min(24, repouso + amp * 22.0 * env * brilho)))
                if amp > 0.05:
                    base_c = GREEN if self._estado == "LISTENING" else PRI
                    cl = qcol(base_c, 230 if alt > 12 else 155)
                else:
                    cl = qcol(PRI_DIM, 95)
            p.setBrush(QBrush(cl))
            p.drawRoundedRect(QRectF(wx0 + i * bw, wy + 20 - alt, bw - 2, alt), 1.5, 1.5)

        p.end()


class LogWidget(QTextEdit):
    """Painel de registro da conversa com fundo translúcido e limite de blocos."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.document().setMaximumBlockCount(600)
        self.viewport().setAutoFillBackground(False)
        self.setFont(QFont("Consolas", 9))
        self.setStyleSheet(
            f"""
            QTextEdit {{
                background: {LOG_RGBA};
                color: {TEXT};
                border: 1px solid {BORDER};
                border-radius: 6px;
                padding: 8px;
                selection-background-color: {PRI_GHO};
            }}
            QScrollBar:vertical {{
                background: transparent;
                width: 7px;
                border: none;
            }}
            QScrollBar::handle:vertical {{
                background: {BORDER_B};
                border-radius: 3px;
                min-height: 20px;
            }}
            """
        )
        self._cores = {
            "voce": qcol(TEXT_MED),
            "lain": qcol(PRI),
            "sys": qcol(PRI_DIM),
            "erro": qcol(ACC_SOFT),
        }

    def _inserir(self, texto: str, cor: QColor) -> None:
        cur = self.textCursor()
        cur.movePosition(QTextCursor.MoveOperation.End)
        fmt = cur.charFormat()
        fmt.setForeground(QBrush(cor))
        cur.insertText(texto, fmt)
        self.setTextCursor(cur)
        self.ensureCursorVisible()

    def adicionar_linha(self, prefixo: str, texto: str, tag: str = "sys") -> None:
        cor = self._cores.get(tag, qcol(TEXT))
        if prefixo:
            self._inserir(f"{prefixo}{texto}\n", cor)
        else:
            self._inserir(f"{texto}\n", cor)

    def iniciar_stream_lain(self) -> None:
        self._inserir("Lain > ", self._cores["lain"])

    def anexar_trecho_lain(self, trecho: str) -> None:
        self._inserir(trecho, self._cores["lain"])

    def finalizar_stream_lain(self) -> None:
        self._inserir("\n", self._cores["lain"])


class ConfirmBanner(QWidget):
    """Card translúcido de confirmação com foco padrão seguro em CANCELAR."""

    decidido = pyqtSignal(str)  # "confirmada_teclado" ou "cancelada"
    LARGURA = 420

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFixedWidth(self.LARGURA)
        self.setStyleSheet(
            f"""
            ConfirmBanner {{
                background: {BANNER_RGBA};
                border: 1px solid {BORDER_ACC};
                border-radius: 8px;
            }}
            """
        )

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 14)
        lay.setSpacing(8)

        self._hdr = QLabel("⚠  CONFIRMAR AÇÃO")
        self._hdr.setFont(QFont("Courier New", 10, QFont.Weight.Bold))
        self._hdr.setStyleSheet(f"color: {ACC_SOFT}; background: transparent;")
        lay.addWidget(self._hdr)

        self._titulo = QLabel("")
        self._titulo.setWordWrap(True)
        self._titulo.setFont(QFont("Consolas", 10, QFont.Weight.Bold))
        self._titulo.setStyleSheet(f"color: {TEXT}; background: transparent;")
        lay.addWidget(self._titulo)

        self._detalhe = QLabel("")
        self._detalhe.setWordWrap(True)
        self._detalhe.setFont(QFont("Consolas", 8))
        self._detalhe.setStyleSheet(f"color: {TEXT_MED}; background: transparent;")
        lay.addWidget(self._detalhe)

        linha = QHBoxLayout()
        linha.setSpacing(8)

        self._btn_sim = QPushButton("▸  CONFIRMAR")
        self._btn_sim.setFixedHeight(32)
        self._btn_sim.setFont(QFont("Courier New", 9, QFont.Weight.Bold))
        self._btn_sim.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_sim.setStyleSheet(
            f"""
            QPushButton {{
                background: transparent; color: {PRI};
                border: 1px solid {BORDER_B}; border-radius: 4px;
            }}
            QPushButton:hover {{ background: {HOVER_PRI_RGBA}; border-color: {PRI}; color: {WHITE}; }}
            """
        )
        self._btn_sim.clicked.connect(lambda: self.decidido.emit("confirmada_teclado"))
        linha.addWidget(self._btn_sim)

        self._btn_nao = QPushButton("CANCELAR")
        self._btn_nao.setFixedHeight(32)
        self._btn_nao.setFont(QFont("Courier New", 9, QFont.Weight.Bold))
        self._btn_nao.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_nao.setStyleSheet(
            f"""
            QPushButton {{
                background: transparent; color: {ACC_SOFT};
                border: 1px solid {BORDER_ACC}; border-radius: 4px;
            }}
            QPushButton:hover {{ background: {HOVER_ACC_RGBA}; color: {WHITE}; }}
            """
        )
        self._btn_nao.clicked.connect(lambda: self.decidido.emit("cancelada"))
        linha.addWidget(self._btn_nao)
        lay.addLayout(linha)

        self._btn_nao.setDefault(True)
        self.hide()

    def mostrar(self, titulo: str, detalhe: str, modo_voz: bool = False) -> None:
        self._titulo.setText(titulo)
        if modo_voz:
            dica = "Diga sim ou não — ou clique abaixo"
            self._detalhe.setText(f"{detalhe}\n{dica}".strip() if detalhe else dica)
        else:
            self._detalhe.setText(detalhe)
        self._detalhe.setVisible(bool(self._detalhe.text()))
        self.adjustSize()
        self._centralizar()
        self.show()
        self.raise_()
        self._btn_nao.setDefault(True)
        self._btn_nao.setFocus()

    def _centralizar(self) -> None:
        pai = self.parentWidget()
        if pai is None:
            return
        x = max(12, (pai.width() - self.width()) // 2)
        y = max(12, (pai.height() - self.height()) // 2)
        self.move(x, y)


class JanelaLain(QMainWindow):
    """Janela principal translúcida (0.75) integrada ao núcleo da Lain."""

    _sig_log = pyqtSignal(str, str, str)
    _sig_estado = pyqtSignal(str)
    _sig_nivel_audio = pyqtSignal(float)
    _sig_envelope_fala = pyqtSignal(object)
    _sig_visemas_fala = pyqtSignal(object)
    _sig_fala_fim = pyqtSignal()
    _sig_escuta_fala_completa = pyqtSignal(object)
    _sig_escuta_estado_fala = pyqtSignal(bool)
    _sig_escuta_erro = pyqtSignal(str)
    _sig_stream_inicio = pyqtSignal()
    _sig_stream_trecho = pyqtSignal(str)
    _sig_stream_fim = pyqtSignal()
    _sig_confirmar_abrir = pyqtSignal(str, str, bool)
    _sig_confirmar_fechar = pyqtSignal()
    _sig_turno_concluido = pyqtSignal()
    _sig_sair = pyqtSignal()

    def __init__(
        self,
        *,
        modelo: str = MODELO,
        sem_voz: bool = False,
        sem_microfone: bool = False,
        enter_manual: bool = False,
        debug_mic: bool = False,
        modelo_whisper: str = MODELO_WHISPER,
        usar_exemplos_fixos: bool = False,
        debug_exemplos: bool = False,
        mostrar_tempos: bool = False,
        maos_livres: bool = True,
        memoria: GerenciadorMemoria | None = None,
    ) -> None:
        super().__init__()
        self._modelo = modelo
        self._modelo_whisper = modelo_whisper
        self._usar_exemplos_fixos = usar_exemplos_fixos
        self._debug_exemplos = debug_exemplos
        self._mostrar_tempos = mostrar_tempos
        self._maos_livres_desejado = bool(maos_livres)

        self._ocupado = False
        self._cancelar_turno = threading.Event()
        self._evento_parar_mic: threading.Event | None = None
        self._evento_confirmacao: threading.Event | None = None
        self._decisao_confirmacao = "cancelada"
        self._confirmacao_local_cb: Callable[[str], None] | None = None
        self._filtro_eco = FiltroEco()
        self._escuta: EscutaContinua | None = None
        self._aguardando_voz_confirmacao = False
        self._aguardando_despacho_escuta = False
        self._fila_audio_confirmacao: queue.Queue[object] = queue.Queue()
        self._turno_lock = threading.Lock()
        self._jitter_x = 0
        self._jitter_y = 0

        self.setWindowTitle("LAIN // LAYER 07")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMinimumSize(860, 540)
        self.resize(1120, 700)

        self._montar_interface()
        self._conectar_sinais()
        self._registrar_atalhos()

        self._voz = GerenciadorVoz(
            ativo=not sem_voz,
            on_fala_inicio=self._on_voz_inicio,
            on_fala_fim=self._on_voz_fim,
            on_fala_audio=self._filtro_eco.registrar_saida,
            on_fala_frase=self._on_voz_frase,
        )
        self._memoria = memoria if memoria is not None else GerenciadorMemoria()
        self._microfone = GerenciadorMicrofone(
            ativo=not sem_microfone,
            parada_automatica=not enter_manual,
            debug_mic=debug_mic,
            modelo_whisper=modelo_whisper,
        )

        self._voz.iniciar()
        self._memoria.iniciar()
        self._microfone.iniciar()

        self._historico = self._memoria.carregar_ultimas_mensagens()
        self._log.adicionar_linha("", "[wired] conectando à Wired... protocolo 7 ok", "sys")
        if self._historico:
            self._log.adicionar_linha(
                "",
                f"[memória] {len(self._historico)} mensagens recentes recarregadas.",
                "sys",
            )
        if self._maos_livres_desejado and self._microfone.disponivel:
            self._iniciar_escuta_continua(silencioso=False)
        else:
            self._atualizar_botoes()

        self._coletor_telemetria = ColetorTelemetria()
        self._coletor_telemetria.iniciar()
        self._telemetria_timer = QTimer(self)
        self._telemetria_timer.timeout.connect(self._atualizar_telemetria)
        self._telemetria_timer.start(2000)
        self._atualizar_telemetria(forcar=True)
        self._atualizar_badges_telemetria()
        self._sincronizar_gavetas()

        self._relogio_timer = QTimer(self)
        self._relogio_timer.timeout.connect(self._atualizar_relogio)
        self._relogio_timer.start(1000)
        self._atualizar_relogio()

    def _montar_interface(self) -> None:
        raiz = _FundoTranslucido(self, on_resize=self._sincronizar_geometria_crt)
        self._raiz = raiz
        self.setCentralWidget(raiz)

        w0 = max(1, self.width())
        h0 = max(1, self.height())
        conteudo = QWidget(raiz)
        conteudo.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        conteudo.setGeometry(0, 0, w0, h0)
        self._conteudo_ui = conteudo

        layout_raiz = QVBoxLayout(conteudo)
        layout_raiz.setContentsMargins(0, 0, 0, 0)
        layout_raiz.setSpacing(0)

        layout_raiz.addWidget(self._construir_cabecalho())

        corpo = QHBoxLayout()
        corpo.setContentsMargins(0, 0, 0, 0)
        corpo.setSpacing(0)

        self._painel_esq = PainelTelemetria()
        self._painel_esq.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._hud = HudCanvas()
        self._banner = ConfirmBanner(self._hud)
        corpo.addWidget(self._painel_esq, stretch=0)
        corpo.addWidget(self._hud, stretch=1)
        corpo.addWidget(self._construir_painel_direito(), stretch=0)

        layout_raiz.addLayout(corpo, stretch=1)
        layout_raiz.addWidget(self._construir_rodape())

        self._gaveta_memoria = GavetaMemoria(
            conteudo,
            on_adicionar=self._adicionar_fato_gui,
            on_remover=self._remover_fato_gui,
            on_apagar_tudo=self._solicitar_apagar_memoria,
            on_fechar=self._fechar_gavetas,
        )
        self._gaveta_memoria.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._gaveta_controles = GavetaControles(
            conteudo,
            on_maos_livres=self._alternar_maos_livres,
            on_mudo=self._alternar_mudo,
            on_modo_hud=self._alternar_modo_hud,
            on_telemetria=self._alternar_telemetria,
            on_scanline=self._alternar_scanline,
            on_tempos=self._alternar_tempos,
            on_limpar_log=self._limpar_registro,
            on_tela_cheia=self._alternar_tela_cheia,
            on_fechar=self._fechar_gavetas,
        )
        self._gaveta_controles.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

        self._overlay_crt = OverlayTvCrt(raiz, on_sinal=self._on_sinal_crt)
        self._hud.estado_mudou.connect(self._overlay_crt.definir_estado)
        self._overlay_crt.definir_estado(self._hud.estado)
        self._overlay_crt.setGeometry(0, 0, w0, h0)
        self._overlay_crt.raise_()

    def _construir_cabecalho(self) -> QWidget:
        w = QWidget()
        w.setFixedHeight(52)
        w.setStyleSheet(
            f"background: {PANEL_RGBA}; border-bottom: 1px solid {BORDER_B};"
        )
        lay = QHBoxLayout(w)
        lay.setContentsMargins(14, 0, 16, 0)
        lay.setSpacing(6)

        badge = QLabel("WIRED 07")
        badge.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        badge.setStyleSheet(f"color: {PRI_DIM}; background: transparent; letter-spacing: 1px;")
        lay.addWidget(badge)

        estilo_gaveta_btn = f"""
            QPushButton {{
                background: {PANEL2_RGBA}; color: {TEXT_MED};
                border: 1px solid {BORDER}; border-radius: 5px; padding: 0 8px;
            }}
            QPushButton:hover {{ color: {PRI}; border-color: {PRI_DIM}; }}
            QPushButton:checked {{
                color: {PRI}; border-color: {PRI};
                background: {CHECKED_PRI_RGBA};
            }}
        """
        self._btn_gaveta_mem = QPushButton("🧠 MEM")
        self._btn_gaveta_mem.setFixedHeight(28)
        self._btn_gaveta_mem.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        self._btn_gaveta_mem.setCheckable(True)
        self._btn_gaveta_mem.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_gaveta_mem.setToolTip(f"Memória persistente (até {MAX_CARACTERES_FATO} chars/fato)")
        self._btn_gaveta_mem.setStyleSheet(estilo_gaveta_btn)
        self._btn_gaveta_mem.clicked.connect(self._alternar_gaveta_memoria)
        lay.addWidget(self._btn_gaveta_mem)

        self._btn_gaveta_ctrl = QPushButton("⚙")
        self._btn_gaveta_ctrl.setFixedSize(28, 28)
        self._btn_gaveta_ctrl.setFont(QFont("Segoe UI", 10))
        self._btn_gaveta_ctrl.setCheckable(True)
        self._btn_gaveta_ctrl.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_gaveta_ctrl.setToolTip("Controles do HUD")
        self._btn_gaveta_ctrl.setStyleSheet(estilo_gaveta_btn)
        self._btn_gaveta_ctrl.clicked.connect(self._alternar_gaveta_controles)
        lay.addWidget(self._btn_gaveta_ctrl)
        lay.addStretch()

        centro = QVBoxLayout()
        centro.setSpacing(1)
        titulo = QLabel("LAIN")
        titulo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        titulo.setFont(QFont("Segoe UI", 15, QFont.Weight.Bold))
        titulo.setStyleSheet(f"color: {PRI}; background: transparent; letter-spacing: 6px;")
        centro.addWidget(titulo)

        sub = QLabel(f"LAYER 07 // {self._modelo} · WHISPER {self._modelo_whisper}")
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setFont(QFont("Consolas", 7, QFont.Weight.Bold))
        sub.setStyleSheet(f"color: {PRI_DIM}; background: transparent; letter-spacing: 1.5px;")
        centro.addWidget(sub)
        lay.addLayout(centro)
        lay.addStretch()

        col_dir = QVBoxLayout()
        col_dir.setSpacing(1)
        self._lbl_relogio = QLabel("00:00:00")
        self._lbl_relogio.setFont(QFont("Consolas", 12, QFont.Weight.Bold))
        self._lbl_relogio.setStyleSheet(f"color: {PRI}; background: transparent;")
        self._lbl_relogio.setAlignment(Qt.AlignmentFlag.AlignRight)
        col_dir.addWidget(self._lbl_relogio)

        self._lbl_data = QLabel("")
        self._lbl_data.setFont(QFont("Consolas", 7))
        self._lbl_data.setStyleSheet(f"color: {TEXT_DIM}; background: transparent;")
        self._lbl_data.setAlignment(Qt.AlignmentFlag.AlignRight)
        col_dir.addWidget(self._lbl_data)
        lay.addLayout(col_dir)
        return w

    def _construir_painel_direito(self) -> QWidget:
        w = QWidget()
        w.setFixedWidth(360)
        w.setStyleSheet(f"background: {PANEL_RGBA}; border-left: 1px solid {BORDER};")
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        lbl_reg = QLabel("▸ REGISTRO")
        lbl_reg.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        lbl_reg.setStyleSheet(f"color: {TEXT_MED}; background: transparent; letter-spacing: 1px;")
        lay.addWidget(lbl_reg)

        self._log = LogWidget()
        lay.addWidget(self._log, stretch=1)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet(f"color: {BORDER};")
        lay.addWidget(sep)

        lbl_in = QLabel("▸ ENTRADA")
        lbl_in.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        lbl_in.setStyleSheet(f"color: {TEXT_MED}; background: transparent; letter-spacing: 1px;")
        lay.addWidget(lbl_in)

        linha_input = QHBoxLayout()
        linha_input.setSpacing(6)
        self._input = QLineEdit()
        self._input.setPlaceholderText("Fale com a Lain ou digite /comando...")
        self._input.setFont(QFont("Segoe UI", 9))
        self._input.setFixedHeight(34)
        self._input.setStyleSheet(
            f"""
            QLineEdit {{
                background: {PANEL2_RGBA}; color: {TEXT};
                border: 1px solid {BORDER}; border-radius: 5px; padding: 4px 10px;
            }}
            QLineEdit:focus {{ border: 1px solid {PRI}; }}
            """
        )
        self._input.returnPressed.connect(self._enviar_texto)
        linha_input.addWidget(self._input, stretch=1)

        self._btn_enviar = QPushButton("▸")
        self._btn_enviar.setFixedSize(34, 34)
        self._btn_enviar.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
        self._btn_enviar.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_enviar.setStyleSheet(
            f"""
            QPushButton {{
                background: {PANEL2_RGBA}; color: {PRI};
                border: 1px solid {BORDER_B}; border-radius: 5px;
            }}
            QPushButton:hover {{ background: {HOVER_PRI_RGBA}; border-color: {PRI}; color: {WHITE}; }}
            """
        )
        self._btn_enviar.clicked.connect(self._enviar_texto)
        linha_input.addWidget(self._btn_enviar)
        lay.addLayout(linha_input)

        linha_ctrl = QHBoxLayout()
        linha_ctrl.setSpacing(6)

        self._btn_falar = QPushButton("🎙 FALAR [F2]")
        self._btn_falar.setFixedHeight(30)
        self._btn_falar.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        self._btn_falar.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_falar.setStyleSheet(
            f"""
            QPushButton {{
                background: {PANEL2_RGBA}; color: {GREEN};
                border: 1px solid {BORDER}; border-radius: 5px;
            }}
            QPushButton:hover {{ border-color: {GREEN}; color: {WHITE}; }}
            QPushButton:disabled {{ color: {TEXT_DIM}; }}
            """
        )
        self._btn_falar.clicked.connect(self._acionar_microfone)
        linha_ctrl.addWidget(self._btn_falar, stretch=1)

        self._btn_escuta = QPushButton("🎧 ESCUTA [F3]")
        self._btn_escuta.setCheckable(True)
        self._btn_escuta.setFixedHeight(30)
        self._btn_escuta.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        self._btn_escuta.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_escuta.setStyleSheet(
            f"""
            QPushButton {{
                background: {PANEL2_RGBA}; color: {TEXT_MED};
                border: 1px solid {BORDER}; border-radius: 5px;
            }}
            QPushButton:hover {{ border-color: {GREEN}; color: {WHITE}; }}
            QPushButton:checked {{
                background: {CHECKED_GREEN_RGBA}; color: {GREEN};
                border: 1px solid {GREEN};
            }}
            QPushButton:disabled {{ color: {TEXT_DIM}; }}
            """
        )
        self._btn_escuta.clicked.connect(self._alternar_maos_livres)
        linha_ctrl.addWidget(self._btn_escuta, stretch=1)

        lay.addLayout(linha_ctrl)

        linha_ctrl2 = QHBoxLayout()
        linha_ctrl2.setSpacing(6)

        self._btn_parar = QPushButton("✋ PARAR [ESC]")
        self._btn_parar.setFixedHeight(30)
        self._btn_parar.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        self._btn_parar.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_parar.setStyleSheet(
            f"""
            QPushButton {{
                background: {PANEL2_RGBA}; color: {ACC_SOFT};
                border: 1px solid {BORDER}; border-radius: 5px;
            }}
            QPushButton:hover {{ border-color: {ACC}; color: {WHITE}; }}
            """
        )
        self._btn_parar.clicked.connect(self._interromper_turno)
        linha_ctrl2.addWidget(self._btn_parar, stretch=1)

        self._btn_mudo = QPushButton("🔊 VOZ [F4]")
        self._btn_mudo.setFixedHeight(30)
        self._btn_mudo.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        self._btn_mudo.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_mudo.setStyleSheet(
            f"""
            QPushButton {{
                background: {PANEL2_RGBA}; color: {PRI};
                border: 1px solid {BORDER}; border-radius: 5px; padding: 0 8px;
            }}
            QPushButton:hover {{ border-color: {PRI}; color: {WHITE}; }}
            """
        )
        self._btn_mudo.clicked.connect(self._alternar_mudo)
        linha_ctrl2.addWidget(self._btn_mudo, stretch=1)

        lay.addLayout(linha_ctrl2)
        return w

    def _construir_rodape(self) -> QWidget:
        w = QWidget()
        w.setFixedHeight(22)
        w.setStyleSheet(f"background: {PANEL_RGBA}; border-top: 1px solid {BORDER};")
        lay = QHBoxLayout(w)
        lay.setContentsMargins(14, 0, 14, 0)

        esq = QLabel(
            "[F2] Falar  ·  [F3] Mãos-livres  ·  [F4] Mudo  ·  [F5] Telemetria  ·  [F6] Avatar  ·  [ESC] Parar  ·  [F11] Tela cheia"
        )
        esq.setFont(QFont("Courier New", 7))
        esq.setStyleSheet(f"color: {TEXT_MED}; background: transparent;")
        lay.addWidget(esq)
        lay.addStretch()

        dir_lbl = QLabel(f"OPACIDADE {OPACIDADE_FUNDO:.2f}  ·  WIRED")
        dir_lbl.setFont(QFont("Courier New", 7))
        dir_lbl.setStyleSheet(f"color: {PRI_DIM}; background: transparent;")
        lay.addWidget(dir_lbl)
        return w

    def _conectar_sinais(self) -> None:
        self._sig_log.connect(self._log.adicionar_linha)
        self._sig_estado.connect(self._definir_estado_hud)
        self._sig_nivel_audio.connect(self._hud.set_audio_level)
        self._sig_envelope_fala.connect(self._on_envelope_fala_ui)
        self._sig_visemas_fala.connect(self._on_visemas_fala_ui)
        self._sig_fala_fim.connect(self._on_fala_fim_ui)
        self._sig_escuta_fala_completa.connect(self._processar_audio_maos_livres)
        self._sig_escuta_estado_fala.connect(self._on_escuta_estado_fala)
        self._sig_escuta_erro.connect(self._on_escuta_erro)
        self._sig_stream_inicio.connect(self._log.iniciar_stream_lain)
        self._sig_stream_trecho.connect(self._log.anexar_trecho_lain)
        self._sig_stream_fim.connect(self._log.finalizar_stream_lain)
        self._sig_confirmar_abrir.connect(self._banner.mostrar)
        self._sig_confirmar_fechar.connect(self._banner.hide)
        self._banner.decidido.connect(self._on_banner_decidido)
        self._hud.clicado.connect(self._fechar_gavetas)
        self._sig_turno_concluido.connect(self._finalizar_turno_ui)
        self._sig_sair.connect(self.close)

    def _registrar_atalhos(self) -> None:
        QShortcut(QKeySequence("F2"), self, activated=self._acionar_microfone)
        QShortcut(QKeySequence("F3"), self, activated=self._alternar_maos_livres)
        QShortcut(QKeySequence("F4"), self, activated=self._alternar_mudo)
        QShortcut(QKeySequence("F5"), self, activated=self._alternar_telemetria)
        QShortcut(QKeySequence("F6"), self, activated=self._alternar_modo_hud)
        QShortcut(QKeySequence("Escape"), self, activated=self._interromper_turno)
        QShortcut(QKeySequence("F11"), self, activated=self._alternar_tela_cheia)

    def _sincronizar_geometria_crt(self) -> None:
        if not hasattr(self, "_raiz"):
            return
        w = max(1, self._raiz.width())
        h = max(1, self._raiz.height())
        if hasattr(self, "_conteudo_ui"):
            self._conteudo_ui.setGeometry(self._jitter_x, self._jitter_y, w, h)
        if hasattr(self, "_overlay_crt"):
            self._overlay_crt.setGeometry(0, 0, w, h)
            self._overlay_crt.raise_()
        if self._banner.isVisible():
            self._banner._centralizar()
        if self._gaveta_memoria.isVisible():
            self._posicionar_gaveta(self._gaveta_memoria, self._btn_gaveta_mem)
        if self._gaveta_controles.isVisible():
            self._posicionar_gaveta(self._gaveta_controles, self._btn_gaveta_ctrl)

    def _on_sinal_crt(
        self, jx: int, jy: int, glitch: bool, interferencia: float
    ) -> None:
        if hasattr(self, "_overlay_crt") and not self._overlay_crt.ativo:
            jx, jy, glitch, interferencia = 0, 0, False, 0.0
        if jx != self._jitter_x or jy != self._jitter_y:
            self._jitter_x = jx
            self._jitter_y = jy
            if hasattr(self, "_conteudo_ui"):
                self._conteudo_ui.move(jx, jy)
        if hasattr(self, "_hud"):
            self._hud.definir_sinal_crt(glitch, interferencia)

    def resizeEvent(self, evento) -> None:  # type: ignore[override]
        super().resizeEvent(evento)
        self._sincronizar_geometria_crt()

    def _atualizar_relogio(self) -> None:
        self._lbl_relogio.setText(time.strftime("%H:%M:%S"))
        self._lbl_data.setText(time.strftime("%a %d %b %Y"))

    def _atualizar_botoes(self) -> None:
        pode_enviar = not self._ocupado
        self._input.setEnabled(pode_enviar)
        self._btn_enviar.setEnabled(pode_enviar)
        mic_ok = self._microfone.disponivel
        escuta_ativa = self._escuta is not None and self._escuta.ativo
        self._btn_falar.setEnabled(
            mic_ok and not escuta_ativa and (not self._ocupado or self._evento_parar_mic is not None)
        )
        self._btn_escuta.setEnabled(mic_ok)
        self._btn_escuta.blockSignals(True)
        self._btn_escuta.setChecked(escuta_ativa)
        self._btn_escuta.setText("🎧 ESCUTA ON [F3]" if escuta_ativa else "🎧 ESCUTA [F3]")
        self._btn_escuta.blockSignals(False)
        if not self._voz.ativo:
            self._btn_mudo.setText("🔇 OFF")
            self._btn_mudo.setEnabled(False)
        self._atualizar_badges_telemetria()
        self._sincronizar_gavetas()

    def _alternar_tela_cheia(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()
        self._sincronizar_gavetas()

    def _alternar_mudo(self) -> None:
        if not self._voz.ativo:
            self._log.adicionar_linha("", "[voz] Voz desativada por --sem-voz.", "sys")
            return
        mudo = self._voz.alternar_mudo()
        self._hud.definir_mudo(mudo)
        if mudo:
            self._btn_mudo.setText("🔇 MUDO [F4]")
            self._log.adicionar_linha("", "[voz] Voz silenciada. Use F4 ou /mudo para reativar.", "sys")
        else:
            self._btn_mudo.setText("🔊 VOZ [F4]")
            self._log.adicionar_linha("", "[voz] Voz reativada.", "sys")
        self._atualizar_badges_telemetria()
        self._sincronizar_gavetas()

    def _definir_estado_hud(self, estado: str) -> None:
        self._hud.definir_estado(estado)
        self._atualizar_badges_telemetria()

    def _on_envelope_fala_ui(self, envelope: object) -> None:
        self._hud.push_envelope(envelope)  # type: ignore[arg-type]
        self._atualizar_badges_telemetria()

    def _on_voz_frase(self, samples: object, taxa: int, texto: str) -> None:
        trilha = gerar_trilha_visemas(samples, taxa, texto)
        if trilha:
            self._sig_visemas_fala.emit(trilha)

    def _on_visemas_fala_ui(self, quadros: object) -> None:
        self._hud.push_visemes(quadros)  # type: ignore[arg-type]
        self._atualizar_badges_telemetria()

    def _alternar_modo_hud(self) -> None:
        novo = "nucleo" if self._hud.modo_hud == "avatar" else "avatar"
        self._hud.definir_modo_hud(novo)
        self._sincronizar_gavetas()

    def _posicionar_gaveta(self, gaveta: QWidget, ancora: QWidget) -> None:
        gaveta.adjustSize()
        pos_x = ancora.mapTo(self._conteudo_ui, QPoint(0, 0)).x() - 4
        max_x = max(8, self._conteudo_ui.width() - gaveta.width() - 8)
        x = max(8, min(pos_x, max_x))
        gaveta.setGeometry(x, 54, gaveta.width(), gaveta.sizeHint().height())

    def _fechar_gavetas(self) -> None:
        self._gaveta_memoria.hide()
        self._gaveta_controles.hide()
        for btn in (self._btn_gaveta_mem, self._btn_gaveta_ctrl):
            btn.blockSignals(True)
            btn.setChecked(False)
            btn.blockSignals(False)

    def _alternar_gaveta_memoria(self, checked: bool) -> None:
        if checked:
            self._gaveta_controles.hide()
            self._btn_gaveta_ctrl.blockSignals(True)
            self._btn_gaveta_ctrl.setChecked(False)
            self._btn_gaveta_ctrl.blockSignals(False)
            self._recarregar_gaveta_memoria()
            self._posicionar_gaveta(self._gaveta_memoria, self._btn_gaveta_mem)
            self._gaveta_memoria.show()
            self._gaveta_memoria.raise_()
        else:
            self._gaveta_memoria.hide()

    def _alternar_gaveta_controles(self, checked: bool) -> None:
        if checked:
            self._gaveta_memoria.hide()
            self._btn_gaveta_mem.blockSignals(True)
            self._btn_gaveta_mem.setChecked(False)
            self._btn_gaveta_mem.blockSignals(False)
            self._sincronizar_gavetas()
            self._posicionar_gaveta(self._gaveta_controles, self._btn_gaveta_ctrl)
            self._gaveta_controles.show()
            self._gaveta_controles.raise_()
        else:
            self._gaveta_controles.hide()

    def _recarregar_gaveta_memoria(self, aviso: str = "") -> None:
        disp = self._memoria.disponivel
        fatos = self._memoria.listar_fatos() if disp else []
        self._gaveta_memoria.recarregar(fatos, disponivel=disp, max_fatos=MAX_FATOS, aviso=aviso)
        if self._gaveta_memoria.isVisible():
            self._posicionar_gaveta(self._gaveta_memoria, self._btn_gaveta_mem)
        self._atualizar_badges_telemetria()

    def _adicionar_fato_gui(self, texto: str) -> None:
        if not self._memoria.disponivel:
            self._recarregar_gaveta_memoria("Memória indisponível nesta sessão.")
            return
        try:
            fato = self._memoria.adicionar_fato(texto)
        except ErroValidacaoMemoria as erro:
            self._recarregar_gaveta_memoria(str(erro))
            return
        if fato is not None:
            self._log.adicionar_linha("", f"[memória] Fato salvo: {fato.texto}", "sys")
        self._recarregar_gaveta_memoria()

    def _remover_fato_gui(self, numero: int) -> None:
        if not self._memoria.disponivel:
            self._recarregar_gaveta_memoria("Memória indisponível nesta sessão.")
            return
        try:
            removido = self._memoria.remover_fato(numero)
        except ErroValidacaoMemoria as erro:
            self._recarregar_gaveta_memoria(str(erro))
            return
        if removido is not None:
            self._log.adicionar_linha("", f"[memória] Fato removido: {removido.texto}", "sys")
        self._recarregar_gaveta_memoria()

    def _solicitar_apagar_memoria(self) -> None:
        self._fechar_gavetas()
        if not self._memoria.disponivel:
            self._log.adicionar_linha("", "[memória] Memória indisponível nesta sessão.", "sys")
            return

        def _ao_confirmar(status: str) -> None:
            if status != "cancelada" and self._memoria.apagar_tudo():
                self._historico.clear()
                self._log.adicionar_linha(
                    "", "[memória] Toda a memória (histórico e fatos) foi apagada.", "sys"
                )
            else:
                self._log.adicionar_linha("", "[memória] Operação cancelada.", "sys")
            self._recarregar_gaveta_memoria()

        self._confirmacao_local_cb = _ao_confirmar
        self._banner.mostrar(
            "Apagar todo o histórico e fatos?",
            "Esta ação remove definitivamente os registros de memoria.db.",
            modo_voz=False,
        )

    def _alternar_telemetria(self) -> None:
        visivel = not self._painel_esq.isVisible()
        self._painel_esq.setVisible(visivel)
        if visivel:
            self._atualizar_telemetria(forcar=True)
        self._sincronizar_gavetas()

    def _alternar_scanline(self) -> None:
        novo = not self._overlay_crt.ativo
        self._overlay_crt.definir_ativo(novo)
        if novo:
            self._overlay_crt.raise_()
        else:
            self._on_sinal_crt(0, 0, False, 0.0)
        self._sincronizar_gavetas()

    def _alternar_tempos(self) -> None:
        self._mostrar_tempos = not self._mostrar_tempos
        estado_txt = "ativadas" if self._mostrar_tempos else "desativadas"
        self._log.adicionar_linha("", f"[tempos] Métricas de tempo {estado_txt}.", "sys")
        self._sincronizar_gavetas()

    def _limpar_registro(self) -> None:
        self._historico.clear()
        self._log.clear()
        self._log.adicionar_linha("", "[memória] Histórico da sessão limpo (banco preservado).", "sys")
        self._sincronizar_gavetas()

    def _atualizar_telemetria(self, *, forcar: bool = False) -> None:
        if not hasattr(self, "_coletor_telemetria"):
            return
        if not forcar and (
            self.isMinimized() or not self.isVisible() or not self._painel_esq.isVisible()
        ):
            return
        self._painel_esq.atualizar(self._coletor_telemetria.snapshot())

    def _atualizar_badges_telemetria(self) -> None:
        if not (
            hasattr(self, "_painel_esq")
            and hasattr(self, "_memoria")
            and hasattr(self, "_voz")
            and hasattr(self, "_microfone")
        ):
            return
        mem_disp = self._memoria.disponivel
        total_fatos = len(self._memoria.listar_fatos()) if mem_disp else 0
        self._painel_esq.atualizar_badges(
            estado=self._hud.estado,
            escuta_ativa=self._escuta is not None and self._escuta.ativo,
            mic_disponivel=self._microfone.disponivel,
            mudo=self._voz.ativo and self._hud._mudo,
            total_fatos=total_fatos,
            memoria_disponivel=mem_disp,
        )

    def _sincronizar_gavetas(self) -> None:
        if not (
            hasattr(self, "_gaveta_controles")
            and hasattr(self, "_voz")
            and hasattr(self, "_microfone")
        ):
            return
        self._gaveta_controles.sincronizar(
            escuta_ativa=self._escuta is not None and self._escuta.ativo,
            mic_disponivel=self._microfone.disponivel,
            mudo=self._voz.ativo and self._hud._mudo,
            voz_ativa=self._voz.ativo,
            modo_hud=self._hud.modo_hud,
            telemetria_visivel=self._painel_esq.isVisible(),
            scanline_ativo=self._overlay_crt.ativo if hasattr(self, "_overlay_crt") else True,
            tempos_ativo=self._mostrar_tempos,
            tela_cheia=self.isFullScreen(),
        )

    def _interromper_turno(self) -> None:
        self._fechar_gavetas()
        self._cancelar_turno.set()
        self._voz.parar()
        if self._evento_parar_mic is not None:
            self._evento_parar_mic.set()
        if self._banner.isVisible():
            self._on_banner_decidido("cancelada")

    def _finalizar_turno_ui(self) -> None:
        with self._turno_lock:
            self._ocupado = False
            self._aguardando_despacho_escuta = False
        self._evento_parar_mic = None
        if not self._hud._falando:
            self._hud.definir_estado(self._estado_ocioso())
        self._atualizar_botoes()
        self._input.setFocus()

    def _on_banner_decidido(self, status: str) -> None:
        self._banner.hide()
        cb = self._confirmacao_local_cb
        if cb is not None:
            self._confirmacao_local_cb = None
            cb(status)
            return
        self._decisao_confirmacao = status
        if self._evento_confirmacao is not None:
            self._evento_confirmacao.set()

    def _enviar_texto(self) -> None:
        if self._ocupado:
            return
        entrada = self._input.text().strip()
        if not entrada:
            return
        self._input.clear()

        if entrada.startswith("/"):
            self._tratar_comando_barra(entrada)
            return

        self._voz.parar()
        self._log.adicionar_linha("Você > ", entrada, "voce")
        self._iniciar_worker_texto(entrada, veio_por_voz=False)

    def _tratar_comando_barra(self, entrada: str) -> None:
        partes = entrada.split(maxsplit=1)
        cmd = partes[0].lower()
        arg = partes[1].strip() if len(partes) > 1 else ""

        if cmd == "/sair":
            self._log.adicionar_linha("Lain > ", "Até logo... a Wired continua aqui.", "lain")
            self.close()
            return
        if cmd == "/mudo":
            self._alternar_mudo()
            return
        if cmd == "/limpar":
            self._limpar_registro()
            return
        if cmd == "/lembrar":
            if not self._memoria.disponivel:
                self._log.adicionar_linha("", "[memória] Memória indisponível nesta sessão.", "sys")
                return
            try:
                fato = self._memoria.adicionar_fato(arg)
            except ErroValidacaoMemoria as erro:
                self._log.adicionar_linha("", f"[memória] {erro}", "sys")
                return
            if fato is not None:
                self._log.adicionar_linha("", f"[memória] Fato salvo: {fato.texto}", "sys")
            if self._gaveta_memoria.isVisible():
                self._recarregar_gaveta_memoria()
            else:
                self._atualizar_badges_telemetria()
            return
        if cmd == "/memorias":
            if not self._memoria.disponivel:
                self._log.adicionar_linha("", "[memória] Memória indisponível nesta sessão.", "sys")
                return
            fatos = self._memoria.listar_fatos()
            if not fatos:
                self._log.adicionar_linha("", "[memória] Nenhum fato salvo. Use /lembrar TEXTO.", "sys")
                return
            self._log.adicionar_linha("", f"[memória] Fatos salvos ({len(fatos)}/{MAX_FATOS}):", "sys")
            for idx, fato in enumerate(fatos, start=1):
                self._log.adicionar_linha("", f"  {idx}. {fato.texto}", "sys")
            return
        if cmd == "/esquecer":
            if not self._memoria.disponivel:
                self._log.adicionar_linha("", "[memória] Memória indisponível nesta sessão.", "sys")
                return
            if not arg or not arg.isascii() or not arg.isdigit():
                self._log.adicionar_linha("", "[memória] Uso: /esquecer <número>. Use /memorias.", "sys")
                return
            try:
                removido = self._memoria.remover_fato(int(arg))
            except ErroValidacaoMemoria as erro:
                self._log.adicionar_linha("", f"[memória] {erro}", "sys")
                return
            if removido is not None:
                self._log.adicionar_linha("", f"[memória] Fato removido: {removido.texto}", "sys")
            if self._gaveta_memoria.isVisible():
                self._recarregar_gaveta_memoria()
            else:
                self._atualizar_badges_telemetria()
            return
        if cmd == "/apagar_memoria":
            self._solicitar_apagar_memoria()
            return

        self._log.adicionar_linha(
            "",
            "[comando] Desconhecido. Use /lembrar, /memorias, /esquecer, /apagar_memoria, /mudo, /limpar ou /sair.",
            "sys",
        )

    def _estado_ocioso(self) -> str:
        if self._escuta is not None and self._escuta.ativo:
            return "LISTENING_IDLE"
        return "ONLINE"

    def _on_voz_inicio(self, env: tuple[float, ...]) -> None:
        self._filtro_eco.marcar_inicio_fala()
        self._sig_envelope_fala.emit(env)

    def _on_voz_fim(self) -> None:
        self._filtro_eco.marcar_fim_fala()
        self._sig_fala_fim.emit()

    def _on_fala_fim_ui(self) -> None:
        self._hud.limpar_envelope()
        if not self._ocupado and not self._aguardando_voz_confirmacao:
            self._hud.definir_estado(self._estado_ocioso())
        self._atualizar_badges_telemetria()

    def _esta_escuta_bloqueada(self) -> bool:
        if self._confirmacao_local_cb is not None:
            return True
        if self._aguardando_voz_confirmacao:
            return False
        if self._banner.isVisible():
            return True
        return self._ocupado or self._aguardando_despacho_escuta

    def _iniciar_escuta_continua(self, *, silencioso: bool = False) -> bool:
        pw_record = self._microfone.caminho_pw_record
        if not self._microfone.disponivel or not pw_record:
            if not silencioso:
                self._log.adicionar_linha("", "[escuta] Microfone indisponível.", "sys")
            self._atualizar_botoes()
            return False
        if self._escuta is not None and self._escuta.ativo:
            self._atualizar_botoes()
            return True

        escuta = EscutaContinua(
            pw_record=pw_record,
            on_fala_completa=self._on_fala_continua_completa,
            filtro_eco=self._filtro_eco,
            esta_bloqueado=self._esta_escuta_bloqueada,
            on_nivel=lambda lv: self._sig_nivel_audio.emit(lv),
            on_estado_fala=lambda f: self._sig_escuta_estado_fala.emit(f),
            on_erro=lambda msg: self._sig_escuta_erro.emit(msg),
        )
        if not escuta.iniciar():
            self._atualizar_botoes()
            return False
        self._escuta = escuta
        if not self._ocupado and not self._hud._falando:
            self._hud.definir_estado("LISTENING_IDLE")
        self._atualizar_botoes()
        if not silencioso:
            self._log.adicionar_linha(
                "", "[escuta] Mãos-livres ativado. Fale naturalmente (F3 para alternar).", "sys"
            )
        return True

    def _parar_escuta_continua(self, *, silencioso: bool = False) -> None:
        with self._turno_lock:
            self._aguardando_despacho_escuta = False
        escuta = self._escuta
        self._escuta = None
        if escuta is not None:
            escuta.parar()
        if not self._ocupado and not self._hud._falando:
            self._hud.definir_estado("ONLINE")
        self._atualizar_botoes()
        if not silencioso and escuta is not None:
            self._log.adicionar_linha(
                "", "[escuta] Mãos-livres desativado (F2 para falar sob demanda).", "sys"
            )

    def _alternar_maos_livres(self) -> None:
        if self._escuta is not None and self._escuta.ativo:
            self._maos_livres_desejado = False
            self._parar_escuta_continua(silencioso=False)
            return
        self._maos_livres_desejado = True
        self._iniciar_escuta_continua(silencioso=False)

    def _on_escuta_estado_fala(self, falando: bool) -> None:
        if self._ocupado or self._escuta is None or not self._escuta.ativo:
            return
        self._hud.definir_estado("LISTENING" if falando else "LISTENING_IDLE")
        self._atualizar_badges_telemetria()

    def _on_escuta_erro(self, mensagem: str) -> None:
        self._log.adicionar_linha("", f"[escuta] {mensagem}", "erro")
        self._parar_escuta_continua(silencioso=True)

    def _on_fala_continua_completa(self, audio: object) -> None:
        if self._aguardando_voz_confirmacao:
            self._fila_audio_confirmacao.put(audio)
            return
        with self._turno_lock:
            if (
                self._ocupado
                or self._confirmacao_local_cb is not None
                or self._aguardando_despacho_escuta
            ):
                return
            self._aguardando_despacho_escuta = True
        self._sig_escuta_fala_completa.emit(audio)

    def _processar_audio_maos_livres(self, audio: object) -> None:
        with self._turno_lock:
            self._aguardando_despacho_escuta = False
            if self._ocupado or self._confirmacao_local_cb is not None:
                return
            self._ocupado = True
        self._cancelar_turno.clear()
        self._atualizar_botoes()
        self._hud.definir_estado("THINKING")
        t = threading.Thread(
            target=self._worker_audio_continuo,
            args=(audio,),
            name="lain-gui-escuta",
            daemon=True,
        )
        t.start()

    def _worker_audio_continuo(self, audio: object) -> None:
        try:
            resultado = self._microfone.transcrever_array(audio, silenciar_prints=True)
            if self._cancelar_turno.is_set() or resultado is None:
                if self._cancelar_turno.is_set():
                    self._sig_log.emit("", "[turno cancelado]", "sys")
                self._sig_estado.emit(self._estado_ocioso())
                return
            if not resultado.texto:
                self._sig_estado.emit(self._estado_ocioso())
                return
            self._sig_log.emit("Você (voz) > ", resultado.texto, "voce")
            self._executar_turno_texto(
                resultado.texto,
                veio_por_voz=True,
                tempo_transcricao_ms=resultado.tempo_transcricao_ms,
            )
        finally:
            self._sig_turno_concluido.emit()

    def _acionar_microfone(self) -> None:
        if self._escuta is not None and self._escuta.ativo:
            if not self._ocupado:
                self._log.adicionar_linha(
                    "", "[microfone] Escuta contínua ativa; fale ou use F3 para alternar.", "sys"
                )
            return
        if self._ocupado:
            if self._evento_parar_mic is not None and not self._banner.isVisible():
                self._evento_parar_mic.set()
            return
        if not self._microfone.disponivel:
            self._log.adicionar_linha("", "[microfone] Microfone indisponível.", "sys")
            return

        self._voz.parar()
        self._ocupado = True
        self._cancelar_turno.clear()
        evento = threading.Event()
        self._evento_parar_mic = evento
        self._atualizar_botoes()
        self._hud.definir_estado("LISTENING")

        t = threading.Thread(
            target=self._worker_microfone,
            args=(evento,),
            name="lain-gui-mic",
            daemon=True,
        )
        t.start()

    def _worker_microfone(self, evento: threading.Event) -> None:
        try:
            resultado = self._microfone.gravar_e_transcrever(
                evento_parar=evento,
                on_nivel=lambda lv: self._sig_nivel_audio.emit(lv),
                usar_stdin=False,
                silenciar_prints=True,
            )
            if self._cancelar_turno.is_set() or resultado is None:
                if self._cancelar_turno.is_set():
                    self._sig_log.emit("", "[turno cancelado]", "sys")
                self._sig_estado.emit(self._estado_ocioso())
                return
            if not resultado.texto:
                self._sig_log.emit("", "[não ouvi nada]", "sys")
                self._sig_estado.emit(self._estado_ocioso())
                return

            self._sig_log.emit("Você (voz) > ", resultado.texto, "voce")
            self._executar_turno_texto(
                resultado.texto,
                veio_por_voz=True,
                tempo_transcricao_ms=resultado.tempo_transcricao_ms,
            )
        finally:
            self._sig_turno_concluido.emit()

    def _iniciar_worker_texto(self, entrada: str, *, veio_por_voz: bool) -> None:
        self._ocupado = True
        self._cancelar_turno.clear()
        self._atualizar_botoes()
        t = threading.Thread(
            target=self._worker_texto,
            args=(entrada, veio_por_voz),
            name="lain-gui-llm",
            daemon=True,
        )
        t.start()

    def _worker_texto(self, entrada: str, veio_por_voz: bool) -> None:
        try:
            self._executar_turno_texto(entrada, veio_por_voz=veio_por_voz)
        finally:
            self._sig_turno_concluido.emit()

    def _executar_turno_texto(
        self,
        entrada: str,
        *,
        veio_por_voz: bool,
        tempo_transcricao_ms: float | None = None,
    ) -> None:
        historico_antes = self._historico.copy()
        inicio = time.perf_counter()
        primeiro_trecho_ms: float | None = None
        primeira_frase_ms: float | None = None
        cabecalho_impresso = False
        exemplos_escolhidos: list[ExemploEscolhido] = []

        self._sig_estado.emit("THINKING")

        def _on_trecho(trecho: str) -> None:
            nonlocal primeiro_trecho_ms, cabecalho_impresso
            if self._cancelar_turno.is_set():
                raise _TurnoCancelado()
            if not cabecalho_impresso:
                primeiro_trecho_ms = (time.perf_counter() - inicio) * 1000.0
                cabecalho_impresso = True
                if not self._voz.pode_falar:
                    self._sig_estado.emit("SPEAKING")
                self._sig_stream_inicio.emit()
            self._sig_stream_trecho.emit(trecho)

        def _on_frase(frase: str) -> None:
            nonlocal primeira_frase_ms
            if self._cancelar_turno.is_set():
                raise _TurnoCancelado()
            if primeira_frase_ms is None:
                primeira_frase_ms = (time.perf_counter() - inicio) * 1000.0
            self._voz.falar_frase(frase)

        def _on_exemplos(itens: list[ExemploEscolhido]) -> None:
            nonlocal exemplos_escolhidos
            exemplos_escolhidos = itens

        try:
            resposta = enviar_mensagem(
                self._historico,
                entrada,
                modelo=self._modelo,
                fatos=self._memoria.obter_textos_fatos(),
                on_trecho=_on_trecho,
                on_frase=_on_frase,
                usar_exemplos_fixos=self._usar_exemplos_fixos,
                on_exemplos=_on_exemplos if self._debug_exemplos else None,
            )
        except _TurnoCancelado:
            self._voz.parar()
            self._historico[:] = historico_antes
            if cabecalho_impresso:
                self._sig_stream_fim.emit()
            self._sig_log.emit("", "[turno cancelado]", "sys")
            self._sig_estado.emit(self._estado_ocioso())
            return
        except ErroOllama as erro:
            self._voz.parar()
            if cabecalho_impresso:
                self._sig_stream_fim.emit()
            self._sig_log.emit("", f"[erro] {erro}", "erro")
            self._sig_estado.emit(self._estado_ocioso())
            return

        if cabecalho_impresso:
            self._sig_stream_fim.emit()
        else:
            self._sig_log.emit("Lain > ", resposta, "lain")

        if self._mostrar_tempos:
            t_tr = f"{primeiro_trecho_ms:.0f} ms" if primeiro_trecho_ms is not None else "n/d"
            t_fr = f"{primeira_frase_ms:.0f} ms" if primeira_frase_ms is not None else "n/d"
            if tempo_transcricao_ms is not None:
                self._sig_log.emit(
                    "",
                    f"[tempos] transcrição: {tempo_transcricao_ms:.0f} ms | primeiro trecho: {t_tr} | primeira frase: {t_fr}",
                    "sys",
                )
            else:
                self._sig_log.emit("", f"[tempos] primeiro trecho: {t_tr} | primeira frase: {t_fr}", "sys")

        if self._debug_exemplos and exemplos_escolhidos:
            self._sig_log.emit("", f"[exemplos] escolhidos ({len(exemplos_escolhidos)}):", "sys")
            for item in exemplos_escolhidos:
                tag = item.origem if item.origem in ("fixo", "nucleo") else f"{item.pontuacao:.2f}"
                self._sig_log.emit("", f"  ({tag}) [{item.categoria}] {item.pergunta}", "sys")

        if self._cancelar_turno.is_set():
            self._voz.parar()
            self._historico[:] = historico_antes
            self._sig_log.emit("", "[turno cancelado]", "sys")
            self._sig_estado.emit(self._estado_ocioso())
            return

        self._processar_acao_worker(entrada, veio_por_voz=veio_por_voz)
        if not self._cancelar_turno.is_set():
            self._memoria.registrar_troca(entrada, resposta)
        self._sig_estado.emit(self._estado_ocioso())

    def _aguardar_voz_com_limite(self, evento_parar: threading.Event, limite_s: float = 15.0) -> None:
        if not self._voz.ativo:
            return
        thread = threading.Thread(target=self._voz.aguardar, daemon=True)
        thread.start()
        prazo = time.monotonic() + limite_s
        while thread.is_alive():
            if evento_parar.is_set() or self._cancelar_turno.is_set():
                return
            restante = prazo - time.monotonic()
            if restante <= 0:
                self._voz.parar()
                thread.join(timeout=0.4)
                return
            thread.join(timeout=min(0.1, restante))

    def _aguardar_audio_confirmacao(
        self, evento_decisao: threading.Event, prazo_s: float
    ) -> object | None:
        prazo = time.monotonic() + prazo_s
        while time.monotonic() < prazo:
            if evento_decisao.is_set() or self._cancelar_turno.is_set():
                return None
            try:
                return self._fila_audio_confirmacao.get(timeout=0.1)
            except queue.Empty:
                continue
        return None

    def _drenar_confirmacao_fila(self) -> None:
        while True:
            try:
                self._fila_audio_confirmacao.get_nowait()
            except queue.Empty:
                return

    def _confirmar_acao_worker(self, comando_fmt: str, veio_por_voz: bool) -> str:
        evento_decisao = threading.Event()
        self._decisao_confirmacao = "cancelada"
        self._evento_confirmacao = evento_decisao
        usar_voz = veio_por_voz and self._microfone.disponivel
        self._sig_confirmar_abrir.emit(f"Executar: {comando_fmt}?", "", usar_voz)

        try:
            if not usar_voz:
                evento_decisao.wait()
                return self._decisao_confirmacao

            self._aguardar_voz_com_limite(evento_decisao, 15.0)
            if evento_decisao.wait(timeout=0.5):
                return self._decisao_confirmacao

            escuta_ativa = self._escuta is not None and self._escuta.ativo
            if escuta_ativa:
                cauda_ini = time.monotonic()
                while self._filtro_eco.em_cauda_eco() and (time.monotonic() - cauda_ini) < 1.0:
                    if evento_decisao.wait(timeout=0.05) or self._cancelar_turno.is_set():
                        return self._decisao_confirmacao
                self._drenar_confirmacao_fila()
                self._aguardando_voz_confirmacao = True

            for tentativa in range(2):
                if evento_decisao.is_set() or self._cancelar_turno.is_set():
                    return self._decisao_confirmacao
                self._sig_estado.emit("LISTENING")
                if escuta_ativa:
                    audio_cap = self._aguardar_audio_confirmacao(
                        evento_decisao, SEM_FALA_TIMEOUT_SEGUNDOS
                    )
                    self._sig_estado.emit(self._estado_ocioso())
                    if evento_decisao.is_set() or self._cancelar_turno.is_set():
                        return self._decisao_confirmacao
                    if audio_cap is None:
                        return "cancelada"
                    captura = self._microfone.transcrever_confirmacao_array(
                        audio_cap, silenciar_prints=True
                    )
                else:
                    captura = self._microfone.capturar_confirmacao(
                        evento_parar=evento_decisao,
                        on_nivel=lambda lv: self._sig_nivel_audio.emit(lv),
                        usar_stdin=False,
                        silenciar_prints=True,
                    )
                    self._sig_estado.emit(self._estado_ocioso())

                if evento_decisao.is_set() or self._cancelar_turno.is_set():
                    return self._decisao_confirmacao
                if captura.origem == "cancelado":
                    return "cancelada"
                if captura.origem == "indisponivel" or (not escuta_ativa and captura.origem == "erro"):
                    evento_decisao.wait()
                    return self._decisao_confirmacao
                if captura.texto:
                    self._sig_log.emit("", f"[ouvi: '{captura.texto}']", "sys")
                decisao = decidir_confirmacao_voz(captura.texto)
                if decisao == "confirmar":
                    return "confirmada_voz"
                if decisao == "cancelar":
                    return "cancelada"
                if tentativa == 0:
                    self._sig_log.emit("", "[não entendi — diga sim ou não]", "sys")
                    if escuta_ativa:
                        self._drenar_confirmacao_fila()
            return "cancelada"
        finally:
            self._aguardando_voz_confirmacao = False
            self._sig_confirmar_fechar.emit()
            self._evento_confirmacao = None

    def _processar_acao_worker(self, texto_usuario: str, *, veio_por_voz: bool) -> None:
        resultado = detectar_acao(texto_usuario, modelo=self._modelo)
        if resultado.acao == "nenhuma":
            return

        self._sig_log.emit("", formatar_acao(resultado), "sys")
        try:
            plano = preparar_acao(resultado)
        except ErroValidacaoAcao as erro:
            self._sig_log.emit("", f"[ação recusada] {erro}", "sys")
            registrar_log(resultado.acao, resultado.arg, "cancelada")
            return

        status = self._confirmar_acao_worker(formatar_comando(plano.comando), veio_por_voz)
        if status == "cancelada":
            self._sig_log.emit("", "[ação cancelada]", "sys")
            registrar_log(plano.acao, plano.arg, "cancelada")
            return

        registrar_log(plano.acao, plano.arg, status)
        try:
            executar_plano(plano)
        except ErroExecucaoAcao as erro:
            self._sig_log.emit("", f"[erro] {erro}", "erro")
            return
        self._sig_log.emit("", f"[ação executada] {plano.acao}", "sys")

    def closeEvent(self, evento) -> None:  # type: ignore[override]
        if hasattr(self, "_overlay_crt"):
            self._overlay_crt.parar()
        self._interromper_turno()
        self._parar_escuta_continua(silencioso=True)
        self._telemetria_timer.stop()
        self._coletor_telemetria.parar()
        self._voz.encerrar()
        self._memoria.fechar()
        super().closeEvent(evento)


def executar_gui(
    modelo: str = MODELO,
    *,
    sem_voz: bool = False,
    sem_microfone: bool = False,
    enter_manual: bool = False,
    debug_mic: bool = False,
    modelo_whisper: str = MODELO_WHISPER,
    usar_exemplos_fixos: bool = False,
    debug_exemplos: bool = False,
    mostrar_tempos: bool = False,
    maos_livres: bool = True,
) -> int:
    """Inicializa o QApplication translúcido e exibe a janela principal da Lain."""
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    app.setApplicationName("lain-hud")
    app.setDesktopFileName("lain-hud")

    janela = JanelaLain(
        modelo=modelo,
        sem_voz=sem_voz,
        sem_microfone=sem_microfone,
        enter_manual=enter_manual,
        debug_mic=debug_mic,
        modelo_whisper=modelo_whisper,
        usar_exemplos_fixos=usar_exemplos_fixos,
        debug_exemplos=debug_exemplos,
        mostrar_tempos=mostrar_tempos,
        maos_livres=maos_livres,
    )
    janela.show()
    return app.exec()


def main() -> int:
    parser = argparse.ArgumentParser(description="Interface gráfica translúcida (PyQt6) da Lain.")
    parser.add_argument("--modelo", default=MODELO, help=f"Modelo Ollama (padrão: {MODELO}).")
    parser.add_argument("--sem-voz", action="store_true", help="Desativa saída de voz.")
    parser.add_argument("--sem-microfone", action="store_true", help="Desativa microfone.")
    parser.add_argument("--enter-manual", action="store_true", help="Parada manual da gravação.")
    parser.add_argument("--debug-mic", action="store_true", help="Mostra métricas do microfone.")
    parser.add_argument(
        "--whisper",
        choices=MODELOS_WHISPER_VALIDOS,
        default=MODELO_WHISPER,
        help=f"Modelo faster-whisper (padrão: {MODELO_WHISPER}).",
    )
    parser.add_argument("--exemplos-fixos", action="store_true", help="Usa exemplos fixos.")
    parser.add_argument("--debug-exemplos", action="store_true", help="Exibe exemplos selecionados.")
    parser.add_argument("--tempos", action="store_true", help="Exibe métricas de tempo.")
    parser.add_argument(
        "--sem-maos-livres",
        action="store_true",
        help="Inicia sem escuta contínua (use F3 para ativar).",
    )
    args = parser.parse_args()

    return executar_gui(
        args.modelo,
        sem_voz=args.sem_voz,
        sem_microfone=args.sem_microfone,
        enter_manual=args.enter_manual,
        debug_mic=args.debug_mic,
        modelo_whisper=args.whisper,
        usar_exemplos_fixos=args.exemplos_fixos,
        debug_exemplos=args.debug_exemplos,
        mostrar_tempos=args.tempos,
        maos_livres=not args.sem_maos_livres,
    )


if __name__ == "__main__":
    raise SystemExit(main())

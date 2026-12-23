"""Sobreposição global de TV de tubo (CRT) com scanlines, chuvisco, interferência e tremidinhas."""

from __future__ import annotations

from collections.abc import Callable
import math
import random
import time

import numpy as np
from PyQt6.QtCore import QLineF, QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QImage,
    QLinearGradient,
    QPainter,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PyQt6.QtWidgets import QWidget

from ui_estilo import ACC, PRI, qcol


class OverlayTvCrt(QWidget):
    """Camada translúcida click-through de TV de tubo cobrindo toda a interface."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        on_sinal: Callable[[int, int, bool, float], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._on_sinal = on_sinal
        self._ativo = True
        self._estado = "ONLINE"

        self._rng = random.Random()
        self._tick = 0
        self._ultimo_passo = time.monotonic()
        self._scan_y = 0.15
        self._scan_y2 = 0.62

        agora = self._ultimo_passo
        self._prox_tremor = agora + self._rng.uniform(0.55, 1.80)
        self._tremor_ate = 0.0
        self._tremor_forca = 0.0
        self._banda_y = 0.40

        self._prox_glitch = agora + self._rng.uniform(3.2, 7.0)
        self._glitch_ate = 0.0

        self._prox_micro = agora + self._rng.uniform(0.8, 2.0)
        self._micro_ate = 0.0

        self._preview_forcado = False
        self._jx = 0
        self._jy = 0
        self._glitch_visivel = False
        self._interf_visivel = 0.0
        self._ultimo_sinal: tuple[int, int, bool, int] = (0, 0, False, 0)

        self._ruido_tiles: list[QPixmap] = self._gerar_tiles_ruido()
        self._overlay_cache: QPixmap | None = None
        self._overlay_chave: tuple[int, int] | None = None

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._passo)
        self._timer.start(33)

    @property
    def ativo(self) -> bool:
        return self._ativo

    def definir_ativo(self, ativo: bool) -> None:
        self._ativo = bool(ativo)
        self._preview_forcado = False
        if self._ativo:
            self._ultimo_passo = time.monotonic()
            self.show()
            self.raise_()
            self.update()
        else:
            self._jx = 0
            self._jy = 0
            self._glitch_visivel = False
            self._interf_visivel = 0.0
            self._notificar_sinal(0, 0, False, 0.0, forcar=True)
            self.hide()

    def definir_estado(self, estado: str) -> None:
        self._estado = (estado or "ONLINE").upper()

    def parar(self) -> None:
        self._timer.stop()

    def forcar_estado_preview(
        self,
        *,
        scan_y: float = 0.40,
        scan_y2: float = 0.25,
        jitter_x: int = 0,
        jitter_y: int = 0,
        glitch: bool = False,
        interferencia: float = 0.0,
        banda_y: float = 0.42,
    ) -> None:
        """Define estado determinístico para testes e capturas visuais offscreen."""
        self._preview_forcado = True
        self._scan_y = max(0.0, min(1.0, float(scan_y)))
        self._scan_y2 = max(0.0, min(1.0, float(scan_y2)))
        self._banda_y = max(0.0, min(1.0, float(banda_y)))
        self._jx = int(jitter_x)
        self._jy = int(jitter_y)
        self._glitch_visivel = bool(glitch)
        self._interf_visivel = max(0.0, min(1.0, float(interferencia)))
        self._notificar_sinal(
            self._jx,
            self._jy,
            self._glitch_visivel,
            self._interf_visivel,
            forcar=True,
        )
        self.update()

    def _notificar_sinal(
        self,
        jx: int,
        jy: int,
        glitch: bool,
        interf: float,
        *,
        forcar: bool = False,
    ) -> None:
        chave = (jx, jy, glitch, int(round(interf * 100)))
        if not forcar and chave == self._ultimo_sinal:
            return
        self._ultimo_sinal = chave
        if self._on_sinal is not None:
            try:
                self._on_sinal(jx, jy, glitch, interf)
            except Exception:
                pass

    def _na_tela(self) -> bool:
        try:
            if not self.isVisible():
                return False
            win = self.window()
            return not (win.isMinimized() or win.isHidden())
        except Exception:
            return True

    def _passo(self) -> None:
        agora = time.monotonic()
        dt = max(0.005, min(0.10, agora - self._ultimo_passo))
        self._ultimo_passo = agora

        if not self._ativo or self._preview_forcado or not self._na_tela():
            return

        self._tick += 1
        vel_f = 1.25 if self._estado == "THINKING" else 1.0
        self._scan_y = (self._scan_y + dt * 0.30 * vel_f) % 1.0
        self._scan_y2 = (self._scan_y2 + dt * 0.78 * vel_f) % 1.0

        # Tremidinhas frequentes de sincronismo horizontal/vertical
        if agora >= self._prox_tremor:
            self._tremor_ate = agora + self._rng.uniform(0.075, 0.180)
            self._tremor_forca = self._rng.uniform(0.40, 0.85)
            self._banda_y = self._rng.uniform(0.10, 0.86)
            interv = (
                self._rng.uniform(0.35, 1.10)
                if self._estado == "THINKING"
                else self._rng.uniform(0.55, 1.80)
            )
            self._prox_tremor = agora + interv

        # Micro-vibração sutil quase contínua entre os surtos
        if agora >= self._prox_micro:
            if self._rng.random() < 0.35:
                self._micro_ate = agora + self._rng.uniform(0.12, 0.32)
            self._prox_micro = agora + self._rng.uniform(0.45, 1.20)

        # Surtos mais fortes de glitch analógico
        if agora >= self._prox_glitch:
            self._glitch_ate = agora + self._rng.uniform(0.15, 0.25)
            self._banda_y = self._rng.uniform(0.14, 0.82)
            self._prox_glitch = agora + self._rng.uniform(3.2, 7.0)

        em_glitch = agora < self._glitch_ate
        em_tremor = agora < self._tremor_ate
        em_micro = agora < self._micro_ate

        if em_glitch:
            jx = self._rng.choice((-5, -4, -3, -2, 2, 3, 4, 5))
            jy = self._rng.choice((-2, -1, 0, 1, 2))
            interf = max(0.85, self._tremor_forca)
        elif em_tremor:
            alcance = 3 if self._tremor_forca >= 0.65 else 2
            opcoes = [v for v in range(-alcance, alcance + 1) if v != 0]
            jx = self._rng.choice(opcoes)
            jy = self._rng.choice((-1, 0, 0, 1))
            interf = self._tremor_forca
        elif em_micro:
            jx = self._rng.choice((-1, 0, 1))
            jy = 0
            interf = 0.22
        else:
            jx = 0
            jy = 0
            interf = 0.0

        self._jx = jx
        self._jy = jy
        self._glitch_visivel = em_glitch
        self._interf_visivel = interf
        self._notificar_sinal(jx, jy, em_glitch, interf)
        self.update()

    @staticmethod
    def _gerar_tiles_ruido() -> list[QPixmap]:
        tiles: list[QPixmap] = []
        tam = 128
        for idx in range(4):
            rng = np.random.default_rng(77 + idx)
            arr = np.zeros((tam, tam, 4), dtype=np.uint8)
            qtd = 360
            ys = rng.integers(0, tam, size=qtd)
            xs = rng.integers(0, tam, size=qtd)
            comp = rng.integers(2, 6, size=qtd)
            tipos = rng.random(qtd)
            alfas = rng.integers(40, 145, size=qtd, dtype=np.uint8)
            for k in range(qtd):
                y = int(ys[k])
                x0 = int(xs[k])
                x1 = min(tam, x0 + int(comp[k]))
                t = tipos[k]
                if t < 0.48:
                    rgb = (190, 248, 238)
                elif t < 0.80:
                    rgb = (79, 148, 186)
                else:
                    rgb = (3, 12, 24)
                arr[y, x0:x1, 0] = rgb[0]
                arr[y, x0:x1, 1] = rgb[1]
                arr[y, x0:x1, 2] = rgb[2]
                arr[y, x0:x1, 3] = alfas[k]
            img = QImage(
                arr.data, tam, tam, tam * 4, QImage.Format.Format_RGBA8888
            ).copy().convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)
            tiles.append(QPixmap.fromImage(img))
        return tiles

    @staticmethod
    def _criar_overlay_tubo(w: int, h: int) -> QPixmap:
        pw, ph = max(1, w), max(1, h)
        pm = QPixmap(pw, ph)
        pm.fill(Qt.GlobalColor.transparent)
        op = QPainter(pm)
        if op.isActive():
            for y in range(0, ph, 3):
                op.setPen(QPen(QColor(2, 8, 18, 54), 1))
                op.drawLine(0, y, pw, y)
                if y + 1 < ph:
                    op.setPen(QPen(QColor(142, 219, 203, 12), 1))
                    op.drawLine(0, y + 1, pw, y + 1)

            cx, cy = pw / 2.0, ph / 2.0
            rad = max(pw, ph) * 0.72
            vin = QRadialGradient(cx, cy, rad)
            vin.setColorAt(0.00, QColor(0, 0, 0, 0))
            vin.setColorAt(0.60, QColor(0, 0, 0, 0))
            vin.setColorAt(0.83, QColor(2, 10, 22, 48))
            vin.setColorAt(1.00, QColor(1, 5, 14, 138))
            op.setPen(Qt.PenStyle.NoPen)
            op.setBrush(QBrush(vin))
            op.drawRect(QRectF(0, 0, pw, ph))

            op.setBrush(Qt.BrushStyle.NoBrush)
            op.setPen(QPen(QColor(142, 219, 203, 16), 2.0))
            op.drawArc(QRectF(pw * 0.12, 3.0, pw * 0.76, 28.0), 20 * 16, 140 * 16)
            op.end()
        return pm

    def paintEvent(self, _evento) -> None:  # type: ignore[override]
        if not self._ativo:
            return
        p = QPainter(self)
        if not p.isActive():
            return

        w, h = self.width(), self.height()
        if w <= 0 or h <= 0:
            p.end()
            return

        glitch = self._glitch_visivel
        interf = self._interf_visivel

        # A. Faixa principal de hum/sincronismo vertical passando por toda a janela
        y_bar = self._scan_y * (h + 120.0) - 60.0
        bar_h = 116.0
        grad_bar = QLinearGradient(0.0, y_bar - bar_h / 2.0, 0.0, y_bar + bar_h / 2.0)
        grad_bar.setColorAt(0.00, QColor(0, 0, 0, 0))
        grad_bar.setColorAt(0.32, QColor(142, 219, 203, 34))
        grad_bar.setColorAt(0.58, QColor(2, 10, 22, 44))
        grad_bar.setColorAt(1.00, QColor(0, 0, 0, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(grad_bar))
        p.drawRect(QRectF(0.0, y_bar - bar_h / 2.0, float(w), bar_h))

        p.setPen(QPen(QColor(195, 250, 242, 68), 1.0))
        p.drawLine(QLineF(0.0, y_bar - 6.0, float(w), y_bar - 6.0))
        p.setPen(QPen(QColor(142, 219, 203, 45), 1.0))
        p.drawLine(QLineF(0.0, y_bar + 1.0, float(w), y_bar + 1.0))
        p.setPen(QPen(QColor(79, 148, 186, 52), 1.2))
        p.drawLine(QLineF(0.0, y_bar + 8.0, float(w), y_bar + 8.0))

        # B. Feixe secundário rápido de varredura
        y_beam = self._scan_y2 * float(h)
        grad_beam = QLinearGradient(0.0, y_beam - 9.0, 0.0, y_beam + 9.0)
        grad_beam.setColorAt(0.0, QColor(0, 0, 0, 0))
        grad_beam.setColorAt(0.5, QColor(154, 227, 212, 38))
        grad_beam.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(grad_beam))
        p.drawRect(QRectF(0.0, y_beam - 9.0, float(w), 18.0))
        p.setPen(QPen(QColor(210, 252, 246, 62), 1.4))
        p.drawLine(QLineF(0.0, y_beam, float(w), y_beam))

        # C. Chuvisco / estática de TV cobrindo toda a interface
        tile = self._ruido_tiles[(self._tick // 2) % len(self._ruido_tiles)]
        ox = float((self._tick * 41) % 128)
        oy = float((self._tick * 59) % 128)
        if glitch:
            op_ruido = 0.34
        elif interf > 0.25:
            op_ruido = 0.22
        elif self._estado == "THINKING":
            op_ruido = 0.14
        else:
            op_ruido = 0.09

        p.save()
        p.setOpacity(op_ruido)
        p.drawTiledPixmap(QRectF(0.0, 0.0, float(w), float(h)), tile, QPointF(ox, oy))
        p.restore()

        # D. Riscos de interferência RF e faixa de glitch analógico cruzando as 3 colunas
        by = self._banda_y * float(h)
        if interf > 0.05 or glitch:
            intensidade = max(interf, 1.0 if glitch else 0.0)
            p.setPen(QPen(QColor(210, 252, 246, int(75 + 75 * intensidade)), 1.3))
            p.drawLine(QLineF(0.0, by - 7.0, float(w), by - 7.0))
            p.setPen(QPen(QColor(79, 148, 186, 95), 1.5))
            p.drawLine(QLineF(0.0, by + 3.0, float(w), by + 3.0))
            p.setPen(QPen(QColor(2, 10, 22, 125), 2.0))
            p.drawLine(QLineF(0.0, by + 9.0, float(w), by + 9.0))

        if glitch:
            p.save()
            p.setOpacity(0.65)
            p.drawTiledPixmap(
                QRectF(0.0, by - 19.0, float(w), 38.0),
                tile,
                QPointF((ox + 63) % 128, oy),
            )
            p.restore()
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(QColor(235, 255, 252, 165)))
            p.drawRect(QRectF(0.0, by - 2.0, float(w), 2.2))
            p.setBrush(QBrush(qcol(ACC, 88)))
            p.drawRect(QRectF(0.0, by - 13.0, float(w), 2.4))
            p.setBrush(QBrush(qcol(PRI, 78)))
            p.drawRect(QRectF(0.0, by + 11.0, float(w), 2.2))
            p.setBrush(QBrush(QColor(79, 148, 186, 72)))
            p.drawRect(QRectF(0.0, by + 16.0, float(w), 1.8))

        # E. Flicker sutil de fósforo CRT
        flicker = int(4.5 + 4.5 * math.sin(self._tick * 0.7))
        if flicker > 0:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(qcol(PRI, flicker)))
            p.drawRect(QRectF(0.0, 0.0, float(w), float(h)))

        # F. Scanlines nítidas + vinheta de tubo curvo nos cantos da janela inteira
        chave = (w, h)
        if self._overlay_cache is None or self._overlay_chave != chave:
            self._overlay_cache = self._criar_overlay_tubo(w, h)
            self._overlay_chave = chave
        p.drawPixmap(0, 0, self._overlay_cache)
        p.end()

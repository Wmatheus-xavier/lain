"""Renderer 2.5D em QPainter usando a referência base/lain tv.webp com lip-sync, piscada e olhar."""

from __future__ import annotations

import math
from pathlib import Path
import random

import numpy as np
from PyQt6.QtCore import QLineF, QPointF, QRectF, Qt
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)

from ui_estilo import ACC, ACC_SOFT, PRI, WHITE

_TAU_OPEN = 0.022
_TAU_SHUT = 0.012
_TAU_REST = 0.055
_TAU_SHAPE = 0.018

_REF_W = 640
_REF_H = 455
_PASTA_BASE = Path(__file__).resolve().parent / "base"
_PASTA_AVATAR = Path.home() / "lain" / "avatar"
_NOMES_BASE = ("lain tv.webp", "lain.webp", "lain.png", "lain.jpg", "lain.jpeg")
_EXTS_IMAGEM = (".webp", ".png", ".jpg", ".jpeg")


def _taxa(dt: float, tau: float) -> float:
    """Fator de suavização exponencial independente de framerate."""
    return 1.0 - math.exp(-max(0.0, dt) / max(1e-4, tau))


def _col(c: QColor, alpha: int) -> QColor:
    return QColor(c.red(), c.green(), c.blue(), max(0, min(255, int(alpha))))


def _lerp_cor(a: QColor, b: QColor, t: float, alpha: int) -> QColor:
    f = max(0.0, min(1.0, float(t)))
    return QColor(
        int(a.red() + (b.red() - a.red()) * f),
        int(a.green() + (b.green() - a.green()) * f),
        int(a.blue() + (b.blue() - a.blue()) * f),
        max(0, min(255, int(alpha))),
    )


def _rgba_para_qimage(arr_rgba: np.ndarray) -> QImage:
    """Converte array NumPy uint8 (H, W, 4) RGBA em QImage próprio ARGB32 pré-multiplicado."""
    buf = np.ascontiguousarray(arr_rgba, dtype=np.uint8)
    h, w, _ = buf.shape
    img = QImage(buf.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
    return img.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)


def _carregar_imagem_segura(caminho: Path, pasta_permitida: Path | None) -> QImage | None:
    try:
        res = caminho.resolve()
        if pasta_permitida is not None and res.parent != pasta_permitida.resolve():
            return None
        if not res.is_file():
            return None
        img = QImage(str(res))
        return img if not img.isNull() else None
    except OSError:
        return None


def _carregar_retrato_opcional(caminho_imagem: str | Path | None) -> tuple[QImage | None, bool]:
    """Carrega referência de ~/lain/base ou retrato opcional de ~/lain/avatar."""
    if caminho_imagem is not None:
        alvo = Path(caminho_imagem)
        img = _carregar_imagem_segura(alvo, None)
        if img is None:
            return None, False
        eh_rig = "lain tv" in alvo.name.lower() or (
            img.width() == _REF_W and img.height() == _REF_H
        )
        return img, eh_rig

    try:
        if _PASTA_BASE.is_dir():
            base_res = _PASTA_BASE.resolve()
            for nome in _NOMES_BASE:
                img = _carregar_imagem_segura(base_res / nome, base_res)
                if img is not None:
                    eh_rig = "lain tv" in nome.lower() or (
                        img.width() == _REF_W and img.height() == _REF_H
                    )
                    return img, eh_rig
            for cand in sorted(base_res.iterdir()):
                if cand.suffix.lower() not in _EXTS_IMAGEM:
                    continue
                img = _carregar_imagem_segura(cand, base_res)
                if img is not None:
                    eh_rig = img.width() == _REF_W and img.height() == _REF_H
                    return img, eh_rig

        if _PASTA_AVATAR.is_dir():
            av_res = _PASTA_AVATAR.resolve()
            for ext in _EXTS_IMAGEM:
                img = _carregar_imagem_segura(av_res / f"lain{ext}", av_res)
                if img is not None:
                    return img, (img.width() == _REF_W and img.height() == _REF_H)
    except OSError:
        return None, False
    return None, False


def _construir_olho_path_esq(*, incluir_cilios: bool = False) -> QPainterPath:
    """Contorno anatômico do olho esquerdo na referência 640x455."""
    p = QPainterPath()
    if incluir_cilios:
        p.moveTo(217.0, 223.0)
        p.cubicTo(229.0, 202.0, 263.0, 201.0, 279.0, 220.0)
        p.cubicTo(268.0, 237.0, 232.0, 238.0, 217.0, 223.0)
    else:
        p.moveTo(224.0, 222.0)
        p.cubicTo(234.0, 210.0, 259.0, 209.0, 273.0, 220.0)
        p.cubicTo(263.0, 232.0, 236.0, 233.0, 224.0, 222.0)
    p.closeSubpath()
    return p


def _construir_olho_path_dir(*, incluir_cilios: bool = False) -> QPainterPath:
    """Contorno anatômico do olho direito na referência 640x455."""
    p = QPainterPath()
    if incluir_cilios:
        p.moveTo(355.0, 223.0)
        p.cubicTo(366.0, 205.0, 399.0, 205.0, 413.0, 232.0)
        p.cubicTo(398.0, 243.0, 367.0, 243.0, 355.0, 223.0)
    else:
        p.moveTo(361.0, 224.0)
        p.cubicTo(371.0, 213.0, 394.0, 213.0, 406.0, 229.0)
        p.cubicTo(395.0, 238.0, 371.0, 238.0, 361.0, 224.0)
    p.closeSubpath()
    return p


class AvatarLain:
    """Avatar animado 2.5D baseado na referência base/lain tv.webp sobre vidro 0.75."""

    def __init__(self, caminho_imagem: str | Path | None = None) -> None:
        img_raw, eh_rig = _carregar_retrato_opcional(caminho_imagem)
        self._retrato_img = img_raw
        self._rig_lain_tv = False
        self._retrato_cache_lado = 0
        self._retrato_cache_pm: QPixmap | None = None

        self._tv_base_img: QImage | None = None
        self._tv_cache_key: tuple[int, int] | None = None
        self._tv_base_pm: QPixmap | None = None
        self._patch_sem_boca: QImage | None = None
        self._patch_queixo: QImage | None = None
        self._olhos_camadas: list[dict[str, object]] = []

        if img_raw is not None and eh_rig:
            self._preparar_camadas_lain_tv(img_raw)

        self._buf_fade: QImage | None = None

        self._rng = random.Random()
        self._t = 0.0
        self._fase_hud = 0.0
        self._nivel = 0.0
        self._falando = False
        self._mudo = False
        self._estado = "ONLINE"

        self._boca_abertura = 0.0
        self._boca_largura = 0.0
        self._sobrancelha = 0.0
        self._speech_nod = 0.0
        self._breath = 0.0

        self._olhar_x = 0.0
        self._olhar_y = 0.0
        self._sacada_x = 0.0
        self._sacada_y = 0.0
        self._prox_sacada = self._rng.uniform(1.6, 3.8)

        self._piscada = 0.0
        self._piscando_em = -1.0
        self._prox_piscada = self._rng.uniform(3.2, 5.8)

    @property
    def animando_rapido(self) -> bool:
        return self._piscando_em >= 0.0

    def _preparar_camadas_lain_tv(self, img: QImage) -> None:
        """Extrai vinheta translúcida, patch de boca, queixo, pálpebras e íris reais."""
        if img.width() != _REF_W or img.height() != _REF_H:
            img = img.scaled(
                _REF_W,
                _REF_H,
                Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        conv = img.convertToFormat(QImage.Format.Format_RGBA8888)
        ptr = conv.bits()
        ptr.setsize(_REF_H * conv.bytesPerLine())
        src = np.frombuffer(ptr, np.uint8).reshape((_REF_H, conv.bytesPerLine() // 4, 4))[
            :, :_REF_W, :
        ].copy()

        # ── 1. Vinheta elíptica CRT translúcida preservando cabelo, grampo X e ombros ──
        yy, xx = np.mgrid[0:_REF_H, 0:_REF_W].astype(np.float32)
        dx = (xx / float(_REF_W) - 0.50) / 0.41
        dy = (yy / float(_REF_H) - 0.47) / 0.51
        dist = np.sqrt(dx * dx + dy * dy)

        d_in, d_out = 0.72, 1.00
        t_fade = np.clip((dist - d_in) / (d_out - d_in), 0.0, 1.0)
        alpha_elipse = 0.5 * (1.0 + np.cos(np.pi * t_fade))

        # Preserva áreas de cabelo escuro na silhueta interna e dissolve fundo azul nas bordas
        ramp_top = np.clip(yy / 14.0, 0.0, 1.0)
        ramp_top = 0.5 * (1.0 - np.cos(np.pi * ramp_top))
        ramp_bot = np.clip((_REF_H - 1.0 - yy) / 32.0, 0.0, 1.0)
        ramp_bot = 0.5 * (1.0 - np.cos(np.pi * ramp_bot))
        ramp_esq = np.clip((xx - 24.0) / 48.0, 0.0, 1.0)
        ramp_dir = np.clip((_REF_W - 25.0 - xx) / 48.0, 0.0, 1.0)

        alpha_total = alpha_elipse * ramp_top * ramp_bot * ramp_esq * ramp_dir
        base_rgba = src.copy()
        base_rgba[:, :, 3] = np.clip(np.round(alpha_total * 255.0), 0, 255).astype(np.uint8)
        self._tv_base_img = _rgba_para_qimage(base_rgba)

        # ── 2. Patch de boca limpa (inpainting vertical CRT para x=304..332, y=311..324) ──
        px0, py0, pw, ph = 296, 304, 44, 28
        patch_boca = src[py0 : py0 + ph, px0 : px0 + pw].astype(np.float32)
        topo_boca = src[307:311, px0 : px0 + pw, :3].astype(np.float32).mean(axis=0)
        base_boca = src[325:329, px0 : px0 + pw, :3].astype(np.float32).mean(axis=0)
        for ly in range(ph):
            gy = py0 + ly
            if 311 <= gy <= 324:
                peso_y = (gy - 310.0) / 15.0
                pele = (1.0 - peso_y) * topo_boca + peso_y * base_boca
                pele = np.clip(pele + (-3.2 if gy % 2 else 3.2), 0.0, 255.0)
                mask_x = np.clip(1.0 - np.abs((np.arange(pw) + px0) - 317.5) / 16.0, 0.0, 1.0)
                mask_v = math.sin(math.pi * peso_y) ** 0.45
                mistura = (mask_x * mask_v)[:, None]
                patch_boca[ly, :, :3] = patch_boca[ly, :, :3] * (1.0 - mistura) + pele * mistura

        pyy, pxx = np.mgrid[0:ph, 0:pw].astype(np.float32)
        mx = np.minimum(pxx / 4.0, (pw - 1.0 - pxx) / 4.0)
        my = np.minimum(pyy / 4.0, (ph - 1.0 - pyy) / 4.0)
        patch_boca[:, :, 3] = np.clip(np.minimum(mx, my) * 255.0, 0.0, 255.0)
        self._patch_sem_boca = _rgba_para_qimage(patch_boca.astype(np.uint8))

        # ── 3. Camada de pele do queixo (sem duplicar a borda escura da mandíbula) ──
        qx0, qy0, qw, qh = 288, 326, 60, 26
        queixo = src[qy0 : qy0 + qh, qx0 : qx0 + qw].astype(np.float32)
        qyy, qxx = np.mgrid[0:qh, 0:qw].astype(np.float32)
        qdx = (qxx - (qw - 1) * 0.5) / (qw * 0.48)
        qdy = (qyy - (qh - 1) * 0.5) / (qh * 0.48)
        qd = np.sqrt(qdx * qdx + qdy * qdy)
        qa = 0.5 * (1.0 + np.cos(np.pi * np.clip((qd - 0.35) / 0.65, 0.0, 1.0)))
        queixo[:, :, 3] = np.clip(qa * 255.0, 0.0, 255.0)
        self._patch_queixo = _rgba_para_qimage(queixo.astype(np.uint8))

        # ── 4. Camadas dos olhos (íris real + textura de pele CRT da pálpebra) ──
        specs_olhos = [
            {
                "path_fn": _construir_olho_path_esq,
                "bbox": (216.0, 200.0, 64.0, 40.0),
                "iris_cx": 249.0,
                "iris_cy": 220.0,
                "iris_rx": 16.8,
                "iris_ry": 14.5,
                "lash_pts": ((218.0, 222.5), (231.0, 204.5), (261.0, 203.0), (277.5, 220.0)),
                "brow_pts": ((225.0, 199.0), (249.0, 192.0), (272.0, 199.0)),
                "lid_ref": (200, 204, 234, 264),
                "cheek_src": (241, 255, 228, 268),
                "sclera_xy": (229, 221),
            },
            {
                "path_fn": _construir_olho_path_dir,
                "bbox": (354.0, 203.0, 60.0, 42.0),
                "iris_cx": 382.5,
                "iris_cy": 223.5,
                "iris_rx": 16.2,
                "iris_ry": 14.0,
                "lash_pts": ((356.0, 223.0), (367.0, 207.0), (397.0, 207.0), (412.0, 231.5)),
                "brow_pts": ((362.0, 202.0), (384.0, 195.0), (407.0, 205.0)),
                "lid_ref": (203, 207, 366, 398),
                "cheek_src": (246, 260, 364, 404),
                "sclera_xy": (364, 224),
            },
        ]

        olhos_camadas: list[dict[str, object]] = []
        for sp in specs_olhos:
            icx = float(sp["iris_cx"])  # type: ignore[arg-type]
            icy = float(sp["iris_cy"])  # type: ignore[arg-type]
            irx = float(sp["iris_rx"])  # type: ignore[arg-type]
            iry = float(sp["iris_ry"])  # type: ignore[arg-type]

            ix0 = int(math.floor(icx - irx - 2))
            iy0 = int(math.floor(icy - iry - 2))
            iw = int(math.ceil((irx + 2) * 2))
            ih = int(math.ceil((iry + 2) * 2))
            iris_arr = src[iy0 : iy0 + ih, ix0 : ix0 + iw].astype(np.float32)
            iyy, ixx = np.mgrid[0:ih, 0:iw].astype(np.float32)
            idx = ((ixx + ix0) - icx) / irx
            idy = ((iyy + iy0) - icy) / iry
            idist = np.sqrt(idx * idx + idy * idy)
            ia = 0.5 * (1.0 + np.cos(np.pi * np.clip((idist - 0.80) / 0.22, 0.0, 1.0)))
            iris_arr[:, :, 3] = np.clip(ia * 255.0, 0.0, 255.0)
            iris_qimg = _rgba_para_qimage(iris_arr.astype(np.uint8))

            lr_y0, lr_y1, lr_x0, lr_x1 = sp["lid_ref"]  # type: ignore[misc]
            ck_y0, ck_y1, ck_x0, ck_x1 = sp["cheek_src"]  # type: ignore[misc]
            media_palp = src[lr_y0:lr_y1, lr_x0:lr_x1, :3].astype(np.float32).mean(axis=(0, 1))
            patch_pele = src[ck_y0:ck_y1, ck_x0:ck_x1].astype(np.float32)
            media_pele = patch_pele[:, :, :3].mean(axis=(0, 1)) + 1e-5
            razao = np.clip(media_palp / media_pele, 0.78, 1.12)
            patch_pele[:, :, :3] = np.clip(patch_pele[:, :, :3] * razao, 0.0, 255.0)
            patch_pele[:, :, 3] = 255.0
            tira_espelhada = np.concatenate([patch_pele, patch_pele[::-1]], axis=0)
            bloco_palp = np.tile(tira_espelhada, (2, 2, 1))[:52, :76]
            palp_qimg = _rgba_para_qimage(bloco_palp.astype(np.uint8))

            sx, sy = sp["sclera_xy"]  # type: ignore[misc]
            cor_sclera = src[int(sy), int(sx), :3]
            path_fn = sp["path_fn"]  # type: ignore[assignment]
            olhos_camadas.append(
                {
                    "path_abertura": path_fn(incluir_cilios=False),  # type: ignore[call-arg]
                    "path_palpebra": path_fn(incluir_cilios=True),  # type: ignore[call-arg]
                    "bbox": sp["bbox"],
                    "iris_qimg": iris_qimg,
                    "iris_rect": (float(ix0), float(iy0), float(iw), float(ih)),
                    "palp_qimg": palp_qimg,
                    "lash_pts": sp["lash_pts"],
                    "brow_pts": sp["brow_pts"],
                    "sclera_col": QColor(
                        int(cor_sclera[0]), int(cor_sclera[1]), int(cor_sclera[2]), 255
                    ),
                }
            )

        self._olhos_camadas = olhos_camadas
        self._rig_lain_tv = True

    def passo(
        self,
        dt: float,
        *,
        nivel: float,
        abertura: float,
        largura: float,
        falando: bool,
        estado: str,
        mudo: bool,
        cursor_x: float,
        cursor_y: float,
    ) -> None:
        """Atualiza física da boca, piscada, olhar, paralaxe e fase dos anéis."""
        dt_c = max(0.001, min(0.10, float(dt)))
        self._t += dt_c
        self._nivel = max(0.0, min(1.0, float(nivel)))
        self._falando = bool(falando)
        self._mudo = bool(mudo)
        self._estado = estado.upper()

        ativo_fala = self._falando and not self._mudo
        alvo_ab = max(0.0, min(1.0, float(abertura))) if ativo_fala else 0.0
        alvo_lg = max(-1.0, min(1.0, float(largura))) if ativo_fala else 0.0

        if not ativo_fala:
            tau_ab = _TAU_REST
            tau_lg = _TAU_REST
        elif alvo_ab < self._boca_abertura:
            tau_ab = _TAU_SHUT
            tau_lg = _TAU_SHAPE
        else:
            tau_ab = _TAU_OPEN
            tau_lg = _TAU_SHAPE

        self._boca_abertura += (alvo_ab - self._boca_abertura) * _taxa(dt_c, tau_ab)
        self._boca_largura += (alvo_lg - self._boca_largura) * _taxa(dt_c, tau_lg)

        alvo_sobr = (
            min(1.0, self._boca_abertura * 0.65 + self._nivel * 0.45) if ativo_fala else 0.0
        )
        self._sobrancelha += (alvo_sobr - self._sobrancelha) * _taxa(dt_c, 0.10)

        self._breath = math.sin(self._t * 1.15)
        alvo_nod = (
            (self._nivel * 0.55 + self._boca_abertura * 0.45) * math.sin(self._t * 6.4)
            if ativo_fala
            else 0.0
        )
        self._speech_nod += (alvo_nod - self._speech_nod) * _taxa(dt_c, 0.09)

        vel_hud = (
            1.0
            + (1.8 if self._estado == "THINKING" else 0.0)
            + (1.1 if self._falando else 0.0)
        )
        self._fase_hud += dt_c * vel_hud

        cx = max(-1.0, min(1.0, float(cursor_x)))
        cy = max(-1.0, min(1.0, float(cursor_y)))
        if abs(cx) > 0.02 or abs(cy) > 0.02:
            alvo_ox, alvo_oy = cx, cy
        else:
            self._prox_sacada -= dt_c
            if self._prox_sacada <= 0.0:
                self._sacada_x = self._rng.uniform(-0.24, 0.24)
                self._sacada_y = self._rng.uniform(-0.12, 0.12)
                self._prox_sacada = self._rng.uniform(1.8, 4.4)
            alvo_ox, alvo_oy = self._sacada_x, self._sacada_y

        self._olhar_x += (alvo_ox - self._olhar_x) * _taxa(dt_c, 0.085)
        self._olhar_y += (alvo_oy - self._olhar_y) * _taxa(dt_c, 0.085)

        if self._piscando_em >= 0.0:
            self._piscando_em += dt_c
            dur_pisc = 0.14
            if self._piscando_em >= dur_pisc:
                self._piscando_em = -1.0
                pisc_alvo = 0.0
            elif self._piscando_em < 0.05:
                pisc_alvo = self._piscando_em / 0.05
            else:
                pisc_alvo = max(0.0, 1.0 - (self._piscando_em - 0.05) / 0.09)
        else:
            self._prox_piscada -= dt_c
            if self._prox_piscada <= 0.0 and not self._mudo:
                self._piscando_em = 0.0
                self._prox_piscada = (
                    0.18 if self._rng.random() < 0.18 else self._rng.uniform(3.2, 5.8)
                )
            pisc_alvo = 0.48 if self._mudo else 0.0

        self._piscada += (pisc_alvo - self._piscada) * _taxa(dt_c, 0.025)

    def desenhar(
        self,
        p: QPainter,
        cx: float,
        cy: float,
        r: float,
        main: QColor,
        acc: QColor,
        *,
        glitch: bool = False,
        interferencia: float = 0.0,
    ) -> None:
        """Desenha os anéis holográficos e a Lain no centro do HudCanvas."""
        if r < 24.0:
            return

        if self._rig_lain_tv and self._tv_base_img is not None:
            self._desenhar_anel_holografico(p, cx, cy, r, main, acc, raio_interno=0.86)
            self._desenhar_lain_tv(p, cx, cy, r, main, acc, glitch, interferencia)
            return

        self._desenhar_anel_holografico(p, cx, cy, r, main, acc, raio_interno=0.805)
        bw = max(64, int(math.ceil(r * 2.15)))
        bh = bw
        if (
            self._buf_fade is None
            or self._buf_fade.width() != bw
            or self._buf_fade.height() != bh
        ):
            self._buf_fade = QImage(bw, bh, QImage.Format.Format_ARGB32_Premultiplied)
        self._buf_fade.fill(Qt.GlobalColor.transparent)

        bx = bw / 2.0
        by = bh / 2.0
        pb = QPainter(self._buf_fade)
        if pb.isActive():
            pb.setRenderHint(QPainter.RenderHint.Antialiasing)
            if self._retrato_img is not None:
                self._desenhar_retrato_local(pb, bx, by, r, main, acc, glitch)
            else:
                self._desenhar_holograma_lain(pb, bx, by, r, main, acc, glitch)

            pb.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
            grad_fade = QLinearGradient(0.0, by + r * 0.42, 0.0, by + r * 0.84)
            grad_fade.setColorAt(0.0, QColor(0, 0, 0, 255))
            grad_fade.setColorAt(0.65, QColor(0, 0, 0, 120))
            grad_fade.setColorAt(1.0, QColor(0, 0, 0, 0))
            pb.fillRect(QRectF(0.0, by + r * 0.42, bw, bh - (by + r * 0.42)), grad_fade)
            pb.end()

        p.drawImage(QPointF(cx - bx, cy - by), self._buf_fade)

    def _desenhar_anel_holografico(
        self,
        p: QPainter,
        cx: float,
        cy: float,
        r: float,
        main: QColor,
        acc: QColor,
        *,
        raio_interno: float = 0.805,
    ) -> None:
        amp = self._nivel
        t = self._fase_hud
        vivo = (self._falando or self._estado == "LISTENING" or amp > 0.04) and not self._mudo
        cor_aura = _lerp_cor(QColor(112, 216, 202), main, 0.35, 255)
        cor_petroleo = QColor(14, 64, 86)

        p.setPen(Qt.PenStyle.NoPen)
        gr = r * (raio_interno + 0.05)
        aura = QRadialGradient(cx, cy - r * 0.04, gr)
        a_centro = min(135, int(48 + 65 * amp + (22 if self._falando else 0)))
        aura.setColorAt(0.00, _col(cor_aura, a_centro))
        aura.setColorAt(0.55, _col(cor_petroleo, int(a_centro * 0.72)))
        aura.setColorAt(1.00, QColor(0, 0, 0, 0))
        p.setBrush(QBrush(aura))
        p.drawEllipse(QRectF(cx - gr, cy - r * 0.04 - gr, gr * 2.0, gr * 2.0))
        p.setBrush(Qt.BrushStyle.NoBrush)

        for rr, alfa in ((1.00, 70), (raio_interno + 0.06, 40)):
            rad = r * rr
            p.setPen(QPen(_col(main, alfa), 1.0))
            p.drawEllipse(QRectF(cx - rad, cy - rad, rad * 2.0, rad * 2.0))

        for k, (rr, span, qtd, direcao, cor, alfa, esp) in enumerate(
            (
                (0.965, 92, 2, +1, acc, 145, 1.8),
                (raio_interno + 0.04, 68, 3, -1, main, 85, 1.2),
            )
        ):
            rad = r * rr
            p.setPen(QPen(_col(cor, alfa), esp))
            caixa = QRectF(cx - rad, cy - rad, rad * 2.0, rad * 2.0)
            base = (t * (8 + k * 7) * direcao) % 360.0
            for seg in range(qtd):
                p.drawArc(caixa, int((base + seg * (360.0 / qtd)) * 16), int(span * 16))

        ring = r * raio_interno
        linhas = []
        for i in range(60):
            ang = math.radians(i * 6.0)
            ca, sa = math.cos(ang), math.sin(ang)
            ond = 0.45 + 0.55 * math.sin(self._t * 3.0 + i * 0.45)
            repouso = 0.014 + 0.008 * math.sin(self._t * 1.4 + i * 0.7)
            escala_audio = 0.125 if self._falando else 0.070
            alt = r * (repouso + (amp * escala_audio * ond if vivo else 0.0))
            linhas.append(
                QLineF(cx + ca * ring, cy + sa * ring, cx + ca * (ring + alt), cy + sa * (ring + alt))
            )
        cor_spec = acc if vivo else main
        p.setPen(QPen(_col(cor_spec, int(60 + 145 * amp)), 1.5))
        p.drawLines(linhas)

    def _desenhar_lain_tv(
        self,
        p: QPainter,
        cx: float,
        cy: float,
        r: float,
        main: QColor,
        acc: QColor,
        glitch: bool,
        interferencia: float = 0.0,
    ) -> None:
        assert self._tv_base_img is not None
        interf = max(0.0, min(1.0, float(interferencia)))
        draw_w = r * 1.88
        draw_h = draw_w * (float(_REF_H) / float(_REF_W))
        tw = max(32, int(round(draw_w)))
        th = max(24, int(round(draw_h)))
        if self._tv_cache_key != (tw, th) or self._tv_base_pm is None:
            self._tv_base_pm = QPixmap.fromImage(
                self._tv_base_img.scaled(
                    tw,
                    th,
                    Qt.AspectRatioMode.IgnoreAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            self._tv_cache_key = (tw, th)

        sx = draw_w / float(_REF_W)
        sy = draw_h / float(_REF_H)
        intensidade_tremor = max(interf, 1.0 if glitch else 0.0)
        if interf > 0.05 or glitch:
            jitter_x = math.sin(self._t * 58.0 + 1.3) * 3.0 * intensidade_tremor * sx
            jitter_y = math.cos(self._t * 67.0 + 0.7) * 1.2 * intensidade_tremor * sy
        else:
            jitter_x = 0.0
            jitter_y = 0.0
        px = cx + self._olhar_x * (r * 0.024) + jitter_x
        py = cy - r * 0.02 + self._breath * 1.8 + self._speech_nod * 3.2 + jitter_y
        x0 = px - draw_w / 2.0
        y0 = py - draw_h / 2.0

        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.translate(px, py)
        p.rotate(self._olhar_x * 0.95 + self._speech_nod * 0.75)
        p.translate(-px, -py)

        # ── 1. Foto base da Lain com vinheta suave no fundo 0.75 ─────────────
        p.drawPixmap(QRectF(x0, y0, draw_w, draw_h), self._tv_base_pm, QRectF(0, 0, tw, th))

        # Interferência e glitch CRT em faixas horizontais (evitando boca em ~0.68..0.72)
        if interf > 0.05:
            desl = 3.5 + 6.5 * interf
            fy1 = 0.18 + 0.14 * (0.5 + 0.5 * math.sin(self._t * 3.1))
            fy2 = 0.48 + 0.12 * (0.5 + 0.5 * math.cos(self._t * 2.7))
            fy3 = 0.76 + 0.10 * (0.5 + 0.5 * math.sin(self._t * 4.3 + 1.1))
            for fy_norm, fh_norm, desvio in ((fy1, 0.018, desl), (fy2, 0.020, -desl), (fy3, 0.016, desl * 0.7)):
                src_r = QRectF(0.0, th * fy_norm, tw, th * fh_norm)
                dst_r = QRectF(x0 + desvio * sx, y0 + draw_h * fy_norm, draw_w, draw_h * fh_norm)
                p.drawPixmap(dst_r, self._tv_base_pm, src_r)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(_col(QColor(PRI), int(round(32 + 48 * interf)))))
            p.drawRect(QRectF(x0 + draw_w * 0.08, y0 + draw_h * (fy1 + 0.01), draw_w * 0.84, max(1.2, 1.6 * sy)))

        if glitch:
            faixas = (
                (0.18, 0.024, -6.5),
                (0.31, 0.022, 8.0),
                (0.44, 0.026, -11.0),
                (0.57, 0.024, 9.5),
                (0.80, 0.028, -7.0),
            )
            for fy_norm, fh_norm, desvio_px in faixas:
                src_r = QRectF(0.0, th * fy_norm, tw, th * fh_norm)
                dst_r = QRectF(x0 + desvio_px * sx, y0 + draw_h * fy_norm, draw_w, draw_h * fh_norm)
                p.drawPixmap(dst_r, self._tv_base_pm, src_r)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(QColor(2, 10, 22, 145)))
            p.drawRect(QRectF(x0 + draw_w * 0.10, y0 + draw_h * 0.35, draw_w * 0.80, max(2.4, 3.2 * sy)))

        # ── 2. Micro-movimento suave da pele abaixo da boca em vogais abertas ─
        if self._patch_queixo is not None and self._boca_abertura > 0.14:
            drop_q = self._boca_abertura * 2.4 * sy
            p.drawImage(
                QRectF(x0 + 288.0 * sx, y0 + 326.0 * sy + drop_q, 60.0 * sx, 26.0 * sy),
                self._patch_queixo,
            )

        # ── 3. Rastreamento real das íris preservando cílios originais da foto ─
        olhar_dx = self._olhar_x * 3.4
        olhar_dy = self._olhar_y * 1.8
        if abs(self._olhar_x) > 0.035 or abs(self._olhar_y) > 0.035:
            p.save()
            p.translate(x0, y0)
            p.scale(sx, sy)
            for olho in self._olhos_camadas:
                path_olho = olho["path_abertura"]  # type: ignore[assignment]
                sclera_col = olho["sclera_col"]  # type: ignore[assignment]
                iris_qimg = olho["iris_qimg"]  # type: ignore[assignment]
                ix0, iy0, iw, ih = olho["iris_rect"]  # type: ignore[misc]
                bx, by, bw, bh = olho["bbox"]  # type: ignore[misc]

                p.save()
                p.setClipPath(path_olho)  # type: ignore[arg-type]
                grad_scl = QLinearGradient(bx, by + 6.0, bx, by + bh - 4.0)
                grad_scl.setColorAt(0.0, sclera_col.darker(108))
                grad_scl.setColorAt(0.5, sclera_col)
                grad_scl.setColorAt(1.0, sclera_col.darker(104))
                p.fillRect(QRectF(bx, by, bw, bh), grad_scl)
                p.drawImage(QRectF(ix0 + olhar_dx, iy0 + olhar_dy, iw, ih), iris_qimg)  # type: ignore[arg-type]
                p.restore()
            p.restore()

        # ── 4. Piscada natural com a própria textura CRT da pálpebra ──────────
        if self._piscada > 0.015:
            p.save()
            p.translate(x0, y0)
            p.scale(sx, sy)
            for olho in self._olhos_camadas:
                path_olho = olho["path_palpebra"]  # type: ignore[assignment]
                bx, by, bw, bh = olho["bbox"]  # type: ignore[misc]
                palp_qimg = olho["palp_qimg"]  # type: ignore[assignment]
                l0, l1, l2, l3 = olho["lash_pts"]  # type: ignore[misc]
                b0, b1, b2 = olho["brow_pts"]  # type: ignore[misc]

                fecho = max(0.0, min(1.0, self._piscada))
                lid_y = (by + 2.0) + (bh - 10.0) * fecho

                p.save()
                p.setClipPath(path_olho)  # type: ignore[arg-type]
                p.drawImage(
                    QRectF(bx - 2.0, by - 2.0, bw + 4.0, max(1.0, lid_y - by + 5.0)),
                    palp_qimg,  # type: ignore[arg-type]
                    QRectF(0.0, 0.0, bw + 4.0, max(1.0, lid_y - by + 5.0)),
                )
                p.restore()

                p.setBrush(Qt.BrushStyle.NoBrush)
                y_l0 = l0[1] + (bh * 0.25) * fecho
                y_l3 = l3[1] + (bh * 0.22) * fecho
                cy1 = l1[1] + (lid_y - l1[1] + 2.0) * fecho
                cy2 = l2[1] + (lid_y - l2[1] + 2.0) * fecho
                palp_arc = QPainterPath()
                palp_arc.moveTo(l0[0] + 3.0, y_l0)
                palp_arc.cubicTo(l1[0], cy1, l2[0], cy2, l3[0] - 2.0, y_l3)
                p.setPen(
                    QPen(
                        QColor(14, 40, 44, 235),
                        2.3,
                        Qt.PenStyle.SolidLine,
                        Qt.PenCapStyle.RoundCap,
                    )
                )
                p.drawPath(palp_arc)

                if self._sobrancelha > 0.08:
                    sobr = QPainterPath()
                    dy_s = -self._sobrancelha * 1.8
                    sobr.moveTo(b0[0], b0[1] + dy_s)
                    sobr.quadTo(b1[0], b1[1] + dy_s, b2[0], b2[1] + dy_s)
                    p.setPen(QPen(QColor(22, 62, 64, 95), 1.3))
                    p.drawPath(sobr)
            p.restore()

        # ── 5. Boca articulada pelos visemas integrada à textura CRT ──────────
        if self._boca_abertura >= 0.045 and self._patch_sem_boca is not None:
            p.drawImage(
                QRectF(x0 + 296.0 * sx, y0 + 304.0 * sy, 44.0 * sx, 28.0 * sy),
                self._patch_sem_boca,
            )

            ab = self._boca_abertura
            lg = self._boca_largura
            drop_b = ab * 1.4
            mcx = x0 + 317.5 * sx
            mcy = y0 + (316.5 + drop_b) * sy
            mw = sx * max(5.5, min(16.0, 10.0 + 4.6 * lg + 1.1 * (1.0 - ab)))
            mh = sy * max(1.6, 12.6 * ab)

            boca = QPainterPath()
            boca.moveTo(mcx - mw, mcy - mh * 0.14)
            boca.quadTo(mcx, mcy - mh * 0.42, mcx + mw, mcy - mh * 0.14)
            boca.cubicTo(
                mcx + mw * 0.88, mcy + mh * 1.08,
                mcx - mw * 0.88, mcy + mh * 1.08,
                mcx - mw, mcy - mh * 0.14,
            )
            boca.closeSubpath()

            p.save()
            p.setClipPath(boca)
            grad_boca = QLinearGradient(mcx, mcy - mh * 0.4, mcx, mcy + mh * 1.1)
            grad_boca.setColorAt(0.0, QColor(12, 36, 42, 238))
            grad_boca.setColorAt(0.65, QColor(22, 66, 70, 224))
            grad_boca.setColorAt(1.0, QColor(42, 114, 110, 210))
            p.fillPath(boca, QBrush(grad_boca))
            if ab > 0.30:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(QColor(156, 230, 216, 150)))
                p.drawRect(QRectF(mcx - mw * 0.72, mcy - mh * 0.40, mw * 1.44, mh * 0.38))
            p.setPen(QPen(QColor(118, 217, 197, 26), max(1.0, sy)))
            p.drawLine(QLineF(mcx - mw, mcy + mh * 0.18, mcx + mw, mcy + mh * 0.18))
            p.restore()

            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(18, 66, 72, 215), max(1.1, 1.4 * sx)))
            p.drawPath(boca)
            p.setPen(QPen(QColor(58, 148, 138, 95), max(1.0, 1.2 * sx)))
            p.drawLine(QLineF(mcx - mw * 0.42, mcy + mh * 1.15, mcx + mw * 0.42, mcy + mh * 1.15))

        # ── 6. Véu sutil quando em mudo + linhas cromáticas sutis de glitch ───
        if self._mudo:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(QColor(8, 16, 24, 92)))
            p.drawEllipse(QRectF(x0 + draw_w * 0.10, y0 + draw_h * 0.06, draw_w * 0.80, draw_h * 0.88))

        if glitch:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(_col(QColor(ACC), 85)))
            p.drawRect(QRectF(x0 + draw_w * 0.12, y0 + draw_h * 0.41, draw_w * 0.76, max(1.8, 2.4 * sy)))
            p.setBrush(QBrush(_col(QColor(PRI), 80)))
            p.drawRect(QRectF(x0 + draw_w * 0.15, y0 + draw_h * 0.56, draw_w * 0.70, max(1.8, 2.2 * sy)))
            p.setBrush(QBrush(QColor(79, 148, 186, 75)))
            p.drawRect(QRectF(x0 + draw_w * 0.14, y0 + draw_h * 0.24, draw_w * 0.72, max(1.8, 2.2 * sy)))

        p.restore()

    def _desenhar_retrato_local(
        self,
        p: QPainter,
        cx: float,
        cy: float,
        r: float,
        main: QColor,
        acc: QColor,
        glitch: bool,
    ) -> None:
        assert self._retrato_img is not None
        diam = max(48, int(r * 1.42))
        if self._retrato_cache_pm is None or self._retrato_cache_lado != diam:
            escalada = self._retrato_img.scaled(
                diam,
                diam,
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
            ox = max(0, (escalada.width() - diam) // 2)
            oy = max(0, (escalada.height() - diam) // 2)
            recortada = escalada.copy(ox, oy, diam, diam)
            self._retrato_cache_pm = QPixmap.fromImage(recortada)
            self._retrato_cache_lado = diam

        px = cx + self._olhar_x * 4.0
        py = cy + self._olhar_y * 3.0 + self._breath * 1.8 + self._speech_nod * 3.0
        rad = diam / 2.0

        p.save()
        clip = QPainterPath()
        clip.addEllipse(QRectF(px - rad, py - rad, diam, diam))
        p.setClipPath(clip)
        p.drawPixmap(QPointF(px - rad, py - rad), self._retrato_cache_pm)
        p.fillRect(QRectF(px - rad, py - rad, diam, diam), _col(main, 22))
        p.restore()

        p.setPen(QPen(_col(acc if self._falando else main, 190), 1.8))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QRectF(px - rad, py - rad, diam, diam))

        mx = px
        my = py + rad * 0.62
        mw = rad * (0.20 + 0.10 * self._boca_largura)
        mh = max(2.0, rad * 0.14 * self._boca_abertura)
        p.setPen(QPen(_col(acc if self._falando else main, 210), 1.5))
        p.setBrush(QBrush(QColor(16, 24, 30, 200)) if mh > 3.5 else Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(mx - mw, my - mh / 2.0, mw * 2.0, mh), mh / 2.0, mh / 2.0)

        if glitch:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(_col(QColor(ACC), 60)))
            p.drawRect(QRectF(px - rad * 0.9, py - rad * 0.25, rad * 1.8, 3.0))

    def _desenhar_holograma_lain(
        self,
        p: QPainter,
        bx: float,
        by: float,
        r: float,
        main: QColor,
        acc: QColor,
        glitch: bool,
    ) -> None:
        """Fallback vetorial caso nenhuma imagem de referência esteja disponível."""
        s = r * 0.50
        hx = bx + self._olhar_x * 0.042 * s
        hy = by - 0.14 * s + self._breath * 0.018 * s + self._speech_nod * 0.028 * s

        c_cabelo = _lerp_cor(QColor(42, 38, 44), main, 0.34, 200)
        c_borda = _col(main, 165)
        c_pele = _lerp_cor(QColor(180, 218, 220), main, 0.32, 52)
        c_linha = _col(main, 200)

        rosto = QPainterPath()
        rosto.moveTo(hx - 0.47 * s, hy - 0.14 * s)
        rosto.cubicTo(hx - 0.49 * s, hy - 0.62 * s, hx - 0.24 * s, hy - 0.82 * s, hx, hy - 0.82 * s)
        rosto.cubicTo(hx + 0.24 * s, hy - 0.82 * s, hx + 0.49 * s, hy - 0.62 * s, hx + 0.47 * s, hy - 0.14 * s)
        rosto.cubicTo(hx + 0.46 * s, hy + 0.20 * s, hx + 0.31 * s, hy + 0.44 * s, hx, hy + 0.62 * s)
        rosto.cubicTo(hx - 0.31 * s, hy + 0.44 * s, hx - 0.46 * s, hy + 0.20 * s, hx - 0.47 * s, hy - 0.14 * s)
        rosto.closeSubpath()
        p.setBrush(QBrush(c_pele))
        p.setPen(QPen(c_linha, max(1.2, s * 0.017)))
        p.drawPath(rosto)

        for lado in (-1.0, 1.0):
            ex = hx + lado * 0.215 * s
            ey = hy + 0.045 * s
            ew = 0.14 * s
            eh = 0.11 * s * max(0.05, 1.0 - 0.94 * self._piscada)
            p.setBrush(QBrush(_col(acc if self._falando else main, 190)))
            p.setPen(QPen(c_linha, max(1.2, s * 0.018)))
            p.drawEllipse(QRectF(ex - ew * 0.7, ey - eh * 0.7, ew * 1.4, eh * 1.4))

        mx, my = hx, hy + 0.415 * s
        mw = s * (0.09 + 0.05 * self._boca_largura)
        mh = s * 0.11 * self._boca_abertura
        if self._boca_abertura < 0.05:
            p.drawLine(QLineF(mx - mw * 0.7, my, mx + mw * 0.7, my))
        else:
            p.setBrush(QBrush(QColor(14, 20, 26, 225)))
            p.drawEllipse(QRectF(mx - mw, my - mh * 0.4, mw * 2.0, mh * 1.4))

        cabelo = QPainterPath()
        cabelo.moveTo(hx - 0.50 * s, hy - 0.24 * s)
        cabelo.cubicTo(hx - 0.48 * s, hy - 0.76 * s, hx + 0.48 * s, hy - 0.76 * s, hx + 0.50 * s, hy - 0.22 * s)
        cabelo.lineTo(hx + 0.34 * s, hy - 0.16 * s)
        cabelo.lineTo(hx, hy - 0.12 * s)
        cabelo.lineTo(hx - 0.36 * s, hy - 0.16 * s)
        cabelo.closeSubpath()
        p.setBrush(QBrush(c_cabelo))
        p.setPen(QPen(c_borda, max(1.1, s * 0.015)))
        p.drawPath(cabelo)

        if glitch:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(_col(QColor(ACC), 68)))
            p.drawRect(QRectF(hx - 0.70 * s, hy - 0.20 * s, 1.40 * s, 2.5))

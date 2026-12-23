"""Coletor de telemetria Linux (/proc e /sys) e painel esquerdo estilo Ultron."""

from __future__ import annotations

from collections.abc import Iterable
import ctypes
from dataclasses import dataclass
from pathlib import Path
import platform
import threading
import time

from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget

from ui_estilo import (
    ACC,
    ACC_SOFT,
    AMBER,
    BAR_BG_RGBA,
    BORDER,
    BORDER_B,
    BORDER_RGB_ALPHA,
    CYAN_SOFT,
    GREEN,
    PANEL2_RGBA,
    PANEL2_RGB_ALPHA,
    PANEL_RGBA,
    PRI,
    TEXT_DIM,
    TEXT_MED,
    qcol,
)

_PRIORIDADE_HWMON: tuple[str, ...] = (
    "coretemp",
    "k10temp",
    "zenpower",
    "cpu_thermal",
    "acpitz",
    "thinkpad",
)


@dataclass(frozen=True)
class SnapshotSistema:
    """Fotografia instantânea das métricas de hardware e sessão."""

    cpu_pct: float = 0.0
    mem_pct: float = 0.0
    net_mb_s: float = 0.0
    gpu_pct: float = -1.0
    temp_c: float = -1.0
    uptime_s: float = 0.0
    proc_count: int = 0
    bat_pct: int | None = None
    bat_status: str = ""


def _parsear_proc_stat(conteudo: str) -> tuple[int, int] | None:
    """Extrai (idle_total, total) da linha agregada 'cpu' de /proc/stat."""
    for linha in conteudo.splitlines():
        partes = linha.split()
        if len(partes) >= 5 and partes[0] == "cpu":
            try:
                vals = [int(x) for x in partes[1:]]
            except ValueError:
                return None
            idle_total = vals[3] + (vals[4] if len(vals) > 4 else 0)
            return idle_total, sum(vals)
    return None


def _parsear_proc_meminfo(conteudo: str) -> float:
    """Calcula percentual de memória usada a partir de /proc/meminfo."""
    valores: dict[str, int] = {}
    for linha in conteudo.splitlines():
        if ":" not in linha:
            continue
        chave, resto = linha.split(":", 1)
        pedacos = resto.split()
        if pedacos:
            try:
                valores[chave.strip()] = int(pedacos[0])
            except ValueError:
                continue
    total = valores.get("MemTotal", 0)
    if total <= 0:
        return 0.0
    disponivel = valores.get("MemAvailable")
    if disponivel is None:
        disponivel = (
            valores.get("MemFree", 0)
            + valores.get("Buffers", 0)
            + valores.get("Cached", 0)
        )
    usada = max(0, min(total, total - disponivel))
    return (usada / float(total)) * 100.0


def _parsear_proc_net_dev(conteudo: str) -> int:
    """Soma bytes recebidos + transmitidos de interfaces não-loopback em /proc/net/dev."""
    total = 0
    for linha in conteudo.splitlines():
        if ":" not in linha:
            continue
        iface, dados = linha.split(":", 1)
        if iface.strip() == "lo":
            continue
        cols = dados.split()
        if len(cols) < 9:
            continue
        try:
            total += int(cols[0]) + int(cols[8])
        except ValueError:
            continue
    return total


def _ler_texto(caminho: Path) -> str | None:
    try:
        return caminho.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return None


def _ler_gpu_pct(cache_nvml: dict[str, object]) -> float:
    """Obtém uso aproximado da GPU via NVML, sysfs AMD ou frequência ativa Intel."""
    if cache_nvml.get("ok") is not False:
        try:
            class _Util(ctypes.Structure):
                _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

            nv = cache_nvml.get("lib")
            dev = cache_nvml.get("dev")
            if nv is None or dev is None:
                lib_nvml = ctypes.CDLL("libnvidia-ml.so.1")
                lib_nvml.nvmlInit_v2()
                handle = ctypes.c_void_p()
                rc = lib_nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle))
                if rc != 0:
                    raise OSError("nvml handle falhou")
                cache_nvml["lib"] = lib_nvml
                cache_nvml["dev"] = handle
                cache_nvml["ok"] = True
                nv, dev = lib_nvml, handle
            util = _Util()
            if nv.nvmlDeviceGetUtilizationRates(dev, ctypes.byref(util)) == 0:  # type: ignore[attr-defined]
                return max(0.0, min(100.0, float(util.gpu)))
        except Exception:
            cache_nvml["ok"] = False

    drm = Path("/sys/class/drm")
    if drm.is_dir():
        for busy in sorted(drm.glob("card*/device/gpu_busy_percent")):
            txt = _ler_texto(busy)
            if txt is not None:
                try:
                    return max(0.0, min(100.0, float(txt)))
                except ValueError:
                    pass

        for card_dir in sorted(drm.glob("card*")):
            act_txt = _ler_texto(card_dir / "gt_act_freq_mhz")
            if act_txt is None:
                act_txt = _ler_texto(card_dir / "gt_cur_freq_mhz")
            max_txt = _ler_texto(card_dir / "gt_max_freq_mhz") or _ler_texto(
                card_dir / "gt_RP0_freq_mhz"
            )
            if act_txt is None or max_txt is None:
                continue
            try:
                act_mhz = float(act_txt)
                max_mhz = float(max_txt)
            except ValueError:
                continue
            if max_mhz <= 0.0:
                continue
            if act_mhz <= 0.0:
                return 0.0
            return max(0.0, min(100.0, (act_mhz / max_mhz) * 100.0))

    return -1.0


def _ler_temp_inputs(hwmon_dir: Path) -> float | None:
    candidatos: Iterable[Path] = [hwmon_dir / "temp1_input", *sorted(hwmon_dir.glob("temp*_input"))]
    for arq in candidatos:
        txt = _ler_texto(arq)
        if txt is None:
            continue
        try:
            temp_c = float(txt) / 1000.0
        except ValueError:
            continue
        if 0.0 < temp_c < 130.0:
            return temp_c
    return None


def _ler_temp_c() -> float:
    """Lê temperatura de CPU/sistema via sysfs hwmon ou thermal_zone."""
    hwmon_base = Path("/sys/class/hwmon")
    if hwmon_base.is_dir():
        por_nome: dict[str, list[Path]] = {}
        outros: list[Path] = []
        for nome_arq in sorted(hwmon_base.glob("hwmon*/name")):
            nome = _ler_texto(nome_arq) or ""
            pasta = nome_arq.parent
            if nome in _PRIORIDADE_HWMON:
                por_nome.setdefault(nome, []).append(pasta)
            else:
                outros.append(pasta)

        for driver in _PRIORIDADE_HWMON:
            for pasta in por_nome.get(driver, []):
                temp = _ler_temp_inputs(pasta)
                if temp is not None:
                    return temp
        for pasta in outros:
            temp = _ler_temp_inputs(pasta)
            if temp is not None:
                return temp

    thermal_base = Path("/sys/class/thermal")
    if thermal_base.is_dir():
        for zona in sorted(thermal_base.glob("thermal_zone*/temp")):
            txt = _ler_texto(zona)
            if txt is None:
                continue
            try:
                temp_c = float(txt) / 1000.0
            except ValueError:
                continue
            if 0.0 < temp_c < 130.0:
                return temp_c

    return -1.0


def _ler_uptime_s() -> float:
    txt = _ler_texto(Path("/proc/uptime"))
    if not txt:
        return 0.0
    try:
        return max(0.0, float(txt.split()[0]))
    except (ValueError, IndexError):
        return 0.0


def _contar_processos() -> int:
    try:
        return sum(
            1
            for item in Path("/proc").iterdir()
            if item.name.isascii() and item.name.isdigit() and item.is_dir()
        )
    except OSError:
        return 0


def _ler_bateria() -> tuple[int | None, str]:
    psu = Path("/sys/class/power_supply")
    if not psu.is_dir():
        return None, ""
    for bat in sorted(psu.glob("BAT*")):
        cap_txt = _ler_texto(bat / "capacity")
        if cap_txt is None:
            continue
        try:
            pct = max(0, min(100, int(cap_txt)))
        except ValueError:
            continue
        status = _ler_texto(bat / "status") or ""
        return pct, status
    return None, ""


def formatar_uptime(segundos: float) -> str:
    """Formata tempo de atividade em formato compacto (ex.: '03h 12m' ou '2d 04h')."""
    if segundos <= 0:
        return "--:--"
    total_min = int(segundos // 60)
    dias, rem_min = divmod(total_min, 24 * 60)
    horas, minutos = divmod(rem_min, 60)
    if dias > 0:
        return f"{dias}d {horas:02d}h"
    return f"{horas:02d}h {minutos:02d}m"


class ColetorTelemetria:
    """Thread leve em segundo plano para coleta periódica de /proc e /sys."""

    def __init__(self, intervalo_s: float = 2.0) -> None:
        self._intervalo_s = max(0.5, float(intervalo_s))
        self._lock = threading.Lock()
        self._parar_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._snap = SnapshotSistema()
        self._ultimo_stat: tuple[int, int] | None = None
        self._ultimo_net_bytes: int | None = None
        self._ultimo_net_t = 0.0
        self._ciclo = 0
        self._cache_nvml: dict[str, object] = {}

    def iniciar(self) -> None:
        """Executa leitura inicial e inicia coleta periódica em thread daemon."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._parar_evt.clear()
        self._atualizar_uma_vez(forcar_lento=True)
        with self._lock:
            self._thread = threading.Thread(
                target=self._loop,
                name="lain-telemetria",
                daemon=True,
            )
            self._thread.start()

    def parar(self) -> None:
        """Sinaliza parada imediata e aguarda o fim da thread de coleta."""
        self._parar_evt.set()
        with self._lock:
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        with self._lock:
            if thread is not threading.current_thread():
                self._thread = None

    def snapshot(self) -> SnapshotSistema:
        """Retorna a última fotografia coletada de forma thread-safe."""
        with self._lock:
            return self._snap

    def _loop(self) -> None:
        while not self._parar_evt.wait(self._intervalo_s):
            try:
                self._atualizar_uma_vez(forcar_lento=False)
            except Exception:
                pass

    def _atualizar_uma_vez(self, *, forcar_lento: bool) -> None:
        stat_txt = _ler_texto(Path("/proc/stat"))
        cpu_pct = self._snap.cpu_pct
        if stat_txt:
            atual = _parsear_proc_stat(stat_txt)
            if atual is not None:
                if self._ultimo_stat is not None:
                    d_idle = atual[0] - self._ultimo_stat[0]
                    d_total = atual[1] - self._ultimo_stat[1]
                    if d_total > 0:
                        cpu_pct = max(0.0, min(100.0, (1.0 - (d_idle / float(d_total))) * 100.0))
                self._ultimo_stat = atual

        mem_txt = _ler_texto(Path("/proc/meminfo"))
        mem_pct = _parsear_proc_meminfo(mem_txt) if mem_txt else self._snap.mem_pct

        net_txt = _ler_texto(Path("/proc/net/dev"))
        agora = time.monotonic()
        net_mb_s = 0.0
        if net_txt:
            bytes_atual = _parsear_proc_net_dev(net_txt)
            if self._ultimo_net_bytes is not None and agora > self._ultimo_net_t:
                delta_b = max(0, bytes_atual - self._ultimo_net_bytes)
                net_mb_s = (delta_b / (agora - self._ultimo_net_t)) / (1024.0 * 1024.0)
            self._ultimo_net_bytes = bytes_atual
            self._ultimo_net_t = agora

        self._ciclo = (self._ciclo + 1) % 3
        if forcar_lento or self._ciclo == 1:
            gpu_pct = _ler_gpu_pct(self._cache_nvml)
            temp_c = _ler_temp_c()
        else:
            gpu_pct = self._snap.gpu_pct
            temp_c = self._snap.temp_c

        uptime_s = _ler_uptime_s()
        proc_count = _contar_processos()
        bat_pct, bat_status = _ler_bateria()

        novo = SnapshotSistema(
            cpu_pct=cpu_pct,
            mem_pct=mem_pct,
            net_mb_s=net_mb_s,
            gpu_pct=gpu_pct,
            temp_c=temp_c,
            uptime_s=uptime_s,
            proc_count=proc_count,
            bat_pct=bat_pct,
            bat_status=bat_status,
        )
        with self._lock:
            self._snap = novo


class BarraMetrica(QWidget):
    """Barra compacta translúcida para métricas de telemetria."""

    def __init__(self, rotulo: str, cor: str = PRI, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._rotulo = rotulo
        self._cor = cor
        self._valor = 0.0
        self._texto = "--"
        self.setFixedHeight(38)
        self.setMinimumWidth(80)

    def set_valor(self, pct: float, texto: str) -> None:
        v = max(0.0, min(100.0, float(pct)))
        if v == self._valor and texto == self._texto:
            return
        self._valor = v
        self._texto = texto
        self.update()

    def paintEvent(self, _evento) -> None:  # type: ignore[override]
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()

        p.setBrush(QBrush(QColor(*PANEL2_RGB_ALPHA)))
        p.setPen(QPen(QColor(*BORDER_RGB_ALPHA), 1))
        p.drawRoundedRect(QRectF(1, 1, w - 2, h - 2), 4, 4)

        bar_h = 4
        bar_y = h - bar_h - 5
        bar_w = max(8, w - 12)
        bar_x = 6
        fill_w = int(bar_w * self._valor / 100.0)

        p.setBrush(QBrush(QColor(*BAR_BG_RGBA)))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(bar_x, bar_y, bar_w, bar_h), 2, 2)

        if self._valor > 85.0:
            bar_col = qcol(ACC)
        elif self._valor > 65.0:
            bar_col = qcol(AMBER)
        else:
            bar_col = qcol(self._cor)

        if fill_w > 0:
            p.setBrush(QBrush(bar_col))
            p.drawRoundedRect(QRectF(bar_x, bar_y, fill_w, bar_h), 2, 2)

        p.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        p.setPen(QPen(qcol(TEXT_MED), 1))
        p.drawText(
            QRectF(8, 4, 54, 16),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            self._rotulo,
        )

        p.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
        p.setPen(QPen(bar_col if self._texto not in ("--", "N/D") else qcol(TEXT_DIM), 1))
        p.drawText(
            QRectF(0, 4, w - 8, 16),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            self._texto,
        )
        p.end()


class PainelTelemetria(QWidget):
    """Coluna esquerda com métricas de hardware, sessão e badges táticos."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PainelTelemetria")
        self.setFixedWidth(156)
        self.setStyleSheet(
            f"""
            QWidget#PainelTelemetria {{
                background: {PANEL_RGBA};
                border-right: 1px solid {BORDER};
            }}
            """
        )

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 10, 8, 10)
        lay.setSpacing(6)

        hdr = QLabel("◈ TELEMETRIA")
        hdr.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        hdr.setStyleSheet(
            f"color: {PRI}; background: transparent; "
            f"border-bottom: 1px solid {BORDER}; padding-bottom: 4px; letter-spacing: 1px;"
        )
        lay.addWidget(hdr)
        lay.addSpacing(2)

        self._bar_cpu = BarraMetrica("CPU", PRI)
        self._bar_mem = BarraMetrica("MEM", CYAN_SOFT)
        self._bar_net = BarraMetrica("REDE", GREEN)
        self._bar_gpu = BarraMetrica("GPU", AMBER)
        self._bar_tmp = BarraMetrica("TEMP", ACC_SOFT)
        for barra in (
            self._bar_cpu,
            self._bar_mem,
            self._bar_net,
            self._bar_gpu,
            self._bar_tmp,
        ):
            lay.addWidget(barra)

        lay.addSpacing(4)

        info_card = QWidget()
        info_card.setObjectName("InfoCard")
        info_card.setStyleSheet(
            f"""
            QWidget#InfoCard {{
                background: {PANEL2_RGBA};
                border: 1px solid {BORDER};
                border-radius: 4px;
            }}
            """
        )
        ip_lay = QVBoxLayout(info_card)
        ip_lay.setContentsMargins(6, 5, 6, 5)
        ip_lay.setSpacing(2)

        self._lbl_uptime = QLabel("ATIV  --:--")
        self._lbl_uptime.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        self._lbl_uptime.setStyleSheet(f"color: {GREEN}; background: transparent;")
        ip_lay.addWidget(self._lbl_uptime)

        self._lbl_proc = QLabel("PROC  --")
        self._lbl_proc.setFont(QFont("Consolas", 8))
        self._lbl_proc.setStyleSheet(f"color: {TEXT_MED}; background: transparent;")
        ip_lay.addWidget(self._lbl_proc)

        self._lbl_bat = QLabel("BAT   --")
        self._lbl_bat.setFont(QFont("Consolas", 8))
        self._lbl_bat.setStyleSheet(f"color: {PRI}; background: transparent;")
        self._lbl_bat.hide()
        ip_lay.addWidget(self._lbl_bat)

        sys_nome = {"Windows": "WIN", "Darwin": "macOS", "Linux": "LINUX"}.get(
            platform.system(), platform.system().upper()
        )
        lbl_so = QLabel(f"SO    {sys_nome}")
        lbl_so.setFont(QFont("Consolas", 8))
        lbl_so.setStyleSheet(f"color: {CYAN_SOFT}; background: transparent;")
        ip_lay.addWidget(lbl_so)
        lay.addWidget(info_card)

        lay.addStretch()

        self._badge_nucleo = self._criar_badge("NÚCLEO IA\nCONECTADA", GREEN)
        self._badge_canal = self._criar_badge("MICROFONE\nINATIVO", TEXT_DIM)
        self._badge_mem = self._criar_badge("MEMÓRIA\n0/10 FATOS", PRI)
        for badge in (self._badge_nucleo, self._badge_canal, self._badge_mem):
            lay.addWidget(badge)

    @staticmethod
    def _criar_badge(texto: str, cor: str) -> QLabel:
        lbl = QLabel(texto)
        lbl.setFont(QFont("Consolas", 7, QFont.Weight.Bold))
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setStyleSheet(
            f"color: {cor}; background: {PANEL2_RGBA}; "
            f"border: 1px solid {BORDER_B}; border-radius: 3px; padding: 4px;"
        )
        return lbl

    @staticmethod
    def _aplicar_badge(lbl: QLabel, texto: str, cor: str) -> None:
        lbl.setText(texto)
        lbl.setStyleSheet(
            f"color: {cor}; background: {PANEL2_RGBA}; "
            f"border: 1px solid {BORDER_B}; border-radius: 3px; padding: 4px;"
        )

    def atualizar(self, snap: SnapshotSistema) -> None:
        """Atualiza barras e cartão de sistema com o último snapshot."""
        self._bar_cpu.set_valor(snap.cpu_pct, f"{snap.cpu_pct:.0f}%")
        self._bar_mem.set_valor(snap.mem_pct, f"{snap.mem_pct:.0f}%")

        if snap.net_mb_s <= 0.001:
            net_txt = "0.0M"
        elif snap.net_mb_s < 0.1:
            net_txt = f"{snap.net_mb_s * 1024.0:.0f}K"
        else:
            net_txt = f"{snap.net_mb_s:.1f}M"
        self._bar_net.set_valor(min(100.0, snap.net_mb_s * 10.0), net_txt)

        if snap.gpu_pct >= 0.0:
            self._bar_gpu.set_valor(snap.gpu_pct, f"{snap.gpu_pct:.0f}%")
        else:
            self._bar_gpu.set_valor(0.0, "N/D")

        if snap.temp_c >= 0.0:
            self._bar_tmp.set_valor(snap.temp_c, f"{snap.temp_c:.0f}°C")
        else:
            self._bar_tmp.set_valor(0.0, "N/D")

        self._lbl_uptime.setText(f"ATIV  {formatar_uptime(snap.uptime_s)}")
        self._lbl_proc.setText(
            f"PROC  {snap.proc_count}" if snap.proc_count > 0 else "PROC  --"
        )
        if snap.bat_pct is not None:
            raio = "⚡" if snap.bat_status == "Charging" else ""
            cor_bat = AMBER if snap.bat_pct <= 20 and snap.bat_status != "Charging" else PRI
            self._lbl_bat.setText(f"BAT   {snap.bat_pct}% {raio}".rstrip())
            self._lbl_bat.setStyleSheet(f"color: {cor_bat}; background: transparent;")
            self._lbl_bat.show()
        else:
            self._lbl_bat.hide()

    def atualizar_badges(
        self,
        *,
        estado: str,
        escuta_ativa: bool,
        mic_disponivel: bool,
        mudo: bool,
        total_fatos: int,
        memoria_disponivel: bool,
    ) -> None:
        """Atualiza os 3 badges táticos do rodapé conforme estado vivo da Lain."""
        est = estado.upper()
        if mudo:
            self._aplicar_badge(self._badge_nucleo, "NÚCLEO IA\nSILENCIADA", TEXT_DIM)
        elif est == "THINKING":
            self._aplicar_badge(self._badge_nucleo, "NÚCLEO IA\nPROCESSANDO", AMBER)
        elif est == "LISTENING":
            self._aplicar_badge(self._badge_nucleo, "NÚCLEO IA\nOUVINDO", GREEN)
        elif est == "SPEAKING":
            self._aplicar_badge(self._badge_nucleo, "NÚCLEO IA\nFALANDO", PRI)
        else:
            self._aplicar_badge(self._badge_nucleo, "NÚCLEO IA\nCONECTADA", GREEN)

        if escuta_ativa:
            self._aplicar_badge(self._badge_canal, "MÃOS-LIVRES\nATIVO", GREEN)
        elif mic_disponivel:
            self._aplicar_badge(self._badge_canal, "MICROFONE\nSOB DEMANDA", PRI)
        else:
            self._aplicar_badge(self._badge_canal, "MICROFONE\nINATIVO", TEXT_DIM)

        if memoria_disponivel:
            self._aplicar_badge(self._badge_mem, f"MEMÓRIA\n{total_fatos}/10 FATOS", PRI)
        else:
            self._aplicar_badge(self._badge_mem, "MEMÓRIA\nINDISPONÍVEL", TEXT_DIM)

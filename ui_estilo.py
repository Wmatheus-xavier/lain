"""Paleta CRT alinhada a base/lain tv.webp e tokens de transparência (0.75)."""

from PyQt6.QtGui import QColor

OPACIDADE_FUNDO = 0.75
ALPHA_FUNDO = int(round(255 * OPACIDADE_FUNDO))  # 191
BG_RGB: tuple[int, int, int] = (4, 18, 36)

# Cores principais extraídas da referência base/lain tv.webp
PRI = "#8edbcb"       # menta-ciano CRT do rosto da Lain
PRI_DIM = "#4b8985"   # teal fosco do grampo em X
PRI_GHO = "#11384f"   # grade sutil azul-petróleo
CYAN_SOFT = "#4f94ba"  # azul CRT luminoso do reflexo no pescoço
ACC = "#e04862"       # carmesim-rosa CRT de glitch / alerta crítico
ACC_SOFT = "#e57a8a"  # coral-rosa legível em texto / ações de parada
AMBER = "#e6ba6e"     # âmbar fósforo para pensando / alerta médio
GREEN = "#58e8c0"     # esmeralda-menta CRT para ouvindo / mãos-livres ativo

TEXT = "#e2f5f2"
TEXT_MED = "#8ab7be"
TEXT_DIM = "#4f7c8c"
WHITE = "#f4fffe"

# Superfícies translúcidas sobre o fundo 0.75 da janela
PANEL_RGBA = "rgba(5, 22, 42, 148)"
PANEL2_RGBA = "rgba(8, 34, 58, 175)"
LOG_RGBA = "rgba(3, 14, 28, 135)"
BORDER = "rgba(75, 145, 158, 95)"
BORDER_B = "rgba(110, 198, 194, 155)"
BORDER_ACC = "rgba(224, 72, 98, 175)"
DRAWER_RGBA = "rgba(5, 20, 38, 236)"
BANNER_RGBA = "rgba(5, 19, 34, 236)"
HOVER_PRI_RGBA = "rgba(142, 219, 203, 36)"
CHECKED_PRI_RGBA = "rgba(142, 219, 203, 30)"
CHECKED_GREEN_RGBA = "rgba(88, 232, 192, 34)"
HOVER_ACC_RGBA = "rgba(224, 72, 98, 42)"
BAR_BG_RGBA: tuple[int, int, int, int] = (10, 40, 64, 165)
PANEL2_RGB_ALPHA: tuple[int, int, int, int] = (8, 34, 58, 175)
BORDER_RGB_ALPHA: tuple[int, int, int, int] = (75, 145, 158, 95)

FONTE_MONO = "Consolas, DejaVu Sans Mono, Monospace"


def qcol(hex_str: str, alpha: int = 255) -> QColor:
    """Converte código hexadecimal (#RRGGBB) para QColor com alfa explícito."""
    cor = QColor(hex_str)
    cor.setAlpha(max(0, min(255, int(alpha))))
    return cor


def bg_qcolor(alpha: int = ALPHA_FUNDO) -> QColor:
    """Retorna a cor base de fundo da janela com opacidade configurada (padrão 0.75)."""
    r, g, b = BG_RGB
    return QColor(r, g, b, max(0, min(255, int(alpha))))

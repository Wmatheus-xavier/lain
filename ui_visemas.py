"""Extrator híbrido de visemas (texto PT-BR/latino + análise acústica por formantes PCM)."""

from __future__ import annotations

from bisect import bisect_left
import unicodedata

import numpy as np

PASSO_VISEMA_S = 0.02

# (abertura 0..1, largura -1..+1, fechamento bilabial/labiodental 0..1)
VISEMES: dict[str, tuple[float, float, float]] = {
    "REST": (0.00, 0.00, 0.00),
    "AA": (0.92, -0.05, 0.00),
    "E": (0.52, 0.42, 0.00),
    "I": (0.20, 0.62, 0.00),
    "O": (0.55, -0.52, 0.00),
    "U": (0.26, -0.74, 0.00),
    "MBP": (0.00, 0.00, 1.00),
    "FV": (0.10, 0.22, 0.55),
    "S": (0.16, 0.42, 0.00),
    "L": (0.36, 0.18, 0.00),
    "TD": (0.28, 0.12, 0.00),
    "K": (0.30, -0.04, 0.00),
    "R": (0.28, -0.16, 0.00),
}

_DUR: dict[str, float] = {
    "REST": 1.0,
    "AA": 1.15,
    "E": 1.05,
    "I": 1.0,
    "O": 1.1,
    "U": 1.05,
    "MBP": 0.5,
    "FV": 0.8,
    "S": 0.9,
    "L": 0.65,
    "TD": 0.5,
    "K": 0.55,
    "R": 0.55,
}

_LETRA: dict[str, str] = {
    "a": "AA",
    "e": "E",
    "i": "I",
    "y": "I",
    "o": "O",
    "u": "U",
    "w": "U",
    "b": "MBP",
    "p": "MBP",
    "m": "MBP",
    "f": "FV",
    "v": "FV",
    "s": "S",
    "z": "S",
    "c": "S",
    "j": "S",
    "x": "S",
    "l": "L",
    "t": "TD",
    "d": "TD",
    "n": "TD",
    "k": "K",
    "g": "K",
    "h": "K",
    "q": "K",
    "r": "R",
}

_NAO_DECOMPOSTOS: dict[str, str] = {
    "ı": "i",
    "ø": "o",
    "đ": "d",
    "ħ": "h",
    "ŀ": "l",
    "ŧ": "t",
    "ß": "s",
    "æ": "a",
    "œ": "o",
    "þ": "t",
    "ð": "d",
    "ŋ": "n",
    "ł": "l",
}

_CIRILICO: dict[str, str] = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "j", "з": "z", "и": "i", "й": "i", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "h", "ц": "s", "ч": "s", "ш": "s", "щ": "s", "ъ": "",
    "ы": "i", "ь": "", "э": "e", "ю": "u", "я": "a",
    "і": "i", "ї": "i", "є": "e", "ґ": "g", "ў": "u",
}

_GREGO: dict[str, str] = {
    "α": "a", "β": "v", "γ": "g", "δ": "d", "ε": "e", "ζ": "z", "η": "i",
    "θ": "t", "ι": "i", "κ": "k", "λ": "l", "μ": "m", "ν": "n", "ξ": "s",
    "ο": "o", "π": "p", "ρ": "r", "σ": "s", "ς": "s", "τ": "t", "υ": "i",
    "φ": "f", "χ": "h", "ψ": "s", "ω": "o",
}

_DIGRAFOS: dict[str, str] = {
    "ch": "S",
    "lh": "L",
    "nh": "TD",
    "rr": "R",
    "ss": "S",
    "sc": "S",
    "qu": "K",
    "gu": "K",
    "sh": "S",
    "th": "TD",
    "ph": "FV",
    "oo": "U",
    "ou": "O",
    "ee": "I",
}

_PAUSA = set(".,;:!?…\n")
_MIN_COBERTURA = 0.55
_NIVEL_PISO = 0.008
_NIVEL_TOPO = 0.18


def _para_latino(ch: str) -> str:
    """Reduz um caractere para letra latina base [a-z] ou '' se não mapeável."""
    c = ch.lower()
    if "a" <= c <= "z":
        return c
    if c in _NAO_DECOMPOSTOS:
        return _NAO_DECOMPOSTOS[c]
    if c in _CIRILICO:
        return _CIRILICO[c]
    if c in _GREGO:
        return _GREGO[c]
    base = "".join(
        k for k in unicodedata.normalize("NFD", c) if not unicodedata.combining(k)
    )
    if len(base) == 1 and "a" <= base <= "z":
        return base
    if base and base != c:
        return _para_latino(base[0])
    return ""


def cobertura_latina(texto: str) -> float:
    """Retorna a fração das letras de `texto` redutíveis ao alfabeto latino."""
    letras = [c for c in (texto or "") if c.isalpha()]
    if not letras:
        return 0.0
    return sum(1 for c in letras if _para_latino(c)) / float(len(letras))


def texto_para_visemas(texto: str) -> list[tuple[str, float]]:
    """Converte texto falado em sequência de pares (visema, peso_duração)."""
    s = (texto or "").lower()
    if cobertura_latina(s) < _MIN_COBERTURA:
        return []

    saida: list[tuple[str, float]] = []
    i, n = 0, len(s)
    while i < n:
        ch = s[i]
        if ch in _PAUSA:
            saida.append(("REST", 1.4))
            i += 1
            continue
        if ch.isspace():
            if saida and saida[-1][0] != "REST":
                saida.append((saida[-1][0], 0.35))
            i += 1
            continue

        prox = _para_latino(s[i + 1]) if i + 1 < n else ""
        par = _para_latino(ch) + prox
        if len(par) == 2 and par in _DIGRAFOS:
            visema = _DIGRAFOS[par]
            i += 2
        else:
            base = _para_latino(ch)
            i += 1
            if not base:
                continue
            visema = _LETRA.get(base)
            if visema is None:
                continue

        if saida and saida[-1][0] == visema:
            continue
        saida.append((visema, _DUR[visema]))
    return saida


def extrair_visemas_pcm(
    samples: object,
    taxa: int = 24000,
    passo_s: float = PASSO_VISEMA_S,
) -> list[tuple[float, float, float]]:
    """Extrai quadros acústicos (nivel, abertura, largura) por bandas de formantes."""
    if taxa <= 0:
        return []
    try:
        x = np.asarray(samples, dtype=np.float32)
        if x.ndim > 1:
            x = x.mean(axis=1)
        x = x.reshape(-1)
        if x.size == 0:
            return []
    except Exception:
        return []

    hop = max(1, int(round(taxa * passo_s)))
    win = max(hop, int(round(taxa * 0.043)))
    janela = np.hanning(win).astype(np.float32)
    freqs = np.fft.rfftfreq(win, 1.0 / float(taxa))

    b_f1_lo = (freqs >= 150) & (freqs < 450)
    b_f1_hi = (freqs >= 450) & (freqs < 1100)
    b_f2_bk = (freqs >= 600) & (freqs < 1300)
    b_f2_fr = (freqs >= 1700) & (freqs < 3200)
    b_hiss = (freqs >= 3800) & (freqs < 8000)

    quadros: list[tuple[float, float, float]] = []
    for ini in range(0, x.size, hop):
        fatia_rms = x[ini : ini + hop]
        rms = float(np.sqrt(np.mean(fatia_rms * fatia_rms)))
        if rms <= _NIVEL_PISO:
            quadros.append((0.0, 0.0, 0.0))
            continue
        nivel = min(1.0, (rms - _NIVEL_PISO) / (_NIVEL_TOPO - _NIVEL_PISO))

        seg = x[ini : ini + win]
        if seg.size < win:
            seg = np.concatenate([seg, np.zeros(win - seg.size, dtype=np.float32)])
        mag = np.abs(np.fft.rfft((seg - float(seg.mean())) * janela))

        f1l = float(mag[b_f1_lo].sum())
        f1h = float(mag[b_f1_hi].sum())
        f2b = float(mag[b_f2_bk].sum())
        f2f = float(mag[b_f2_fr].sum())
        hiss = float(mag[b_hiss].sum())

        abertura = f1h / (f1l + f1h + 1e-6)
        largura = (f2f - f2b) / (f2f + f2b + 1e-6)
        largura *= (1.0 - abertura) ** 0.8
        h_ratio = hiss / (f1l + f1h + f2b + f2f + hiss + 1e-6)
        abertura *= 1.0 - 0.65 * min(1.0, h_ratio * 2.5)

        quadros.append(
            (
                float(nivel),
                float(min(1.0, max(0.0, abertura))),
                float(min(1.0, max(-1.0, largura))),
            )
        )
    return quadros


def gerar_trilha_visemas(
    samples: object,
    taxa: int = 24000,
    texto: str = "",
    passo_s: float = PASSO_VISEMA_S,
) -> tuple[tuple[float, float, float], ...]:
    """Funde a sequência fonética de `texto` com a linha do tempo acústica de `samples`."""
    quadros_audio = extrair_visemas_pcm(samples, taxa, passo_s)
    if not quadros_audio:
        return ()

    seq_texto = texto_para_visemas(texto)
    n_ativos = sum(1 for lv, _, _ in quadros_audio if lv > 0.0)
    if not seq_texto or n_ativos <= 0:
        return tuple(quadros_audio)

    acum: list[float] = []
    soma = 0.0
    for _, peso in seq_texto:
        soma += max(0.1, float(peso))
        acum.append(soma)
    peso_total = acum[-1]

    trilha: list[tuple[float, float, float]] = []
    idx_ativo = 0
    for lv, a_open, a_wide in quadros_audio:
        if lv <= 0.0:
            trilha.append((0.0, 0.0, 0.0))
            continue

        pos = ((idx_ativo + 0.5) / float(n_ativos)) * peso_total
        idx_vis = min(len(seq_texto) - 1, bisect_left(acum, pos))
        chave_vis = seq_texto[idx_vis][0]
        idx_ativo += 1

        t_open, t_wide, closure = VISEMES.get(chave_vis, VISEMES["REST"])
        abertura = (0.72 * t_open + 0.28 * a_open) * (1.0 - closure)
        largura = 0.78 * t_wide + 0.22 * a_wide
        trilha.append(
            (
                float(lv),
                float(min(1.0, max(0.0, abertura))),
                float(min(1.0, max(-1.0, largura))),
            )
        )
    return tuple(trilha)

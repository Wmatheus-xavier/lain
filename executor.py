"""Execução segura de ações detectadas (Etapa 3: validação estrita, confirmação e log)."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
import re
import shlex
import subprocess

from acoes import AcaoDetectada

ARQUIVO_LOG = Path.home() / "lain" / "acoes.log"
WALLPAPERS_DIR = Path.home() / "Pictures" / "wallpapers"
SCREENSHOTS_DIR = Path.home() / "Pictures" / "screenshots"
EXTENSOES_WALLPAPER: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})
TIMEOUT_COMANDO_SEGUNDOS = 10
BRILHO_MINIMO_PERCENTUAL = 5
BRILHO_MAXIMO_PERCENTUAL = 100
_VOLUME_INTEIRO = re.compile(r"[0-9]{1,3}")
_NOME_SCREENSHOT_SEGURO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}(\.png)?$")
_CONTROLE_LOG = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_ALIAS_SCREENSHOT_AUTO: frozenset[str] = frozenset(
    {"", "tela", "tela inteira", "full", "print", "screenshot", "captura", "captura de tela"}
)

# Lista fixa apenas com aplicativos presentes neste sistema (verificados com `which`).
APPS_PERMITIDOS: dict[str, list[str]] = {
    "firefox": ["firefox"],
    "navegador": ["firefox"],
    "kitty": ["kitty"],
    "terminal": ["kitty"],
    "foot": ["foot"],
    "dolphin": ["dolphin"],
    "nautilus": ["nautilus"],
    "arquivos": ["dolphin"],
    "gerenciador de arquivos": ["dolphin"],
    "code": ["code"],
    "vscode": ["code"],
    "vs code": ["code"],
    "spotify": ["spotify"],
    "btop": ["kitty", "btop"],
    "monitor do sistema": ["kitty", "btop"],
}

MIDIA_COMANDOS_PERMITIDOS: dict[str, str] = {
    "play": "play",
    "tocar": "play",
    "continuar": "play",
    "retomar": "play",
    "pause": "pause",
    "pausar": "pause",
    "play-pause": "play-pause",
    "alternar": "play-pause",
    "next": "next",
    "proxima": "next",
    "próxima": "next",
    "avancar": "next",
    "avançar": "next",
    "pular": "next",
    "previous": "previous",
    "anterior": "previous",
    "voltar": "previous",
    "stop": "stop",
    "parar": "stop",
}


class ErroValidacaoAcao(ValueError):
    """Argumento ou ação fora das regras de segurança."""


class ErroExecucaoAcao(RuntimeError):
    """Falha ao executar o comando validado."""


@dataclass(frozen=True)
class PlanoExecucao:
    """Comando validado pronto para confirmação do usuário e execução."""

    acao: str
    arg: str
    comando: list[str]


@dataclass(frozen=True)
class DefinicaoAcao:
    """Par fixo de funções de validação/preparação e execução para uma ação."""

    preparar: Callable[[str], PlanoExecucao]
    executar: Callable[[PlanoExecucao], None]


def preparar_abrir_app(arg: str) -> PlanoExecucao:
    """Valida o nome do aplicativo contra a lista fixa permitida."""
    if not isinstance(arg, str):
        raise ErroValidacaoAcao(f"App inválido: {arg!r}.")
    chave = " ".join(arg.strip().lower().split())
    comando = APPS_PERMITIDOS.get(chave)
    if comando is None:
        permitidos = ", ".join(
            sorted({"btop", "code", "dolphin", "firefox", "foot", "kitty", "nautilus", "spotify", "terminal"})
        )
        raise ErroValidacaoAcao(
            f"App não permitido: {arg!r}. Permitidos: {permitidos}."
        )
    return PlanoExecucao(acao="abrir_app", arg=chave, comando=list(comando))


def preparar_mudar_volume(arg: str) -> PlanoExecucao:
    """Valida o argumento de volume e monta o comando wpctl (limite máximo 100%)."""
    if not isinstance(arg, str):
        raise ErroValidacaoAcao(f"Volume inválido: {arg!r}.")
    valor = arg.strip().lower()
    valor_num = valor[:-1] if valor.endswith("%") else valor
    if valor == "aumentar":
        cmd = ["wpctl", "set-volume", "-l", "1.0", "@DEFAULT_AUDIO_SINK@", "10%+"]
    elif valor == "diminuir":
        cmd = ["wpctl", "set-volume", "-l", "1.0", "@DEFAULT_AUDIO_SINK@", "10%-"]
    elif valor == "mute":
        cmd = ["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "1"]
    elif valor == "unmute":
        cmd = ["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "0"]
    elif _VOLUME_INTEIRO.fullmatch(valor_num) and 0 <= int(valor_num) <= 100:
        nivel = int(valor_num)
        cmd = ["wpctl", "set-volume", "-l", "1.0", "@DEFAULT_AUDIO_SINK@", f"{nivel}%"]
    else:
        raise ErroValidacaoAcao(
            f"Volume inválido: {arg!r}. Use inteiro de 0 a 100, 'aumentar', 'diminuir', 'mute' ou 'unmute'."
        )
    return PlanoExecucao(acao="mudar_volume", arg=valor, comando=cmd)


def preparar_trocar_wallpaper(arg: str) -> PlanoExecucao:
    """Valida um nome simples de imagem dentro de ~/Pictures/wallpapers."""
    WALLPAPERS_DIR.mkdir(parents=True, exist_ok=True)

    nome = arg.strip()
    if (
        not nome
        or "/" in nome
        or "\\" in nome
        or "\x00" in nome
        or ".." in nome
        or Path(nome).name != nome
        or nome in {".", ".."}
    ):
        raise ErroValidacaoAcao(
            f"Nome de wallpaper inválido: {arg!r}. Informe apenas o nome do arquivo em {WALLPAPERS_DIR}."
        )

    if Path(nome).suffix.lower() not in EXTENSOES_WALLPAPER:
        extensoes = ", ".join(sorted(EXTENSOES_WALLPAPER))
        raise ErroValidacaoAcao(
            f"Extensão não permitida para {nome!r}. Use: {extensoes}."
        )

    caminho = WALLPAPERS_DIR / nome
    base_resolvida = WALLPAPERS_DIR.resolve()
    caminho_resolvido = caminho.resolve()
    if caminho_resolvido.parent != base_resolvida or not caminho.is_file():
        raise ErroValidacaoAcao(
            f"Wallpaper não encontrado em {WALLPAPERS_DIR}: {nome!r}."
        )

    return PlanoExecucao(acao="trocar_wallpaper", arg=nome, comando=["swww", "img", str(caminho)])


def preparar_controlar_midia(arg: str) -> PlanoExecucao:
    """Valida o subcomando de mídia contra o dicionário fixo e monta comando playerctl."""
    if not isinstance(arg, str):
        raise ErroValidacaoAcao(f"Comando de mídia inválido: {arg!r}.")
    chave = " ".join(arg.strip().lower().split())
    subcomando = MIDIA_COMANDOS_PERMITIDOS.get(chave)
    if subcomando is None:
        permitidos = ", ".join(sorted(set(MIDIA_COMANDOS_PERMITIDOS.values())))
        raise ErroValidacaoAcao(
            f"Comando de mídia não permitido: {arg!r}. Permitidos: {permitidos}."
        )
    return PlanoExecucao(acao="controlar_midia", arg=subcomando, comando=["playerctl", subcomando])


def _obter_minimo_brilho_raw() -> int:
    """Consulta o máximo do backlight para converter o piso percentual em unidades brutas."""
    try:
        resultado = subprocess.run(
            ["brightnessctl", "-c", "backlight", "max"],
            shell=False,
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if resultado.returncode == 0:
            maximo = int((resultado.stdout or "").strip())
            if maximo > 0:
                return max(1, round(maximo * BRILHO_MINIMO_PERCENTUAL / 100.0))
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError, ValueError):
        pass
    return 1


def preparar_mudar_brilho(arg: str) -> PlanoExecucao:
    """Valida o argumento de brilho da tela e monta o comando brightnessctl (piso 5%)."""
    if not isinstance(arg, str):
        raise ErroValidacaoAcao(f"Brilho inválido: {arg!r}.")
    valor = " ".join(arg.strip().lower().split())
    valor_num = valor[:-1].strip() if valor.endswith("%") else valor
    if valor in {"aumentar", "subir"}:
        cmd = ["brightnessctl", "-c", "backlight", "set", "+10%"]
        arg_norm = "aumentar"
    elif valor in {"diminuir", "baixar", "abaixar"}:
        min_raw = _obter_minimo_brilho_raw()
        cmd = ["brightnessctl", "-c", "backlight", f"--min-value={min_raw}", "set", "10%-"]
        arg_norm = "diminuir"
    elif _VOLUME_INTEIRO.fullmatch(valor_num):
        nivel = int(valor_num)
        if not (BRILHO_MINIMO_PERCENTUAL <= nivel <= BRILHO_MAXIMO_PERCENTUAL):
            raise ErroValidacaoAcao(
                f"Brilho inválido: {arg!r}. Use inteiro de {BRILHO_MINIMO_PERCENTUAL} a {BRILHO_MAXIMO_PERCENTUAL}, 'aumentar' ou 'diminuir'."
            )
        cmd = ["brightnessctl", "-c", "backlight", "set", f"{nivel}%"]
        arg_norm = str(nivel)
    else:
        raise ErroValidacaoAcao(
            f"Brilho inválido: {arg!r}. Use inteiro de {BRILHO_MINIMO_PERCENTUAL} a {BRILHO_MAXIMO_PERCENTUAL}, 'aumentar' ou 'diminuir'."
        )
    return PlanoExecucao(acao="mudar_brilho", arg=arg_norm, comando=cmd)


def preparar_tirar_screenshot(arg: str) -> PlanoExecucao:
    """Valida um nome seguro para captura da tela com grim em ~/Pictures/screenshots."""
    if not isinstance(arg, str):
        raise ErroValidacaoAcao(f"Nome de screenshot inválido: {arg!r}.")
    if SCREENSHOTS_DIR.is_symlink() or (SCREENSHOTS_DIR.exists() and not SCREENSHOTS_DIR.is_dir()):
        raise ErroValidacaoAcao(f"Diretório de screenshots inválido: {SCREENSHOTS_DIR}.")

    arg_norm = " ".join(arg.strip().lower().split())
    if arg_norm in _ALIAS_SCREENSHOT_AUTO:
        agora = datetime.now()
        nome = f"screenshot_{agora.strftime('%Y%m%d_%H%M%S')}.png"
        caminho = SCREENSHOTS_DIR / nome
        if caminho.exists() or caminho.is_symlink():
            nome = f"screenshot_{agora.strftime('%Y%m%d_%H%M%S_%f')}.png"
            caminho = SCREENSHOTS_DIR / nome
    else:
        nome_bruto = arg.strip()
        if not _NOME_SCREENSHOT_SEGURO.fullmatch(nome_bruto):
            raise ErroValidacaoAcao(
                f"Nome de screenshot inválido: {arg!r}. Use apenas letras, números, '_' ou '-' em {SCREENSHOTS_DIR}."
            )
        nome = nome_bruto if nome_bruto.endswith(".png") else f"{nome_bruto}.png"
        caminho = SCREENSHOTS_DIR / nome
        if caminho.exists() or caminho.is_symlink():
            raise ErroValidacaoAcao(
                f"Arquivo já existe em {SCREENSHOTS_DIR}: {nome!r}."
            )

    base_resolvida = SCREENSHOTS_DIR.resolve(strict=False)
    caminho_resolvido = caminho.resolve(strict=False)
    if caminho_resolvido.parent != base_resolvida:
        raise ErroValidacaoAcao(
            f"Nome de screenshot inválido: {arg!r}. Informe apenas o nome do arquivo em {SCREENSHOTS_DIR}."
        )

    return PlanoExecucao(acao="tirar_screenshot", arg=nome, comando=["grim", str(caminho_resolvido)])


def executar_abrir_app(plano: PlanoExecucao) -> None:
    """Abre um aplicativo permitido em segundo plano sem bloquear o chat."""
    try:
        subprocess.Popen(
            plano.comando,
            shell=False,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError as erro:
        raise ErroExecucaoAcao(f"Programa não encontrado: {plano.comando[0]}.") from erro
    except OSError as erro:
        raise ErroExecucaoAcao(f"Falha ao abrir {plano.comando[0]}: {erro.strerror or erro}.") from erro


def executar_comando_sincrono(plano: PlanoExecucao) -> None:
    """Executa um comando validado via subprocess.run com shell=False."""
    try:
        resultado = subprocess.run(
            plano.comando,
            shell=False,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_COMANDO_SEGUNDOS,
            check=False,
        )
    except FileNotFoundError as erro:
        raise ErroExecucaoAcao(f"Programa não encontrado: {plano.comando[0]}.") from erro
    except subprocess.TimeoutExpired as erro:
        raise ErroExecucaoAcao(f"Tempo limite excedido ao executar {plano.comando[0]}.") from erro
    except OSError as erro:
        raise ErroExecucaoAcao(f"Falha ao executar {plano.comando[0]}: {erro.strerror or erro}.") from erro

    if resultado.returncode != 0:
        detalhe = (resultado.stderr or resultado.stdout or "").strip()
        primeira_linha = detalhe.splitlines()[0] if detalhe else f"código de saída {resultado.returncode}"
        raise ErroExecucaoAcao(f"{plano.comando[0]} falhou ({primeira_linha}).")


def executar_tirar_screenshot(plano: PlanoExecucao) -> None:
    """Garante o diretório de screenshots e executa o grim sem sobrescrever symlinks."""
    if SCREENSHOTS_DIR.is_symlink() or (SCREENSHOTS_DIR.exists() and not SCREENSHOTS_DIR.is_dir()):
        raise ErroExecucaoAcao(f"Diretório de screenshots inválido: {SCREENSHOTS_DIR}.")
    try:
        SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    except OSError as erro:
        raise ErroExecucaoAcao(
            f"Não foi possível criar {SCREENSHOTS_DIR}: {erro.strerror or erro}."
        ) from erro
    if SCREENSHOTS_DIR.is_symlink() or not SCREENSHOTS_DIR.is_dir():
        raise ErroExecucaoAcao(f"Diretório de screenshots inválido: {SCREENSHOTS_DIR}.")
    destino = Path(plano.comando[-1])
    if destino.is_symlink() or destino.exists():
        raise ErroExecucaoAcao(f"Arquivo de destino já existe ou é inválido: {destino}.")
    executar_comando_sincrono(plano)


ACOES_EXECUTAVEIS: dict[str, DefinicaoAcao] = {
    "abrir_app": DefinicaoAcao(preparar=preparar_abrir_app, executar=executar_abrir_app),
    "mudar_volume": DefinicaoAcao(preparar=preparar_mudar_volume, executar=executar_comando_sincrono),
    "trocar_wallpaper": DefinicaoAcao(preparar=preparar_trocar_wallpaper, executar=executar_comando_sincrono),
    "controlar_midia": DefinicaoAcao(preparar=preparar_controlar_midia, executar=executar_comando_sincrono),
    "mudar_brilho": DefinicaoAcao(preparar=preparar_mudar_brilho, executar=executar_comando_sincrono),
    "tirar_screenshot": DefinicaoAcao(preparar=preparar_tirar_screenshot, executar=executar_tirar_screenshot),
}


def preparar_acao(resultado: AcaoDetectada) -> PlanoExecucao:
    """Seleciona a ação no dicionário fixo e valida seu argumento."""
    definicao = ACOES_EXECUTAVEIS.get(resultado.acao)
    if definicao is None:
        raise ErroValidacaoAcao(f"Ação não permitida: {resultado.acao!r}.")
    return definicao.preparar(resultado.arg)


def executar_plano(plano: PlanoExecucao) -> None:
    """Executa um plano previamente validado usando a função fixa da ação."""
    definicao = ACOES_EXECUTAVEIS.get(plano.acao)
    if definicao is None:
        raise ErroExecucaoAcao(f"Ação não permitida: {plano.acao!r}.")
    definicao.executar(plano)


def formatar_comando(comando: list[str]) -> str:
    """Formata a lista de argumentos para exibição clara antes da confirmação."""
    return shlex.join(comando)


def registrar_log(acao: str, arg: str, status: str) -> None:
    """Registra data, ação, argumento e decisão (confirmada/cancelada) em ~/lain/acoes.log."""
    agora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    acao_limpa = " ".join(_CONTROLE_LOG.sub(" ", str(acao)).split())
    arg_limpo = " ".join(_CONTROLE_LOG.sub(" ", str(arg)).split())
    status_limpo = " ".join(_CONTROLE_LOG.sub(" ", str(status)).split())
    linha = f"{agora} | acao={acao_limpa} | arg={arg_limpo!r} | status={status_limpo}\n"
    try:
        ARQUIVO_LOG.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(ARQUIVO_LOG, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.chmod(ARQUIVO_LOG, 0o600)
        except OSError:
            pass
        with os.fdopen(fd, "a", encoding="utf-8") as arquivo:
            arquivo.write(linha)
    except OSError as erro:
        print(f"[aviso] Não foi possível gravar log em {ARQUIVO_LOG}: {erro}")

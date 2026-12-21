"""Execução segura de ações detectadas (Etapa 3: validação estrita, confirmação e log)."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import re
import shlex
import subprocess

from acoes import AcaoDetectada

ARQUIVO_LOG = Path.home() / "lain" / "acoes.log"
WALLPAPERS_DIR = Path.home() / "Pictures" / "wallpapers"
EXTENSOES_WALLPAPER: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})
TIMEOUT_COMANDO_SEGUNDOS = 10
_VOLUME_INTEIRO = re.compile(r"[0-9]{1,3}")

# Lista fixa apenas com aplicativos presentes neste sistema (verificados com `which`).
APPS_PERMITIDOS: dict[str, list[str]] = {
    "firefox": ["firefox"],
    "kitty": ["kitty"],
    "terminal": ["kitty"],
    "dolphin": ["dolphin"],
    "nautilus": ["nautilus"],
    "arquivos": ["dolphin"],
    "gerenciador de arquivos": ["dolphin"],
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
    chave = " ".join(arg.strip().lower().split())
    comando = APPS_PERMITIDOS.get(chave)
    if comando is None:
        permitidos = ", ".join(sorted({"firefox", "kitty", "terminal", "dolphin", "nautilus"}))
        raise ErroValidacaoAcao(
            f"App não permitido: {arg!r}. Permitidos: {permitidos}."
        )
    return PlanoExecucao(acao="abrir_app", arg=chave, comando=list(comando))


def preparar_mudar_volume(arg: str) -> PlanoExecucao:
    """Valida o argumento de volume e monta o comando wpctl (limite máximo 100%)."""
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


ACOES_EXECUTAVEIS: dict[str, DefinicaoAcao] = {
    "abrir_app": DefinicaoAcao(preparar=preparar_abrir_app, executar=executar_abrir_app),
    "mudar_volume": DefinicaoAcao(preparar=preparar_mudar_volume, executar=executar_comando_sincrono),
    "trocar_wallpaper": DefinicaoAcao(preparar=preparar_trocar_wallpaper, executar=executar_comando_sincrono),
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
    arg_limpo = " ".join(arg.split())
    linha = f"{agora} | acao={acao} | arg={arg_limpo!r} | status={status}\n"
    try:
        ARQUIVO_LOG.parent.mkdir(parents=True, exist_ok=True)
        with ARQUIVO_LOG.open("a", encoding="utf-8") as arquivo:
            arquivo.write(linha)
    except OSError as erro:
        print(f"[aviso] Não foi possível gravar log em {ARQUIVO_LOG}: {erro}")

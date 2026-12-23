"""Detector de ações via segunda chamada ao Ollama."""

from dataclasses import dataclass
import http.client
import json
import re
import urllib.error
import urllib.request

from llm import KEEP_ALIVE, MODELO, OLLAMA_URL, OPCOES_CPU, TIMEOUT_SEGUNDOS

ACOES_PERMITIDAS: tuple[str, ...] = (
    "nenhuma",
    "abrir_app",
    "mudar_volume",
    "trocar_wallpaper",
    "controlar_midia",
    "mudar_brilho",
    "tirar_screenshot",
)

PALAVRAS_CHAVE: tuple[str, ...] = (
    "abre",
    "abra",
    "abrir",
    "volume",
    "som",
    "silencia",
    "mudo",
    "wallpaper",
    "fundo de tela",
    "papel de parede",
    "terminal",
    "code",
    "vscode",
    "vs code",
    "spotify",
    "foot",
    "btop",
    "pausa",
    "pause",
    "pausar",
    "toca",
    "tocar",
    "play",
    "próxima",
    "proxima",
    "anterior",
    "música",
    "musica",
    "faixa",
    "pular",
    "pula",
    "retoma",
    "retomar",
    "brilho",
    "luminosidade",
    "screenshot",
    "print",
    "printa",
    "printar",
    "captura de tela",
    "capturar tela",
    "capturar a tela",
    "foto da tela",
)

_PADRAO_PALAVRAS_CHAVE = re.compile(
    r"\b(?:" + "|".join(re.escape(palavra) for palavra in PALAVRAS_CHAVE) + r")\b",
    re.IGNORECASE,
)
_CONTROLE_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")

SCHEMA_ACAO: dict[str, object] = {
    "type": "object",
    "properties": {
        "acao": {
            "type": "string",
            "enum": list(ACOES_PERMITIDAS),
        },
        "arg": {
            "type": "string",
        },
    },
    "required": ["acao", "arg"],
    "additionalProperties": False,
}

# Mantém num_gpu e num_ctx alinhados ao chat para evitar recarga do modelo na CPU.
OPCOES_DETECTOR: dict[str, int | float] = {
    "num_gpu": OPCOES_CPU["num_gpu"],
    "num_ctx": OPCOES_CPU["num_ctx"],
    "temperature": 0,
    "num_predict": 64,
}

PROMPT_DETECTOR = """Você é um classificador de intenções. Analise apenas a mensagem do usuário e decida se ela pede explicitamente uma das ações permitidas.

Ações permitidas:
- "abrir_app": pedido para abrir um aplicativo ou programa (arg: nome curto do app, ex.: "terminal", "firefox", "dolphin", "nautilus", "foot", "code", "vscode", "spotify", "btop").
- "mudar_volume": pedido para alterar, aumentar, diminuir, silenciar, reativar ou definir o volume/som (arg: número inteiro de 0 a 100 sem "%", "aumentar", "diminuir", "mute" ou "unmute").
- "trocar_wallpaper": pedido para trocar ou mudar o wallpaper, fundo de tela ou papel de parede (arg: nome do arquivo se informado, ex.: "lain.png", ou "").
- "controlar_midia": pedido explícito para controlar reprodução de mídia ou música (arg: "play", "pause", "play-pause", "next", "previous" ou "stop").
- "mudar_brilho": pedido explícito para alterar o brilho ou luminosidade da tela (arg: número inteiro de 5 a 100 sem "%", "aumentar" ou "diminuir").
- "tirar_screenshot": pedido explícito para tirar print ou captura da tela (arg: nome curto opcional do arquivo sem pastas, ex.: "tela.png", ou "" para nome automático).
- "nenhuma": conversa comum, comentário ou opinião sem pedido explícito de ação (ex.: "gosto de música", "o monitor está brilhando demais"; arg: "").

Responda somente JSON válido conforme o schema."""


@dataclass(frozen=True)
class AcaoDetectada:
    """Resultado validado da detecção de ação."""

    acao: str = "nenhuma"
    arg: str = ""


ACAO_NENHUMA = AcaoDetectada("nenhuma", "")


def tem_palavra_chave(texto: str) -> bool:
    """Verifica se a mensagem contém alguma palavra-chave que justifica chamar o detector."""
    texto_normalizado = " ".join(texto.split())
    if not texto_normalizado:
        return False
    return _PADRAO_PALAVRAS_CHAVE.search(texto_normalizado) is not None


def _validar_resposta(conteudo: str) -> AcaoDetectada:
    """Valida o JSON retornado pelo modelo contra a lista fixa de ações permitidas."""
    try:
        dados = json.loads(conteudo)
    except (json.JSONDecodeError, TypeError):
        return ACAO_NENHUMA

    if not isinstance(dados, dict):
        return ACAO_NENHUMA

    acao = dados.get("acao")
    if not isinstance(acao, str) or acao not in ACOES_PERMITIDAS or acao == "nenhuma":
        return ACAO_NENHUMA

    arg_bruto = dados.get("arg", "")
    if isinstance(arg_bruto, str):
        arg = " ".join(_CONTROLE_RE.sub(" ", arg_bruto).split())
    else:
        arg = ""
    return AcaoDetectada(acao=acao, arg=arg)


def detectar_acao(texto_usuario: str, modelo: str = MODELO) -> AcaoDetectada:
    """Faz uma segunda chamada isolada ao Ollama para detectar uma ação permitida.

    Nunca lança exceção: em caso de falha ou resposta inválida, retorna ACAO_NENHUMA.
    """
    texto_limpo = texto_usuario.strip()
    if not tem_palavra_chave(texto_limpo):
        return ACAO_NENHUMA

    payload = {
        "model": modelo,
        "messages": [
            {"role": "system", "content": PROMPT_DETECTOR},
            {"role": "user", "content": texto_limpo},
        ],
        "stream": False,
        "keep_alive": KEEP_ALIVE,
        "format": SCHEMA_ACAO,
        "options": OPCOES_DETECTOR,
    }

    requisicao = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(requisicao, timeout=TIMEOUT_SEGUNDOS) as resposta:
            corpo = resposta.read().decode("utf-8")
        dados = json.loads(corpo)
        conteudo = dados["message"]["content"]
    except (
        urllib.error.URLError,
        http.client.HTTPException,
        TimeoutError,
        OSError,
        json.JSONDecodeError,
        KeyError,
        TypeError,
        ValueError,
    ):
        return ACAO_NENHUMA

    if not isinstance(conteudo, str):
        return ACAO_NENHUMA

    return _validar_resposta(conteudo)


def formatar_acao(resultado: AcaoDetectada) -> str:
    """Formata uma ação detectada para exibição no terminal."""
    detalhe = f"{resultado.acao} {resultado.arg}" if resultado.arg else resultado.acao
    return f"[ação detectada] {detalhe}"

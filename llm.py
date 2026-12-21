"""Cliente HTTP local para conversar com o Ollama rodando em CPU."""

from collections.abc import Callable
import http.client
import json
import re
import urllib.error
import urllib.request

import exemplos
from persona import EXEMPLOS, SYSTEM_PROMPT

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODELO = "llama3.2:3b"
MAX_HISTORICO = 10
KEEP_ALIVE = "15m"
TIMEOUT_SEGUNDOS = 120

OPCOES_CPU: dict[str, int | float] = {
    "num_gpu": 0,
    "num_ctx": 3072,
    "temperature": 0.7,
    "top_p": 0.9,
    "repeat_penalty": 1.05,
    "num_predict": 80,
}


class ErroOllama(RuntimeError):
    """Erro de comunicação ou resposta inválida da API local do Ollama."""


def _extrair_erro_http(erro: urllib.error.HTTPError) -> str:
    """Extrai a mensagem de erro retornada pelo servidor Ollama."""
    try:
        corpo = erro.read().decode("utf-8", errors="replace").strip()
    except OSError:
        corpo = ""

    if corpo:
        try:
            dados = json.loads(corpo)
        except json.JSONDecodeError:
            return corpo
        if isinstance(dados, dict) and dados.get("error"):
            return str(dados["error"])
        return corpo

    return str(erro.reason or f"status {erro.code}")


# Quebra após ".", "!" ou "?" seguidos de espaço, exceto quando o "." faz parte de "...".
_FIM_DE_FRASE = re.compile(r"(?<=(?<!\.)[.!?])\s+")
MAX_FRASES = 2


def _cortar_frases(texto: str, limite: int = MAX_FRASES) -> str:
    """Mantém só as primeiras `limite` frases, preservando reticências."""
    frases = _FIM_DE_FRASE.split(texto.strip())
    return " ".join(frases[:limite]).strip()


def _montar_mensagem_fatos(fatos: list[str] | None) -> dict[str, str] | None:
    """Monta uma mensagem de sistema com os fatos do usuário, ou None se não houver fatos."""
    if not fatos:
        return None
    fatos_formatados = [
        f'"{limpo}"'
        for fato in fatos
        if (limpo := " ".join(fato.split()).replace('"', "'"))
    ]
    if not fatos_formatados:
        return None
    return {
        "role": "system",
        "content": (
            "Informações que a pessoa com quem você fala compartilhou sobre si mesma, "
            f"nas palavras dela: {'; '.join(fatos_formatados)}. "
            "Ela te contou isso de propósito. Se ela perguntar sobre essas informações, "
            "responda usando-as, sem recusar e sem falar em privacidade."
        ),
    }


def enviar_mensagem(
    historico: list[dict[str, str]],
    texto_usuario: str,
    modelo: str = MODELO,
    fatos: list[str] | None = None,
    on_trecho: Callable[[str], None] | None = None,
    on_frase: Callable[[str], None] | None = None,
    usar_exemplos_fixos: bool = False,
    on_exemplos: Callable[[list[exemplos.ExemploEscolhido]], None] | None = None,
) -> str:
    """Envia uma mensagem para o Ollama em CPU e atualiza o histórico em caso de sucesso."""
    texto_limpo = texto_usuario.strip()
    if not texto_limpo:
        raise ValueError("A mensagem do usuário não pode estar vazia.")

    if usar_exemplos_fixos:
        mensagens_exemplos = EXEMPLOS
        escolhidos = exemplos.detalhes_fixos() if on_exemplos is not None else []
    else:
        selecao = exemplos.selecionar_com_detalhes(texto_limpo)
        mensagens_exemplos = selecao.mensagens
        escolhidos = selecao.escolhidos

    if on_exemplos is not None:
        on_exemplos(escolhidos)

    mensagens = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *mensagens_exemplos,
        *historico[-MAX_HISTORICO:],
    ]
    mensagem_fatos = _montar_mensagem_fatos(fatos)
    if mensagem_fatos is not None:
        mensagens.append(mensagem_fatos)
    mensagens.append({"role": "user", "content": texto_limpo})

    payload = {
        "model": modelo,
        "messages": mensagens,
        "stream": True,
        "keep_alive": KEEP_ALIVE,
        "options": OPCOES_CPU,
    }

    requisicao = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    frases_emitidas: list[str] = []
    buffer = ""
    enviados_buffer = 0
    precisa_espaco = False
    stream_concluido = False

    def _emitir_trecho(texto: str) -> None:
        if on_trecho is not None and texto:
            on_trecho(texto)

    try:
        with urllib.request.urlopen(requisicao, timeout=TIMEOUT_SEGUNDOS) as resposta:
            for linha_bytes in resposta:
                linha = linha_bytes.decode("utf-8", errors="replace").strip()
                if not linha:
                    continue
                try:
                    dados = json.loads(linha)
                except json.JSONDecodeError as erro:
                    raise ErroOllama("Resposta inesperada da API do Ollama.") from erro

                if not isinstance(dados, dict):
                    raise ErroOllama("Resposta inesperada da API do Ollama.")
                if dados.get("error"):
                    raise ErroOllama(f"Erro do Ollama: {dados['error']}")

                mensagem = dados.get("message")
                pedaco = mensagem.get("content", "") if isinstance(mensagem, dict) else ""
                if not isinstance(pedaco, str):
                    raise ErroOllama("Resposta inesperada da API do Ollama.")

                if pedaco:
                    if not buffer:
                        pedaco = pedaco.lstrip()
                    if pedaco:
                        buffer += pedaco
                        while len(frases_emitidas) < MAX_FRASES:
                            correspondencia = _FIM_DE_FRASE.search(buffer)
                            if correspondencia is None:
                                break
                            fim_frase = correspondencia.start()
                            trecho_restante = buffer[enviados_buffer:fim_frase]
                            if trecho_restante:
                                if precisa_espaco:
                                    _emitir_trecho(" ")
                                    precisa_espaco = False
                                _emitir_trecho(trecho_restante)
                            frase = buffer[:fim_frase].strip()
                            if frase:
                                frases_emitidas.append(frase)
                                if on_frase is not None:
                                    on_frase(frase)
                                precisa_espaco = True
                            buffer = buffer[correspondencia.end() :].lstrip()
                            enviados_buffer = 0

                        if len(frases_emitidas) >= MAX_FRASES:
                            buffer = ""
                            enviados_buffer = 0
                            stream_concluido = True
                            break

                        if enviados_buffer < len(buffer):
                            trecho_novo = buffer[enviados_buffer:]
                            if precisa_espaco:
                                _emitir_trecho(" ")
                                precisa_espaco = False
                            _emitir_trecho(trecho_novo)
                            enviados_buffer = len(buffer)

                if dados.get("done") is True:
                    stream_concluido = True
                    break

    except urllib.error.HTTPError as erro:
        detalhe = _extrair_erro_http(erro)
        raise ErroOllama(f"Erro HTTP {erro.code} do Ollama: {detalhe}") from erro
    except urllib.error.URLError as erro:
        raise ErroOllama(
            "Não foi possível conectar ao Ollama em http://127.0.0.1:11434. "
            "Verifique se o serviço está ativo (systemctl status ollama ou ollama serve)."
        ) from erro
    except TimeoutError as erro:
        raise ErroOllama(
            "Tempo limite excedido ao aguardar resposta do Ollama na CPU."
        ) from erro
    except (http.client.HTTPException, OSError) as erro:
        raise ErroOllama(f"Conexão interrompida durante o stream do Ollama ({erro}).") from erro

    if not stream_concluido and len(frases_emitidas) < MAX_FRASES:
        raise ErroOllama("Conexão encerrada antes do fim da resposta do Ollama.")

    if len(frases_emitidas) < MAX_FRASES:
        resto = buffer.strip()
        if resto:
            frases_emitidas.append(resto)
            if on_frase is not None:
                on_frase(resto)

    fala = _cortar_frases(" ".join(frases_emitidas))
    if not fala:
        raise ErroOllama("O modelo retornou uma resposta vazia.")

    historico.append({"role": "user", "content": texto_limpo})
    historico.append({"role": "assistant", "content": fala})
    historico[:] = historico[-MAX_HISTORICO:]
    return fala

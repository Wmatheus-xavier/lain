"""Seleção de exemplos de fala da Lain via SQLite somente leitura e TF-IDF."""

from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
import random
import re
import sqlite3
import unicodedata

from persona import EXEMPLOS

ARQUIVO_BANCO_EXEMPLOS = Path.home() / "lain" / "exemplos.db"
N_NUCLEO = 6
K_RECUPERADOS = 6
MAX_CARACTERES_EXEMPLOS = 1800
PONTUACAO_MINIMA = 0.08
BONUS_ACAO = 0.15
MIN_RECUPERADOS_ACIMA_MINIMO = 3
TAMANHO_RADICAL = 5

_SQL_CARREGAR_ATIVOS = """
SELECT id, categoria, pergunta, resposta, nucleo
FROM exemplos
WHERE ativo = ?
ORDER BY id ASC
"""

STOPWORDS_PT: frozenset[str] = frozenset(
    {
        "a",
        "ao",
        "aos",
        "as",
        "com",
        "da",
        "das",
        "de",
        "do",
        "dos",
        "e",
        "em",
        "essa",
        "esse",
        "esta",
        "este",
        "eu",
        "ja",
        "la",
        "mas",
        "me",
        "meu",
        "minha",
        "na",
        "nas",
        "no",
        "nos",
        "o",
        "os",
        "ou",
        "para",
        "pela",
        "pelo",
        "por",
        "pra",
        "pro",
        "que",
        "se",
        "sem",
        "so",
        "sua",
        "ta",
        "te",
        "tem",
        "to",
        "um",
        "uma",
        "vc",
        "voce",
    }
)

_NAO_ALFANUM = re.compile(r"[^a-z0-9]+")
_PADRAO_ACAO_CACHE: re.Pattern[str] | None = None


@dataclass(frozen=True)
class ExemploRegistro:
    """Registro de exemplo carregado do banco SQLite."""

    id: int
    categoria: str
    pergunta: str
    resposta: str
    nucleo: bool
    vetor: dict[str, float]


@dataclass(frozen=True)
class ExemploEscolhido:
    """Metadados de um exemplo incluído no prompt (usado por --debug-exemplos)."""

    categoria: str
    pergunta: str
    pontuacao: float
    origem: str  # "nucleo", "recuperado", "sorteado" ou "fixo"


@dataclass(frozen=True)
class ResultadoSelecao:
    """Resultado completo da seleção de exemplos para uma mensagem."""

    mensagens: list[dict[str, str]]
    escolhidos: list[ExemploEscolhido]
    usou_fallback: bool


def normalizar_texto(texto: str) -> str:
    """Converte para minúsculas, remove acentos e pontuação e compacta espaços."""
    sem_acentos = "".join(
        ch
        for ch in unicodedata.normalize("NFKD", texto.lower())
        if not unicodedata.combining(ch)
    )
    return _NAO_ALFANUM.sub(" ", sem_acentos).strip()


def tokenizar(texto: str) -> list[str]:
    """Normaliza, remove stopwords curtas e usa prefixo de 5 letras como radical."""
    palavras = normalizar_texto(texto).split()
    radicais: list[str] = []
    for palavra in palavras:
        if len(palavra) < 2 or palavra in STOPWORDS_PT:
            continue
        radicais.append(palavra[:TAMANHO_RADICAL])
    return radicais


def _tem_palavra_chave_acao(texto: str) -> bool:
    """Verifica se a mensagem contém palavras-chave de ação (importadas de acoes.py)."""
    global _PADRAO_ACAO_CACHE
    if _PADRAO_ACAO_CACHE is None:
        from acoes import PALAVRAS_CHAVE

        termos = sorted({normalizar_texto(p) for p in PALAVRAS_CHAVE if normalizar_texto(p)})
        _PADRAO_ACAO_CACHE = re.compile(
            r"\b(?:" + "|".join(re.escape(termo) for termo in termos) + r")\b"
        )
    normalizado = normalizar_texto(texto)
    if not normalizado:
        return False
    return _PADRAO_ACAO_CACHE.search(normalizado) is not None


def _vetor_tfidf(tokens: list[str], idf: dict[str, float]) -> dict[str, float]:
    """Calcula vetor TF-IDF normalizado em L2 para uma lista de radicais."""
    if not tokens:
        return {}
    contagem = Counter(tokens)
    total = float(len(tokens))
    pesos: dict[str, float] = {}
    soma_quadrados = 0.0
    for termo, freq in contagem.items():
        peso_idf = idf.get(termo)
        if peso_idf is None:
            continue
        valor = (freq / total) * peso_idf
        pesos[termo] = valor
        soma_quadrados += valor * valor
    if soma_quadrados <= 0.0:
        return {}
    norma = math.sqrt(soma_quadrados)
    return {termo: valor / norma for termo, valor in pesos.items()}


def _similaridade_cosseno(vetor_a: dict[str, float], vetor_b: dict[str, float]) -> float:
    """Produto escalar entre dois vetores esparsos já normalizados em L2."""
    if not vetor_a or not vetor_b:
        return 0.0
    if len(vetor_a) > len(vetor_b):
        vetor_a, vetor_b = vetor_b, vetor_a
    return sum(valor * vetor_b[termo] for termo, valor in vetor_a.items() if termo in vetor_b)


def detalhes_fixos() -> list[ExemploEscolhido]:
    """Retorna metadados da lista fixa EXEMPLOS do persona.py."""
    escolhidos: list[ExemploEscolhido] = []
    for i in range(0, len(EXEMPLOS) - 1, 2):
        pergunta = EXEMPLOS[i].get("content", "")
        escolhidos.append(
            ExemploEscolhido(categoria="fixo", pergunta=pergunta, pontuacao=0.0, origem="fixo")
        )
    return escolhidos


class SeletorExemplos:
    """Carrega exemplos.db em modo somente leitura e seleciona os mais relevantes."""

    def __init__(self, caminho_banco: Path = ARQUIVO_BANCO_EXEMPLOS) -> None:
        self._caminho = caminho_banco
        self._carregado = False
        self._disponivel = False
        self._aviso_emitido = False
        self._nucleo: list[ExemploRegistro] = []
        self._candidatos: list[ExemploRegistro] = []
        self._idf: dict[str, float] = {}

    def _avisar_uma_vez(self, motivo: str) -> None:
        if not self._aviso_emitido:
            self._aviso_emitido = True
            print(
                f"[exemplos] {motivo} Usando exemplos fixos do persona.py.",
                flush=True,
            )

    def _carregar_se_necessario(self) -> None:
        if self._carregado:
            return
        self._carregado = True

        if not self._caminho.is_file():
            self._avisar_uma_vez(f"Banco não encontrado em {self._caminho}.")
            return

        conexao: sqlite3.Connection | None = None
        try:
            uri = f"{self._caminho.resolve().as_uri()}?mode=ro"
            conexao = sqlite3.connect(uri, uri=True)
            linhas = conexao.execute(_SQL_CARREGAR_ATIVOS, (1,)).fetchall()
        except (sqlite3.Error, OSError) as erro:
            self._avisar_uma_vez(f"Falha ao ler banco ({erro}).")
            return
        finally:
            if conexao is not None:
                try:
                    conexao.close()
                except sqlite3.Error:
                    pass

        if not linhas:
            self._avisar_uma_vez("Banco de exemplos vazio.")
            return

        tokens_por_linha: list[list[str]] = [tokenizar(pergunta) for _, _, pergunta, _, _ in linhas]
        df: Counter[str] = Counter()
        for tokens in tokens_por_linha:
            df.update(set(tokens))

        total_docs = len(linhas)
        idf = {termo: math.log((1.0 + total_docs) / (1.0 + freq)) + 1.0 for termo, freq in df.items()}

        nucleo_todos: list[ExemploRegistro] = []
        nao_nucleo: list[ExemploRegistro] = []
        for (id_ex, categoria, pergunta, resposta, nucleo_flag), tokens in zip(
            linhas, tokens_por_linha, strict=True
        ):
            registro = ExemploRegistro(
                id=int(id_ex),
                categoria=str(categoria),
                pergunta=str(pergunta),
                resposta=str(resposta),
                nucleo=bool(nucleo_flag),
                vetor=_vetor_tfidf(tokens, idf),
            )
            if registro.nucleo:
                nucleo_todos.append(registro)
            else:
                nao_nucleo.append(registro)

        self._idf = idf
        self._nucleo = nucleo_todos[:N_NUCLEO]
        self._candidatos = [*nao_nucleo, *nucleo_todos[N_NUCLEO:]]
        self._disponivel = True

    def selecionar_com_detalhes(self, texto_usuario: str) -> ResultadoSelecao:
        """Seleciona núcleo + recuperados (em ordem crescente de pontuação) dentro do orçamento."""
        self._carregar_se_necessario()
        if not self._disponivel:
            return ResultadoSelecao(
                mensagens=list(EXEMPLOS),
                escolhidos=detalhes_fixos(),
                usou_fallback=True,
            )

        vetor_consulta = _vetor_tfidf(tokenizar(texto_usuario), self._idf)
        bonus_acao = BONUS_ACAO if _tem_palavra_chave_acao(texto_usuario) else 0.0

        pontuados: list[tuple[float, ExemploRegistro]] = []
        for exemplo in self._candidatos:
            nota = _similaridade_cosseno(vetor_consulta, exemplo.vetor)
            if bonus_acao > 0.0 and exemplo.categoria == "acao":
                nota += bonus_acao
            pontuados.append((nota, exemplo))

        acima_minimo = [
            (nota, ex) for nota, ex in pontuados if nota >= PONTUACAO_MINIMA
        ]
        acima_minimo.sort(key=lambda par: (par[0], -par[1].id), reverse=True)
        recuperados: list[tuple[float, ExemploRegistro, str]] = [
            (nota, ex, "recuperado") for nota, ex in acima_minimo[:K_RECUPERADOS]
        ]

        if len(recuperados) < MIN_RECUPERADOS_ACIMA_MINIMO:
            ids_usados = {ex.id for _, ex, _ in recuperados}
            pool = [
                (nota, ex)
                for nota, ex in pontuados
                if ex.id not in ids_usados and ex.categoria != "acao"
            ]
            faltam = min(K_RECUPERADOS - len(recuperados), len(pool))
            if faltam > 0:
                for nota, ex in random.sample(pool, faltam):
                    recuperados.append((nota, ex, "sorteado"))

        # Respeita MAX_CARACTERES_EXEMPLOS priorizando o núcleo e os recuperados de maior nota.
        chars_usados = 0
        nucleo_final: list[ExemploRegistro] = []
        for ex in self._nucleo:
            custo = len(ex.pergunta) + len(ex.resposta)
            if chars_usados + custo > MAX_CARACTERES_EXEMPLOS:
                continue
            nucleo_final.append(ex)
            chars_usados += custo

        recuperados_por_relevancia = sorted(
            recuperados,
            key=lambda item: (item[2] == "recuperado", item[0], -item[1].id),
            reverse=True,
        )
        recuperados_mantidos: list[tuple[float, ExemploRegistro, str]] = []
        for item in recuperados_por_relevancia:
            custo = len(item[1].pergunta) + len(item[1].resposta)
            if chars_usados + custo > MAX_CARACTERES_EXEMPLOS:
                continue
            recuperados_mantidos.append(item)
            chars_usados += custo

        # Ordem crescente de pontuação: mais parecido por último, perto da mensagem do usuário.
        recuperados_mantidos.sort(key=lambda item: (item[0], item[1].id))

        mensagens: list[dict[str, str]] = []
        escolhidos: list[ExemploEscolhido] = []
        for ex in nucleo_final:
            mensagens.append({"role": "user", "content": ex.pergunta})
            mensagens.append({"role": "assistant", "content": ex.resposta})
            escolhidos.append(
                ExemploEscolhido(
                    categoria=ex.categoria,
                    pergunta=ex.pergunta,
                    pontuacao=0.0,
                    origem="nucleo",
                )
            )
        for nota, ex, origem in recuperados_mantidos:
            mensagens.append({"role": "user", "content": ex.pergunta})
            mensagens.append({"role": "assistant", "content": ex.resposta})
            escolhidos.append(
                ExemploEscolhido(
                    categoria=ex.categoria,
                    pergunta=ex.pergunta,
                    pontuacao=nota,
                    origem=origem,
                )
            )

        return ResultadoSelecao(
            mensagens=mensagens,
            escolhidos=escolhidos,
            usou_fallback=False,
        )


_SELETOR_PADRAO = SeletorExemplos()


def selecionar_com_detalhes(texto_usuario: str) -> ResultadoSelecao:
    """Seleciona exemplos usando o seletor padrão carregado em memória."""
    return _SELETOR_PADRAO.selecionar_com_detalhes(texto_usuario)


def selecionar(texto_usuario: str) -> list[dict[str, str]]:
    """Retorna os exemplos selecionados no formato de mensagens user/assistant."""
    return _SELETOR_PADRAO.selecionar_com_detalhes(texto_usuario).mensagens

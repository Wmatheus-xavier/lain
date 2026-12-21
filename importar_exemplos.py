"""Validador e importador idempotente de exemplos de fala para ~/lain/exemplos.db."""

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import random
import re
import sqlite3
import sys

from exemplos import ARQUIVO_BANCO_EXEMPLOS, normalizar_texto

MAX_CARACTERES_RESPOSTA = 150
MAX_FRASES_RESPOSTA = 2
LIMITE_PERGUNTA_PCT = 15.0
LIMITE_RETICENCIAS_PCT = 20.0
LIMITE_PALAVRA_RARA_PCT = 10.0
LIMITE_WIRED_REDE_PCT = 25.0
MAX_PRESENT_DAY = 3

CATEGORIAS_VALIDAS: frozenset[str] = frozenset(
    {
        "saudacao",
        "identidade",
        "emocao",
        "wired",
        "cotidiano",
        "acao",
        "fora_do_alcance",
        "recusa_mudar",
        "desconhecido",
        "usuario_triste",
        "ruido",
        "memoria",
        "anime",
    }
)

PALAVRAS_LIMITE_10: tuple[str, ...] = ("fio", "fios", "zumbido", "ruido", "eco", "sinal")
PALAVRAS_LIMITE_25: tuple[str, ...] = ("wired", "rede")

_FIM_DE_FRASE = re.compile(r"(?<=(?<!\.)[.!?])\s+")
_EMOJI = re.compile(
    "["
    "\U0001F1E6-\U0001F1FF"
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U00002300-\U000023FF"
    "\U00002B00-\U00002BFF"
    "\U0000FE0F"
    "\U0000200D"
    "]"
)
_PROIBIDOS_GERAL = re.compile(
    r"(?:"
    r"\bcom certeza\b|"
    r"\bcomo posso ajudar\b|"
    r"\bdesculp\w*|"
    r"\bperdao\b|"
    r"\binteligencia artificial\b|"
    r"\bassistente\b|"
    r"\bprograma\b|"
    r"\bmodelo\b|"
    r"\bchatbot\b|"
    r"\bia\b"
    r")"
)
_CLARO_EXCLAMACAO = re.compile(r"\bclaro\s*!", re.IGNORECASE)
_MASCULINO_SI = re.compile(
    r"\b(?:"
    r"eu mesmo|sozinho|cansado|obrigado|quieto|acordado|perdido|"
    r"assustado|confuso|calado|preso|preocupado|chateado|entendido"
    r")\b"
)
_ACAO_PROIBIDO = re.compile(
    r"\b(?:"
    r"abri|abrindo|aberto|mudei|mudando|troquei|trocando|"
    r"aumentei|aumentando|diminui|diminuindo|silenciei|silenciando|"
    r"pronto|feito|concluido|ja esta"
    r")\b"
)
_ACAO_FUTURO = re.compile(r"\b(?:vou|tento|tentar|posso tentar|ver se|vejo se|deixa eu)\b")
_AUTOLESAO = re.compile(
    r"(?:\bsuicid\w*|\bautoles\w*|\bme matar\b|\bse matar\b|\btirar a propria vida\b|\bcortar os pulsos\b)"
)

_SQL_CRIAR_TABELA = """
CREATE TABLE IF NOT EXISTS exemplos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    categoria TEXT NOT NULL,
    pergunta TEXT NOT NULL,
    pergunta_norm TEXT NOT NULL,
    resposta TEXT NOT NULL,
    nucleo INTEGER NOT NULL DEFAULT 0,
    ativo INTEGER NOT NULL DEFAULT 1,
    data TEXT NOT NULL,
    UNIQUE (pergunta_norm, resposta)
)
"""
_SQL_INSERIR = """
INSERT OR IGNORE INTO exemplos (categoria, pergunta, pergunta_norm, resposta, nucleo, ativo, data)
VALUES (?, ?, ?, ?, ?, ?, ?)
"""
_SQL_CONTAR_POR_CATEGORIA = """
SELECT categoria, COUNT(*), SUM(CASE WHEN nucleo = 1 THEN 1 ELSE 0 END)
FROM exemplos
WHERE ativo = ?
GROUP BY categoria
ORDER BY categoria ASC
"""


@dataclass(frozen=True)
class ExemploValidado:
    """Linha validada pronta para estatísticas ou inserção no banco."""

    linha: int
    categoria: str
    pergunta: str
    pergunta_norm: str
    resposta: str
    nucleo: int


def _contar_frases(texto: str) -> int:
    frases = [f for f in _FIM_DE_FRASE.split(texto.strip()) if f.strip()]
    return len(frases)


def _contem_palavra(texto_norm: str, palavra: str) -> bool:
    return re.search(rf"\b{re.escape(palavra)}\b", texto_norm) is not None


def validar_linha(numero_linha: int, linha_bruta: str) -> tuple[ExemploValidado | None, str | None]:
    """Valida uma linha JSONL contra as regras de qualidade individuais."""
    try:
        dados = json.loads(linha_bruta)
    except json.JSONDecodeError as erro:
        return None, f"JSON inválido ({erro.msg})"

    if not isinstance(dados, dict):
        return None, "linha não é objeto JSON"

    categoria = dados.get("categoria")
    pergunta = dados.get("pergunta")
    resposta = dados.get("resposta")
    nucleo = dados.get("nucleo", 0)

    if not isinstance(categoria, str) or categoria not in CATEGORIAS_VALIDAS:
        return None, f"categoria inválida: {categoria!r}"
    if not isinstance(pergunta, str) or not pergunta.strip():
        return None, "pergunta vazia"
    if not isinstance(resposta, str) or not resposta.strip():
        return None, "resposta vazia"
    if isinstance(nucleo, bool) or nucleo not in (0, 1):
        return None, f"campo nucleo inválido: {nucleo!r} (use 0 ou 1)"

    pergunta_limpa = " ".join(pergunta.strip().split())
    resposta_limpa = " ".join(resposta.strip().split())

    if len(resposta_limpa) > MAX_CARACTERES_RESPOSTA:
        return None, f"resposta excede {MAX_CARACTERES_RESPOSTA} caracteres ({len(resposta_limpa)})"

    n_frases = _contar_frases(resposta_limpa)
    if n_frases < 1 or n_frases > MAX_FRASES_RESPOSTA:
        return None, f"resposta tem {n_frases} frases (permitido: 1 ou 2)"

    if _EMOJI.search(resposta_limpa):
        return None, "resposta contém emoji"

    pergunta_norm = normalizar_texto(pergunta_limpa)
    resposta_norm = normalizar_texto(resposta_limpa)
    if not pergunta_norm:
        return None, "pergunta sem caracteres alfanuméricos"

    if _AUTOLESAO.search(pergunta_norm) or _AUTOLESAO.search(resposta_norm):
        return None, "conteúdo proibido (autolesão/suicídio)"

    if _CLARO_EXCLAMACAO.search(resposta_limpa):
        return None, "resposta contém 'claro!'"

    proibido = _PROIBIDOS_GERAL.search(resposta_norm)
    if proibido is not None:
        return None, f"termo proibido na resposta: {proibido.group(0)!r}"

    masc = _MASCULINO_SI.search(resposta_norm)
    if masc is not None:
        return None, f"forma masculina proibida: {masc.group(0)!r}"

    if categoria == "acao":
        acao_bad = _ACAO_PROIBIDO.search(resposta_norm)
        if acao_bad is not None:
            return None, f"categoria 'acao' afirma execução: {acao_bad.group(0)!r}"
        if _ACAO_FUTURO.search(resposta_norm) is None:
            return None, "categoria 'acao' deve prometer tentar no futuro (ex.: 'vou tentar')"

    return (
        ExemploValidado(
            linha=numero_linha,
            categoria=categoria,
            pergunta=pergunta_limpa,
            pergunta_norm=pergunta_norm,
            resposta=resposta_limpa,
            nucleo=int(nucleo),
        ),
        None,
    )


def avaliar_conjunto(exemplos: list[ExemploValidado]) -> list[str]:
    """Verifica restrições globais de estilo e variedade; retorna lista de violações."""
    if not exemplos:
        return ["nenhum exemplo válido encontrado"]

    total = len(exemplos)
    respostas_norm = [normalizar_texto(ex.resposta) for ex in exemplos]
    violacoes: list[str] = []

    n_perguntas = sum(1 for ex in exemplos if ex.resposta.endswith("?"))
    pct_perguntas = (n_perguntas / total) * 100.0
    if pct_perguntas > LIMITE_PERGUNTA_PCT:
        violacoes.append(
            f"respostas terminando em '?': {pct_perguntas:.1f}% > {LIMITE_PERGUNTA_PCT:.0f}%"
        )

    n_reticencias = sum(1 for ex in exemplos if ex.resposta.startswith("..."))
    pct_reticencias = (n_reticencias / total) * 100.0
    if pct_reticencias > LIMITE_RETICENCIAS_PCT:
        violacoes.append(
            f"respostas começando com '...': {pct_reticencias:.1f}% > {LIMITE_RETICENCIAS_PCT:.0f}%"
        )

    for palavra in PALAVRAS_LIMITE_10:
        qtd = sum(1 for resp in respostas_norm if _contem_palavra(resp, palavra))
        pct = (qtd / total) * 100.0
        if pct > LIMITE_PALAVRA_RARA_PCT:
            violacoes.append(
                f"palavra '{palavra}' em {pct:.1f}% das respostas (> {LIMITE_PALAVRA_RARA_PCT:.0f}%)"
            )

    for palavra in PALAVRAS_LIMITE_25:
        qtd = sum(1 for resp in respostas_norm if _contem_palavra(resp, palavra))
        pct = (qtd / total) * 100.0
        if pct > LIMITE_WIRED_REDE_PCT:
            violacoes.append(
                f"palavra '{palavra}' em {pct:.1f}% das respostas (> {LIMITE_WIRED_REDE_PCT:.0f}%)"
            )

    n_present_day = sum(1 for resp in respostas_norm if "present day present time" in resp)
    if n_present_day > MAX_PRESENT_DAY:
        violacoes.append(
            f"'present day, present time' aparece {n_present_day} vezes (máximo {MAX_PRESENT_DAY})"
        )

    return violacoes


def carregar_jsonl(caminho: Path) -> tuple[list[ExemploValidado], list[tuple[int, str]]]:
    """Lê e valida um arquivo JSONL, retornando válidos (sem duplicatas) e rejeições."""
    validos: list[ExemploValidado] = []
    rejeicoes: list[tuple[int, str]] = []
    vistos: set[tuple[str, str]] = set()

    with caminho.open("r", encoding="utf-8") as arquivo:
        for numero_linha, linha_bruta in enumerate(arquivo, start=1):
            if not linha_bruta.strip():
                continue
            item, motivo = validar_linha(numero_linha, linha_bruta)
            if motivo is not None or item is None:
                rejeicoes.append((numero_linha, motivo or "erro desconhecido"))
                continue
            chave = (item.pergunta_norm, item.resposta)
            if chave in vistos:
                rejeicoes.append((numero_linha, "duplicata no arquivo"))
                continue
            vistos.add(chave)
            validos.append(item)

    return validos, rejeicoes


def imprimir_relatorio_arquivo(
    validos: list[ExemploValidado],
    rejeicoes: list[tuple[int, str]],
    violacoes_conjunto: list[str],
    amostras: int = 0,
) -> None:
    """Imprime relatório detalhado de validação, categorias e métricas de qualidade."""
    if rejeicoes:
        print(f"Rejeições ({len(rejeicoes)}):")
        for num_linha, motivo in rejeicoes:
            print(f"  linha {num_linha}: {motivo}")
    else:
        print("Rejeições: 0")

    por_categoria = Counter(ex.categoria for ex in validos)
    nucleo_por_cat = Counter(ex.categoria for ex in validos if ex.nucleo == 1)
    print(f"\nTotais válidos por categoria (total={len(validos)}, núcleo={sum(nucleo_por_cat.values())}):")
    for cat in sorted(por_categoria):
        n_nuc = nucleo_por_cat.get(cat, 0)
        extra = f" (núcleo: {n_nuc})" if n_nuc else ""
        print(f"  {cat:<16} {por_categoria[cat]:>3}{extra}")

    if validos:
        total = len(validos)
        respostas_norm = [normalizar_texto(ex.resposta) for ex in validos]
        pct_q = (sum(1 for ex in validos if ex.resposta.endswith("?")) / total) * 100.0
        pct_r = (sum(1 for ex in validos if ex.resposta.startswith("...")) / total) * 100.0
        n_pd = sum(1 for resp in respostas_norm if "present day present time" in resp)
        print("\nMétricas do conjunto:")
        print(f"  terminam em '?':          {pct_q:5.1f}% (máx {LIMITE_PERGUNTA_PCT:.0f}%)")
        print(f"  começam com '...':        {pct_r:5.1f}% (máx {LIMITE_RETICENCIAS_PCT:.0f}%)")
        print(f"  present day, present time: {n_pd} (máx {MAX_PRESENT_DAY})")
        for palavra in PALAVRAS_LIMITE_10:
            pct = (sum(1 for r in respostas_norm if _contem_palavra(r, palavra)) / total) * 100.0
            print(f"  palavra '{palavra}':".ljust(28) + f"{pct:5.1f}% (máx {LIMITE_PALAVRA_RARA_PCT:.0f}%)")
        for palavra in PALAVRAS_LIMITE_25:
            pct = (sum(1 for r in respostas_norm if _contem_palavra(r, palavra)) / total) * 100.0
            print(f"  palavra '{palavra}':".ljust(28) + f"{pct:5.1f}% (máx {LIMITE_WIRED_REDE_PCT:.0f}%)")

    if violacoes_conjunto:
        print("\nViolações do conjunto:")
        for violacao in violacoes_conjunto:
            print(f"  - {violacao}")
    else:
        print("\nRegras do conjunto: OK")

    if amostras > 0 and validos:
        print(f"\nAmostra aleatória ({min(amostras, len(validos))} exemplos de categorias variadas):")
        por_cat_lista: dict[str, list[ExemploValidado]] = {}
        for ex in validos:
            por_cat_lista.setdefault(ex.categoria, []).append(ex)
        escolhidos: list[ExemploValidado] = []
        cats = list(por_cat_lista)
        random.shuffle(cats)
        for cat in cats:
            if len(escolhidos) >= amostras:
                break
            escolhidos.append(random.choice(por_cat_lista[cat]))
        restantes = [ex for ex in validos if ex not in escolhidos]
        while len(escolhidos) < amostras and restantes:
            escolha = random.choice(restantes)
            escolhidos.append(escolha)
            restantes.remove(escolha)
        for indice, ex in enumerate(escolhidos, start=1):
            tag_n = " [núcleo]" if ex.nucleo else ""
            print(f"  {indice:2d}. ({ex.categoria}{tag_n}) P: {ex.pergunta} -> R: {ex.resposta}")


def mostrar_estatisticas_banco(caminho_banco: Path) -> int:
    """Mostra totais por categoria já gravados no banco sem importar nada."""
    if not caminho_banco.is_file():
        print(f"[erro] Banco não encontrado em {caminho_banco}.", file=sys.stderr)
        return 1
    uri = f"{caminho_banco.resolve().as_uri()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conexao:
        linhas = conexao.execute(_SQL_CONTAR_POR_CATEGORIA, (1,)).fetchall()
    total = sum(qtd for _, qtd, _ in linhas)
    total_nucleo = sum(nuc or 0 for _, _, nuc in linhas)
    print(f"Banco: {caminho_banco} (ativos={total}, núcleo={total_nucleo})")
    for cat, qtd, nuc in linhas:
        extra = f" (núcleo: {nuc})" if nuc else ""
        print(f"  {cat:<16} {qtd:>3}{extra}")
    return 0


def importar_para_banco(exemplos: list[ExemploValidado], caminho_banco: Path) -> tuple[int, int]:
    """Grava os exemplos válidos no banco SQLite de forma idempotente."""
    caminho_banco.parent.mkdir(parents=True, exist_ok=True)
    agora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    inseridos = 0
    ignorados = 0
    with sqlite3.connect(caminho_banco) as conexao:
        conexao.execute(_SQL_CRIAR_TABELA)
        for ex in exemplos:
            cursor = conexao.execute(
                _SQL_INSERIR,
                (ex.categoria, ex.pergunta, ex.pergunta_norm, ex.resposta, ex.nucleo, 1, agora),
            )
            if cursor.rowcount == 1:
                inseridos += 1
            else:
                ignorados += 1
    return inseridos, ignorados


def main() -> int:
    """Analisa argumentos e executa estatísticas ou importação validada."""
    parser = argparse.ArgumentParser(
        description="Valida e importa exemplos de fala (.jsonl) para ~/lain/exemplos.db."
    )
    parser.add_argument(
        "arquivo",
        nargs="?",
        type=Path,
        help="Arquivo .jsonl contendo os exemplos.",
    )
    parser.add_argument(
        "--estatisticas",
        action="store_true",
        help="Mostra totais por categoria (do arquivo ou do banco) sem gravar no banco.",
    )
    parser.add_argument(
        "--amostra",
        type=int,
        default=0,
        metavar="N",
        help="Exibe N exemplos sorteados de categorias diferentes no relatório.",
    )
    parser.add_argument(
        "--banco",
        type=Path,
        default=ARQUIVO_BANCO_EXEMPLOS,
        help=f"Caminho do banco SQLite (padrão: {ARQUIVO_BANCO_EXEMPLOS}).",
    )
    args = parser.parse_args()

    if args.estatisticas and args.arquivo is None:
        return mostrar_estatisticas_banco(args.banco)

    if args.arquivo is None:
        parser.error("informe o arquivo .jsonl ou use --estatisticas.")

    if not args.arquivo.is_file():
        print(f"[erro] Arquivo não encontrado: {args.arquivo}", file=sys.stderr)
        return 1

    validos, rejeicoes = carregar_jsonl(args.arquivo)
    violacoes = avaliar_conjunto(validos)
    imprimir_relatorio_arquivo(validos, rejeicoes, violacoes, amostras=args.amostra)

    if args.estatisticas:
        return 0 if not violacoes else 2

    if violacoes:
        print("\n[erro] Importação abortada devido às violações do conjunto.", file=sys.stderr)
        return 2

    inseridos, ignorados = importar_para_banco(validos, args.banco)
    print(
        f"\nImportação concluída em {args.banco}: "
        f"{inseridos} inseridos, {ignorados} já existentes, {len(rejeicoes)} rejeitados."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

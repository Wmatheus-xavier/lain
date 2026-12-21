"""Memória persistente da Lain em SQLite (histórico de mensagens e fatos do usuário)."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import sqlite3

ARQUIVO_BANCO = Path.home() / "lain" / "memoria.db"
MAX_MENSAGENS_RECARGA = 6
MAX_CARACTERES_FATO = 200
MAX_FATOS = 10

_SQL_CRIAR_MENSAGENS = """
CREATE TABLE IF NOT EXISTS mensagens (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    data TEXT NOT NULL,
    papel TEXT NOT NULL,
    texto TEXT NOT NULL
)
"""

_SQL_CRIAR_FATOS = """
CREATE TABLE IF NOT EXISTS fatos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    data TEXT NOT NULL,
    texto TEXT NOT NULL
)
"""

_SQL_INSERIR_MENSAGEM = "INSERT INTO mensagens (data, papel, texto) VALUES (?, ?, ?)"
_SQL_ULTIMAS_MENSAGENS = """
SELECT papel, texto
FROM (
    SELECT id, papel, texto
    FROM mensagens
    WHERE papel IN (?, ?)
    ORDER BY id DESC
    LIMIT ?
)
ORDER BY id ASC
"""
_SQL_CONTAR_FATOS = "SELECT COUNT(*) FROM fatos"
_SQL_INSERIR_FATO = "INSERT INTO fatos (data, texto) VALUES (?, ?)"
_SQL_LISTAR_FATOS = "SELECT id, data, texto FROM fatos ORDER BY id ASC"
_SQL_APAGAR_FATO_POR_ID = "DELETE FROM fatos WHERE id = ?"
_SQL_APAGAR_MENSAGENS = "DELETE FROM mensagens"
_SQL_APAGAR_FATOS = "DELETE FROM fatos"


class ErroValidacaoMemoria(ValueError):
    """Erro de validação de entrada do usuário em comandos de memória."""


@dataclass(frozen=True)
class Fato:
    """Fato explícito registrado pelo usuário."""

    id: int
    data: str
    texto: str


def _agora_formatado() -> str:
    """Retorna data e hora atuais no formato padrão dos logs da Lain."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class GerenciadorMemoria:
    """Gerencia histórico de mensagens e fatos no SQLite com degradação segura."""

    def __init__(self, caminho_banco: Path = ARQUIVO_BANCO) -> None:
        self._caminho = caminho_banco
        self._conexao: sqlite3.Connection | None = None
        self._disponivel = False
        self._aviso_emitido = False

    @property
    def disponivel(self) -> bool:
        """Indica se o banco SQLite está operacional nesta sessão."""
        return self._disponivel and self._conexao is not None

    def _tratar_falha(self, erro: Exception) -> None:
        """Desativa a memória e exibe aviso único curto para o chat seguir sem banco."""
        self._disponivel = False
        if self._conexao is not None:
            try:
                self._conexao.close()
            except sqlite3.Error:
                pass
            self._conexao = None

        if not self._aviso_emitido:
            self._aviso_emitido = True
            print(f"[memória] Banco indisponível ({erro}). Seguindo sem memória.")

    def iniciar(self) -> None:
        """Abre o banco SQLite e garante a existência das tabelas."""
        try:
            self._caminho.parent.mkdir(parents=True, exist_ok=True)
            conexao = sqlite3.connect(self._caminho)
            with conexao:
                conexao.execute(_SQL_CRIAR_MENSAGENS)
                conexao.execute(_SQL_CRIAR_FATOS)
            self._conexao = conexao
            self._disponivel = True
        except (sqlite3.Error, OSError) as erro:
            self._tratar_falha(erro)

    def fechar(self) -> None:
        """Fecha a conexão SQLite ao encerrar o programa."""
        self._disponivel = False
        if self._conexao is not None:
            try:
                self._conexao.close()
            except sqlite3.Error:
                pass
            self._conexao = None

    def carregar_ultimas_mensagens(
        self, limite: int = MAX_MENSAGENS_RECARGA
    ) -> list[dict[str, str]]:
        """Recarrega as últimas mensagens em ordem cronológica para o histórico."""
        if not self.disponivel or self._conexao is None or limite <= 0:
            return []
        try:
            cursor = self._conexao.execute(
                _SQL_ULTIMAS_MENSAGENS, ("user", "assistant", limite)
            )
            linhas = cursor.fetchall()
        except (sqlite3.Error, OSError) as erro:
            self._tratar_falha(erro)
            return []
        return [{"role": papel, "content": texto} for papel, texto in linhas]

    def registrar_troca(self, texto_usuario: str, resposta_lain: str) -> None:
        """Grava uma troca completa (usuário e resposta da Lain) em uma transação."""
        if not self.disponivel or self._conexao is None:
            return
        agora = _agora_formatado()
        try:
            with self._conexao:
                self._conexao.execute(_SQL_INSERIR_MENSAGEM, (agora, "user", texto_usuario))
                self._conexao.execute(
                    _SQL_INSERIR_MENSAGEM, (agora, "assistant", resposta_lain)
                )
        except (sqlite3.Error, OSError) as erro:
            self._tratar_falha(erro)

    def listar_fatos(self) -> list[Fato]:
        """Retorna todos os fatos cadastrados ordenados por criação."""
        if not self.disponivel or self._conexao is None:
            return []
        try:
            cursor = self._conexao.execute(_SQL_LISTAR_FATOS)
            linhas = cursor.fetchall()
        except (sqlite3.Error, OSError) as erro:
            self._tratar_falha(erro)
            return []
        return [Fato(id=id_fato, data=data, texto=texto) for id_fato, data, texto in linhas]

    def obter_textos_fatos(self) -> list[str]:
        """Retorna apenas os textos dos fatos salvos para injeção no system prompt."""
        return [fato.texto for fato in self.listar_fatos()]

    def adicionar_fato(self, texto: str) -> Fato | None:
        """Valida e grava um novo fato (máximo 200 caracteres e 10 fatos)."""
        texto_limpo = " ".join(texto.split())
        if not texto_limpo:
            raise ErroValidacaoMemoria(
                f"Uso: /lembrar <texto> (até {MAX_CARACTERES_FATO} caracteres)."
            )
        if len(texto_limpo) > MAX_CARACTERES_FATO:
            raise ErroValidacaoMemoria(
                f"Fato muito longo ({len(texto_limpo)}/{MAX_CARACTERES_FATO} caracteres)."
            )

        if not self.disponivel or self._conexao is None:
            return None

        try:
            total = int(self._conexao.execute(_SQL_CONTAR_FATOS).fetchone()[0])
            if total >= MAX_FATOS:
                raise ErroValidacaoMemoria(
                    f"Limite de {MAX_FATOS} fatos atingido. Use /esquecer N para liberar espaço."
                )
            agora = _agora_formatado()
            with self._conexao:
                cursor = self._conexao.execute(_SQL_INSERIR_FATO, (agora, texto_limpo))
                id_novo = int(cursor.lastrowid or 0)
            return Fato(id=id_novo, data=agora, texto=texto_limpo)
        except ErroValidacaoMemoria:
            raise
        except (sqlite3.Error, OSError) as erro:
            self._tratar_falha(erro)
            return None

    def remover_fato(self, numero: int) -> Fato | None:
        """Remove o fato pela numeração (1..N) exibida em /memorias."""
        if numero < 1:
            raise ErroValidacaoMemoria("Informe um número válido. Use /memorias para consultar.")
        if not self.disponivel or self._conexao is None:
            return None

        fatos = self.listar_fatos()
        if not self.disponivel:
            return None
        if numero > len(fatos):
            raise ErroValidacaoMemoria(
                f"Fato {numero} não encontrado. Use /memorias para ver os números."
            )

        alvo = fatos[numero - 1]
        try:
            with self._conexao:
                self._conexao.execute(_SQL_APAGAR_FATO_POR_ID, (alvo.id,))
            return alvo
        except (sqlite3.Error, OSError) as erro:
            self._tratar_falha(erro)
            return None

    def apagar_tudo(self) -> bool:
        """Apaga todas as mensagens e fatos do banco SQLite."""
        if not self.disponivel or self._conexao is None:
            return False
        try:
            with self._conexao:
                self._conexao.execute(_SQL_APAGAR_MENSAGENS)
                self._conexao.execute(_SQL_APAGAR_FATOS)
            return True
        except (sqlite3.Error, OSError) as erro:
            self._tratar_falha(erro)
            return False

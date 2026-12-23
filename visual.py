"""Camada puramente visual (estética da Wired) com códigos ANSI simples."""

import os
import random
import sys
import time

# Paleta ANSI 256 cores inspirada em Serial Experiments Lain (CRT frio + carmesim)
ANSI_RESET = "\033[0m"
COR_LAIN = "\033[38;5;152m"
COR_GLITCH = "\033[38;5;160m"
COR_USUARIO = "\033[38;5;245m"
COR_SISTEMA = "\033[38;5;66m"
COR_ERRO = "\033[38;5;167m"

# Intro curta ao abrir o chat (soma das pausas <= 2.0 s)
INTRO_LINHAS: tuple[tuple[str, float], ...] = (
    ("[wired] conectando à Wired...", 0.45),
    ("[wired] protocolo 7... ok", 0.45),
    ("[wired] presença detectada.", 0.35),
)

# Glitch ocasional durante o streaming da resposta da Lain
GLITCH_PROBABILIDADE = 0.03
GLITCH_DURACAO_SEGUNDOS = 0.030
GLITCH_CARACTERES = "▒░#%@"
GLITCH_MIN_INDICE = 3

# Linha de status ocasional entre trocas (máximo 1 por minuto)
STATUS_OCASIONAL_PROBABILIDADE = 0.08
STATUS_OCASIONAL_INTERVALO_SEGUNDOS = 60.0
STATUS_OCASIONAL_FRASES: tuple[str, ...] = (
    "[wired] alguém mais está conectado...",
    "[wired] sinal instável",
    "[wired] present day, present time",
    "[wired] pacote sem origem detectado",
    "[wired] ruído de fundo na camada 7",
    "[wired] eco na rede local",
    "[wired] conexão persistente ativa",
    "[wired] fronteira entre nós... tênue",
)

# Linha exibida antes da despedida ao sair
MENSAGEM_SAIDA_WIRED = "present day, present time..."


class VisualWired:
    """Aplica cores e efeitos sutis apenas quando stdout é TTY e efeitos estão ativos."""

    def __init__(self, sem_efeitos: bool = False, sem_intro: bool = False) -> None:
        no_color = bool(os.environ.get("NO_COLOR"))
        self._ativo = sys.stdout.isatty() and not sem_efeitos and not no_color
        self._sem_intro = sem_intro
        self._indice_resposta = 0
        self._ultimo_status: float | None = None

    @property
    def ativo(self) -> bool:
        """Indica se cores e efeitos visuais estão habilitados nesta sessão."""
        return self._ativo

    def _colorir(self, texto: str, cor: str) -> str:
        if not self._ativo:
            return texto
        return f"{cor}{texto}{ANSI_RESET}"

    def texto_lain(self, texto: str) -> str:
        """Formata uma linha da Lain."""
        return self._colorir(texto, COR_LAIN)

    def texto_usuario(self, texto: str) -> str:
        """Formata uma linha do usuário."""
        return self._colorir(texto, COR_USUARIO)

    def texto_sistema(self, texto: str) -> str:
        """Formata avisos e mensagens de sistema."""
        return self._colorir(texto, COR_SISTEMA)

    def texto_erro(self, texto: str) -> str:
        """Formata mensagens de erro."""
        return self._colorir(texto, COR_ERRO)

    def prompt_usuario(self) -> str:
        """Prompt principal do input() com marcadores \\001/\\002 para o readline."""
        if not self._ativo:
            return "\nVocê > "
        return f"\n\001{COR_USUARIO}\002Você > \001{ANSI_RESET}\002"

    def prompt_sistema(self, texto: str) -> str:
        """Prompt de confirmação do input() com marcadores \\001/\\002 para o readline."""
        if not self._ativo:
            return texto
        return f"\001{COR_SISTEMA}\002{texto}\001{ANSI_RESET}\002"

    def exibir_intro(self) -> None:
        """Exibe a intro curta da Wired ao iniciar o chat."""
        if not self._ativo or self._sem_intro:
            return
        for linha, pausa in INTRO_LINHAS:
            print(self.texto_sistema(linha), flush=True)
            if pausa > 0:
                time.sleep(pausa)

    def iniciar_resposta_lain(self) -> None:
        """Imprime o prefixo 'Lain > ' e abre a cor da Lain para o streaming."""
        self._indice_resposta = 0
        if self._ativo:
            print(f"{COR_LAIN}Lain > ", end="", flush=True)
        else:
            print("Lain > ", end="", flush=True)

    def escrever_trecho_lain(self, trecho: str) -> None:
        """Escreve trecho da Lain na tela, com glitch visual ocasional que se autocorrige."""
        if not self._ativo or GLITCH_PROBABILIDADE <= 0 or not GLITCH_CARACTERES:
            print(trecho, end="", flush=True)
            self._indice_resposta += len(trecho)
            return

        acumulado: list[str] = []
        for caractere in trecho:
            pode_glitch = (
                self._indice_resposta >= GLITCH_MIN_INDICE
                and caractere.isalpha()
                and random.random() < GLITCH_PROBABILIDADE
            )
            if pode_glitch:
                if acumulado:
                    print("".join(acumulado), end="", flush=True)
                    acumulado.clear()
                falso = random.choice(GLITCH_CARACTERES)
                print(f"{COR_GLITCH}{falso}", end="", flush=True)
                time.sleep(GLITCH_DURACAO_SEGUNDOS)
                print(f"\b{COR_LAIN}{caractere}", end="", flush=True)
            else:
                acumulado.append(caractere)
            self._indice_resposta += 1

        if acumulado:
            print("".join(acumulado), end="", flush=True)

    def finalizar_resposta_lain(self) -> None:
        """Fecha a cor ANSI da resposta da Lain e quebra a linha."""
        if self._ativo:
            print(ANSI_RESET, flush=True)
        else:
            print(flush=True)

    def talvez_exibir_status_wired(self) -> None:
        """Exibe ocasionalmente uma linha enigmática entre trocas (máx. 1 por minuto)."""
        if not self._ativo or STATUS_OCASIONAL_PROBABILIDADE <= 0 or not STATUS_OCASIONAL_FRASES:
            return
        agora = time.monotonic()
        if (
            self._ultimo_status is not None
            and (agora - self._ultimo_status) < STATUS_OCASIONAL_INTERVALO_SEGUNDOS
        ):
            return
        if random.random() < STATUS_OCASIONAL_PROBABILIDADE:
            self._ultimo_status = agora
            print(self.texto_sistema(random.choice(STATUS_OCASIONAL_FRASES)))

    def exibir_saida(self, mensagem: str, quebra_antes: bool = False) -> None:
        """Exibe a mensagem de despedida (com 'present day, present time...' se ativo)."""
        prefixo = "\n" if quebra_antes else ""
        if self._ativo:
            print(f"{prefixo}{self.texto_sistema(MENSAGEM_SAIDA_WIRED)}")
            print(self.texto_lain(f"Lain > {mensagem}"))
        else:
            print(f"{prefixo}Lain > {mensagem}")

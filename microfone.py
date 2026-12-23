"""Entrada por microfone push-to-talk usando pw-record, soundfile e faster-whisper."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import unicodedata

try:
    from faster_whisper import WhisperModel
    import numpy as np
    import soundfile as sf
except ImportError:
    WhisperModel = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]
    sf = None  # type: ignore[assignment]

MODELO_WHISPER = "base"
MODELOS_WHISPER_VALIDOS: tuple[str, ...] = ("base", "small")
TAXA_AMOSTRAGEM = 16000
CANAIS = 1
DURACAO_MINIMA_SEGUNDOS = 0.5
DURACAO_MAXIMA_SEGUNDOS = 30.0
TIMEOUT_INICIO_GRAVACAO_SEGUNDOS = 5.0
PROMPT_INICIAL_WHISPER = "Conversa em português do Brasil."
PROMPT_CONFIRMACAO_WHISPER = "Responda sim ou não."

SILENCIO_FIM_SEGUNDOS = 0.85
SEM_FALA_TIMEOUT_SEGUNDOS = 8.0
FALA_MINIMA_SEGUNDOS = 0.3
CALIBRACAO_SEGUNDOS = 0.25
FATOR_LIMIAR = 3.0
LIMIAR_MINIMO = 0.015
JANELA_MS = 30

_BANDAS_ECO: tuple[int, ...] = (200, 400, 700, 1100, 1700, 2600, 3800, 5200, 7000)
CAUDA_ECO_SEGUNDOS = 0.65
LIMIAR_RESIDUAL_ECO = 0.25
HISTORICO_ECO_SEGUNDOS = 1.5
PREROLL_JANELAS = 10
FATOR_LIMIAR_FIM = 1.8

MAX_NO_SPEECH_PROB = 0.5
MIN_AVG_LOGPROB = -1.0

PALAVRAS_CONFIRMA_VOZ: frozenset[str] = frozenset({"sim", "confirmo", "confirma", "pode"})
PALAVRAS_CANCELA_VOZ: frozenset[str] = frozenset({"nao", "cancela", "para", "deixa"})
_PONTUACAO_CONFIRMACAO = re.compile(r"[^\w\s]")


@dataclass(frozen=True)
class ResultadoTranscricao:
    """Resultado de uma captura de voz (texto vazio indica nada ouvido)."""

    texto: str
    tempo_transcricao_ms: float | None = None


@dataclass(frozen=True)
class ResultadoConfirmacaoCaptura:
    """Resultado da captura de confirmação por voz ou teclado em paralelo."""

    origem: str  # "voz", "teclado", "cancelado" ou "erro"
    texto: str = ""


@dataclass(frozen=True)
class _ResultadoEsperaGravacao:
    """Estado de término da espera de gravação do pw-record."""

    ok: bool
    parou_por_limite: bool = False
    parou_por_enter: bool = False
    sem_fala: bool = False
    texto_teclado: str | None = None
    mensagem_exibida: bool = False
    motivo_debug: str = "erro"


def normalizar_confirmacao(texto: str) -> str:
    """Normaliza resposta de confirmação: minúsculas, sem acentos, sem pontuação e sem bordas."""
    sem_acentos = "".join(
        ch
        for ch in unicodedata.normalize("NFKD", texto.lower())
        if not unicodedata.combining(ch)
    )
    sem_pontuacao = _PONTUACAO_CONFIRMACAO.sub(" ", sem_acentos)
    return " ".join(sem_pontuacao.split())


def decidir_confirmacao_voz(texto: str) -> str:
    """Decide confirmação por igualdade exata; retorna 'confirmar', 'cancelar' ou 'indefinido'."""
    normalizado = normalizar_confirmacao(texto)
    if normalizado in PALAVRAS_CONFIRMA_VOZ:
        return "confirmar"
    if normalizado in PALAVRAS_CANCELA_VOZ:
        return "cancelar"
    return "indefinido"


def _encontrar_inicio_dados_wav(cabecalho: bytes) -> int | None:
    """Localiza o deslocamento do início das amostras PCM após o cabeçalho WAV (chunk 'data')."""
    if len(cabecalho) < 12 or cabecalho[:4] != b"RIFF" or cabecalho[8:12] != b"WAVE":
        return None
    pos = 12
    while pos + 8 <= len(cabecalho):
        chunk_id = cabecalho[pos : pos + 4]
        chunk_size = int.from_bytes(cabecalho[pos + 4 : pos + 8], "little")
        if chunk_id == b"data":
            return pos + 8
        pos += 8 + chunk_size + (chunk_size % 2)
    return None


class DetectorFimDeFala:
    """Monitora áudio em janelas de RMS para calibrar ruído e detectar início/fim de fala."""

    def __init__(
        self,
        taxa_amostragem: int = TAXA_AMOSTRAGEM,
        janela_ms: int = JANELA_MS,
        calibracao_segundos: float = CALIBRACAO_SEGUNDOS,
        fator_limiar: float = FATOR_LIMIAR,
        limiar_minimo: float = LIMIAR_MINIMO,
        fala_minima_segundos: float = FALA_MINIMA_SEGUNDOS,
        silencio_fim_segundos: float = SILENCIO_FIM_SEGUNDOS,
        sem_fala_timeout_segundos: float = SEM_FALA_TIMEOUT_SEGUNDOS,
    ) -> None:
        self._amostras_janela = max(1, int(taxa_amostragem * janela_ms / 1000))
        duracao_janela = self._amostras_janela / float(taxa_amostragem)
        self._janelas_calibracao = max(1, math.ceil(calibracao_segundos / duracao_janela - 1e-9))
        self._janelas_fala_minima = max(1, math.ceil(fala_minima_segundos / duracao_janela - 1e-9))
        self._janelas_silencio_fim = max(1, math.ceil(silencio_fim_segundos / duracao_janela - 1e-9))
        self._janelas_sem_fala = max(1, math.ceil(sem_fala_timeout_segundos / duracao_janela - 1e-9))
        self._fator_limiar = fator_limiar
        self._limiar_minimo = limiar_minimo

        self._calibrado = False
        self._ruido_fundo = 0.0
        self._limiar = limiar_minimo
        self._pico_rms = 0.0
        self._ultimo_rms = 0.0
        self._rms_calibracao: list[float] = []
        self._janelas_totais = 0
        self._janelas_acima_limiar = 0
        self._janelas_silencio_pos_fala = 0
        self._fala_detectada = False
        self._motivo_parada: str | None = None

        self._sobra_bytes = b""
        self._sobra_amostras: Any = np.empty(0, dtype=np.float32) if np is not None else []

    @property
    def calibrado(self) -> bool:
        """Indica se a janela inicial de calibração já foi concluída."""
        return self._calibrado

    @property
    def ruido_fundo(self) -> float:
        """Ruído de fundo estimado (percentil 25 do RMS durante a calibração)."""
        return self._ruido_fundo

    @property
    def limiar(self) -> float:
        """Limiar de RMS calculado após a calibração."""
        return self._limiar

    @property
    def pico_rms(self) -> float:
        """Maior valor de RMS observado até o momento."""
        return self._pico_rms

    @property
    def ultimo_rms(self) -> float:
        """Último valor de RMS calculado em janela de 30 ms."""
        return self._ultimo_rms

    @property
    def fala_detectada(self) -> bool:
        """Indica se houve fala contínua acima do limiar por FALA_MINIMA_SEGUNDOS."""
        return self._fala_detectada

    @property
    def motivo_parada(self) -> str | None:
        """Motivo de encerramento detectado ('silencio', 'sem_fala' ou None)."""
        return self._motivo_parada

    def alimentar_pcm_s16(self, dados: bytes) -> str | None:
        """Recebe bytes PCM s16 little-endian mono, normaliza para [-1, 1] e atualiza o estado."""
        if not dados or self._motivo_parada is not None or np is None:
            return self._motivo_parada
        bloco = self._sobra_bytes + dados
        resto = len(bloco) % 2
        if resto:
            self._sobra_bytes = bloco[-resto:]
            bloco = bloco[:-resto]
        else:
            self._sobra_bytes = b""
        if not bloco:
            return self._motivo_parada
        amostras = np.frombuffer(bloco, dtype="<i2").astype(np.float32) / 32768.0
        return self.alimentar_amostras(amostras)

    def alimentar_amostras(self, amostras: Any) -> str | None:
        """Recebe amostras float32 em [-1, 1], processa janelas completas e retorna motivo de parada."""
        if self._motivo_parada is not None or np is None:
            return self._motivo_parada
        novas = np.asarray(amostras, dtype=np.float32).reshape(-1)
        if novas.size == 0:
            return self._motivo_parada
        if self._sobra_amostras.size > 0:
            combinado = np.concatenate((self._sobra_amostras, novas))
        else:
            combinado = novas

        n_janelas = combinado.size // self._amostras_janela
        limite = n_janelas * self._amostras_janela
        self._sobra_amostras = combinado[limite:]

        for i in range(n_janelas):
            inicio = i * self._amostras_janela
            janela = combinado[inicio : inicio + self._amostras_janela]
            rms = float(np.sqrt(np.mean(janela * janela, dtype=np.float64)))
            self._ultimo_rms = rms
            if rms > self._pico_rms:
                self._pico_rms = rms
            self._janelas_totais += 1

            if not self._calibrado:
                self._rms_calibracao.append(rms)
                if len(self._rms_calibracao) >= self._janelas_calibracao:
                    self._ruido_fundo = float(np.percentile(self._rms_calibracao, 25))
                    self._limiar = max(self._ruido_fundo * self._fator_limiar, self._limiar_minimo)
                    self._calibrado = True
                continue

            if not self._fala_detectada:
                if rms > self._limiar:
                    self._janelas_acima_limiar += 1
                    if self._janelas_acima_limiar >= self._janelas_fala_minima:
                        self._fala_detectada = True
                        self._janelas_silencio_pos_fala = 0
                else:
                    self._janelas_acima_limiar = 0
                if not self._fala_detectada and self._janelas_totais >= self._janelas_sem_fala:
                    self._motivo_parada = "sem_fala"
                    return self._motivo_parada
            else:
                if rms <= self._limiar:
                    self._janelas_silencio_pos_fala += 1
                    if self._janelas_silencio_pos_fala >= self._janelas_silencio_fim:
                        self._motivo_parada = "silencio"
                        return self._motivo_parada
                else:
                    self._janelas_silencio_pos_fala = 0

        return self._motivo_parada


def _encerrar_gravacao(proc: subprocess.Popen[bytes]) -> None:
    """Encerra pw-record com SIGINT (fallback terminate -> kill) e aguarda o fim."""
    if proc.poll() is not None:
        return

    try:
        proc.send_signal(signal.SIGINT)
    except OSError:
        pass
    try:
        proc.wait(timeout=2.0)
        return
    except subprocess.TimeoutExpired:
        pass

    try:
        proc.terminate()
    except OSError:
        pass
    try:
        proc.wait(timeout=2.0)
        return
    except subprocess.TimeoutExpired:
        pass

    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass


def _ler_stderr(arquivo_stderr: Path) -> str:
    """Extrai a primeira linha de stderr gravada em arquivo, se disponível."""
    try:
        with arquivo_stderr.open("rb") as arquivo:
            dados = arquivo.read(4096)
    except OSError:
        return ""
    texto = dados.decode("utf-8", errors="replace").strip()
    return texto.splitlines()[0] if texto else ""


class GerenciadorMicrofone:
    """Controla gravação push-to-talk com pw-record e transcrição lazy com faster-whisper."""

    def __init__(
        self,
        ativo: bool = True,
        parada_automatica: bool = True,
        debug_mic: bool = False,
        modelo_whisper: str = MODELO_WHISPER,
    ) -> None:
        self._ativo = ativo
        self._disponivel = False
        self._aviso_emitido = False
        self._pw_record: str | None = None
        self._modelo: Any | None = None
        self._modelo_nome = (
            modelo_whisper if modelo_whisper in MODELOS_WHISPER_VALIDOS else MODELO_WHISPER
        )
        self._parada_automatica = parada_automatica
        self._debug_mic = debug_mic
        self._lock_modelo = threading.Lock()
        self._thread_preload: threading.Thread | None = None

    @property
    def ativo(self) -> bool:
        """Indica se o microfone foi habilitado na inicialização (sem --sem-microfone)."""
        return self._ativo

    @property
    def disponivel(self) -> bool:
        """Indica se o microfone está pronto para uso nesta sessão."""
        return self._ativo and self._disponivel

    @property
    def caminho_pw_record(self) -> str | None:
        """Caminho do binário pw-record detectado na inicialização."""
        return self._pw_record

    def transcrever_array(
        self,
        audio: Any,
        *,
        silenciar_prints: bool = True,
    ) -> ResultadoTranscricao | None:
        """Transcreve um vetor NumPy float32 (16 kHz mono) já capturado."""
        if not self.disponivel or np is None:
            return None
        amostras = np.asarray(audio, dtype=np.float32).reshape(-1)
        if len(amostras) / float(TAXA_AMOSTRAGEM) < DURACAO_MINIMA_SEGUNDOS:
            return None
        return self._transcrever_audio(
            amostras,
            initial_prompt=PROMPT_INICIAL_WHISPER,
            validar_confianca=False,
            silenciar_prints=silenciar_prints,
        )

    def transcrever_confirmacao_array(
        self,
        audio: Any,
        *,
        silenciar_prints: bool = True,
    ) -> ResultadoConfirmacaoCaptura:
        """Transcreve resposta curta sim/não a partir de vetor NumPy float32 (16 kHz mono)."""
        if not self.disponivel or np is None:
            return ResultadoConfirmacaoCaptura(origem="indisponivel")
        amostras = np.asarray(audio, dtype=np.float32).reshape(-1)
        if len(amostras) / float(TAXA_AMOSTRAGEM) < DURACAO_MINIMA_SEGUNDOS:
            return ResultadoConfirmacaoCaptura(origem="erro")
        resultado = self._transcrever_audio(
            amostras,
            initial_prompt=PROMPT_CONFIRMACAO_WHISPER,
            validar_confianca=True,
            silenciar_prints=silenciar_prints,
        )
        if resultado is None:
            return ResultadoConfirmacaoCaptura(origem="erro")
        return ResultadoConfirmacaoCaptura(origem="voz", texto=resultado.texto)

    def _desativar_com_aviso(self, mensagem: str) -> None:
        """Desativa o microfone e exibe aviso curto uma única vez."""
        self._disponivel = False
        if not self._aviso_emitido:
            self._aviso_emitido = True
            print(f"[microfone] {mensagem} Seguindo só com teclado.", flush=True)

    def iniciar(self, precarregar: bool = True) -> None:
        """Verifica dependências de gravação e opcionalmente pré-carrega o Whisper em background."""
        if not self._ativo:
            return

        if WhisperModel is None or sf is None or np is None:
            self._desativar_com_aviso(
                "faster-whisper/soundfile/numpy indisponível; rode com ~/lain/venv/bin/python ~/lain/lain.py."
            )
            return

        pw_record = shutil.which("pw-record")
        if pw_record is None:
            self._desativar_com_aviso("pw-record não encontrado no PATH.")
            return

        self._pw_record = pw_record
        self._disponivel = True
        if precarregar and self._modelo is None and self._thread_preload is None:
            self._thread_preload = threading.Thread(
                target=self._obter_modelo,
                name="lain-mic-preload",
                daemon=True,
            )
            self._thread_preload.start()

    def _obter_modelo(self) -> Any | None:
        """Carrega WhisperModel (preferindo cache local offline) e mantém em memória."""
        if self._modelo is not None:
            return self._modelo
        while not self._lock_modelo.acquire(timeout=0.1):
            pass
        try:
            if self._modelo is not None:
                return self._modelo
            os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
            try:
                self._modelo = WhisperModel(
                    self._modelo_nome,
                    device="cpu",
                    compute_type="int8",
                    local_files_only=True,
                )
                return self._modelo
            except Exception as erro_cache:
                msg = str(erro_cache).lower()
                termos_cache = (
                    "offline",
                    "not found",
                    "cache",
                    "localentry",
                    "does not exist",
                    "cannot find",
                    "local_files_only",
                )
                if not any(t in msg for t in termos_cache):
                    self._desativar_com_aviso(f"Falha ao carregar Whisper ({erro_cache}).")
                    return None
            try:
                self._modelo = WhisperModel(
                    self._modelo_nome,
                    device="cpu",
                    compute_type="int8",
                )
            except Exception as erro:
                self._desativar_com_aviso(f"Falha ao carregar Whisper ({erro}).")
                return None
            return self._modelo
        finally:
            self._lock_modelo.release()

    def _aguardar_inicio_gravacao(
        self, proc: subprocess.Popen[bytes], arquivo_wav: Path, arquivo_stderr: Path
    ) -> bool:
        """Aguarda o arquivo WAV surgir e confirma que pw-record está gravando."""
        limite = time.monotonic() + TIMEOUT_INICIO_GRAVACAO_SEGUNDOS
        while time.monotonic() < limite:
            if proc.poll() is not None:
                detalhe = _ler_stderr(arquivo_stderr) or f"código {proc.returncode}"
                self._desativar_com_aviso(f"pw-record encerrou ao iniciar ({detalhe}).")
                return False
            if arquivo_wav.is_file():
                return True
            time.sleep(0.02)

        self._desativar_com_aviso("pw-record demorou para iniciar a gravação.")
        return False

    def _aguardar_fim_gravacao(
        self,
        proc: subprocess.Popen[bytes],
        inicio_gravacao: float,
        arquivo_stderr: Path,
        arquivo_wav: Path,
        *,
        detector: DetectorFimDeFala | None,
        mensagem_gravacao: str,
        sem_fala_timeout_segundos: float = SEM_FALA_TIMEOUT_SEGUNDOS,
        evento_parar: threading.Event | None = None,
        on_nivel: Callable[[float], None] | None = None,
        usar_stdin: bool = True,
        silenciar_prints: bool = False,
    ) -> _ResultadoEsperaGravacao:
        """Aguarda fim de fala automático, Enter/teclado/evento, timeout ou queda do pw-record."""
        offset_dados: int | None = None
        posicao_leitura = 0
        intervalo_select = JANELA_MS / 1000.0 if detector is not None else 0.1
        mensagem_exibida = False

        if detector is None:
            if not silenciar_prints:
                print(mensagem_gravacao, end="", flush=True)
            mensagem_exibida = True

        while True:
            if evento_parar is not None and evento_parar.is_set():
                return _ResultadoEsperaGravacao(
                    ok=True,
                    parou_por_enter=True,
                    mensagem_exibida=mensagem_exibida,
                    motivo_debug="Enter",
                )

            if proc.poll() is not None:
                detalhe = _ler_stderr(arquivo_stderr) or f"código {proc.returncode}"
                self._desativar_com_aviso(f"pw-record interrompido ({detalhe}).")
                return _ResultadoEsperaGravacao(
                    ok=False,
                    mensagem_exibida=mensagem_exibida,
                    motivo_debug="erro",
                )

            decorrido = time.monotonic() - inicio_gravacao
            restante = DURACAO_MAXIMA_SEGUNDOS - decorrido
            if restante <= 0:
                return _ResultadoEsperaGravacao(
                    ok=True,
                    parou_por_limite=True,
                    mensagem_exibida=mensagem_exibida,
                    motivo_debug="limite",
                )

            if detector is not None:
                try:
                    tamanho_atual = arquivo_wav.stat().st_size
                except OSError:
                    tamanho_atual = 0

                if offset_dados is None and tamanho_atual >= 44:
                    try:
                        with arquivo_wav.open("rb") as f_wav:
                            cabecalho = f_wav.read(min(tamanho_atual, 1024))
                        offset_dados = _encontrar_inicio_dados_wav(cabecalho)
                        if offset_dados is not None:
                            posicao_leitura = offset_dados
                    except OSError:
                        pass

                if offset_dados is not None and tamanho_atual > posicao_leitura:
                    try:
                        with arquivo_wav.open("rb") as f_wav:
                            f_wav.seek(posicao_leitura)
                            novos_bytes = f_wav.read(tamanho_atual - posicao_leitura)
                    except OSError:
                        novos_bytes = b""
                    if novos_bytes:
                        posicao_leitura += len(novos_bytes)
                        motivo = detector.alimentar_pcm_s16(novos_bytes)
                        if on_nivel is not None:
                            try:
                                on_nivel(min(1.0, detector.ultimo_rms / 0.12))
                            except Exception:
                                pass
                        if detector.calibrado and not mensagem_exibida:
                            if not silenciar_prints:
                                print(mensagem_gravacao, end="", flush=True)
                            mensagem_exibida = True
                        if motivo == "silencio":
                            return _ResultadoEsperaGravacao(
                                ok=True,
                                mensagem_exibida=mensagem_exibida,
                                motivo_debug="silêncio",
                            )
                        if motivo == "sem_fala":
                            return _ResultadoEsperaGravacao(
                                ok=True,
                                sem_fala=True,
                                mensagem_exibida=mensagem_exibida,
                                motivo_debug="sem fala",
                            )

                if not detector.fala_detectada and decorrido >= sem_fala_timeout_segundos:
                    return _ResultadoEsperaGravacao(
                        ok=True,
                        sem_fala=True,
                        mensagem_exibida=mensagem_exibida,
                        motivo_debug="sem fala",
                    )

            espera_s = min(intervalo_select, restante)
            if not usar_stdin:
                if evento_parar is not None:
                    if evento_parar.wait(timeout=espera_s):
                        return _ResultadoEsperaGravacao(
                            ok=True,
                            parou_por_enter=True,
                            mensagem_exibida=mensagem_exibida,
                            motivo_debug="Enter",
                        )
                else:
                    time.sleep(espera_s)
                continue

            try:
                prontos, _, _ = select.select([sys.stdin], [], [], espera_s)
            except (OSError, ValueError) as erro:
                self._desativar_com_aviso(f"Falha ao aguardar teclado ({erro}).")
                return _ResultadoEsperaGravacao(
                    ok=False,
                    mensagem_exibida=mensagem_exibida,
                    motivo_debug="erro",
                )

            if prontos:
                linha = sys.stdin.readline()
                if linha == "":
                    return _ResultadoEsperaGravacao(
                        ok=True,
                        sem_fala=True,
                        mensagem_exibida=mensagem_exibida,
                        motivo_debug="sem fala",
                    )
                texto_digitado = linha.strip()
                return _ResultadoEsperaGravacao(
                    ok=True,
                    parou_por_enter=True,
                    texto_teclado=texto_digitado if texto_digitado else None,
                    mensagem_exibida=mensagem_exibida,
                    motivo_debug="Enter",
                )

    def _imprimir_debug_mic(
        self, detector: DetectorFimDeFala | None, motivo: str
    ) -> None:
        """Exibe métricas da gravação quando --debug-mic está habilitado."""
        if not self._debug_mic:
            return
        if detector is not None:
            ruido = f"{detector.ruido_fundo:.4f}" if detector.calibrado else "n/d"
            limiar = f"{detector.limiar:.4f}" if detector.calibrado else "n/d"
            pico = f"{detector.pico_rms:.4f}"
        else:
            ruido = limiar = pico = "n/d"
        print(
            f"[debug-mic] ruído={ruido} | limiar={limiar} | pico_rms={pico} | parada={motivo}",
            flush=True,
        )

    def _gravar_audio_temporario(
        self,
        *,
        parada_automatica: bool,
        mensagem_gravacao: str,
        aceitar_teclado_texto: bool = False,
        sem_fala_timeout_segundos: float = SEM_FALA_TIMEOUT_SEGUNDOS,
        evento_parar: threading.Event | None = None,
        on_nivel: Callable[[float], None] | None = None,
        usar_stdin: bool = True,
        silenciar_prints: bool = False,
    ) -> tuple[str, Any]:
        """Grava WAV temporário com pw-record e devolve (estado, payload).

        Estados: 'audio' (ndarray float32), 'vazio' (None), 'teclado' (str),
        'cancelado' (None) ou 'erro' (None).
        """
        if not self.disponivel or self._pw_record is None:
            return "erro", None

        with tempfile.TemporaryDirectory(prefix="lain_mic_") as pasta_tmp:
            arquivo_wav = Path(pasta_tmp) / "fala.wav"
            arquivo_stderr = Path(pasta_tmp) / "pw_record.stderr"
            comando = [
                self._pw_record,
                "--latency",
                "30ms",
                "--format",
                "s16",
                "--rate",
                str(TAXA_AMOSTRAGEM),
                "--channels",
                str(CANAIS),
                str(arquivo_wav),
            ]
            try:
                with arquivo_stderr.open("wb") as err_file:
                    proc = subprocess.Popen(
                        comando,
                        shell=False,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=err_file,
                    )
            except OSError as erro:
                self._desativar_com_aviso(f"Não foi possível iniciar pw-record ({erro}).")
                return "erro", None

            detector = (
                DetectorFimDeFala(sem_fala_timeout_segundos=sem_fala_timeout_segundos)
                if parada_automatica
                else None
            )
            cancelado = False
            espera = _ResultadoEsperaGravacao(ok=False)
            duracao = 0.0
            try:
                if not self._aguardar_inicio_gravacao(proc, arquivo_wav, arquivo_stderr):
                    return "erro", None
                inicio_gravacao = time.monotonic()
                espera = self._aguardar_fim_gravacao(
                    proc,
                    inicio_gravacao,
                    arquivo_stderr,
                    arquivo_wav,
                    detector=detector,
                    mensagem_gravacao=mensagem_gravacao,
                    sem_fala_timeout_segundos=sem_fala_timeout_segundos,
                    evento_parar=evento_parar,
                    on_nivel=on_nivel,
                    usar_stdin=usar_stdin,
                    silenciar_prints=silenciar_prints,
                )
                duracao = time.monotonic() - inicio_gravacao
            except KeyboardInterrupt:
                cancelado = True
            finally:
                _encerrar_gravacao(proc)

            if cancelado:
                if not silenciar_prints:
                    print()
                self._imprimir_debug_mic(detector, "cancelado")
                return "cancelado", None
            if not espera.ok:
                if espera.mensagem_exibida and not silenciar_prints:
                    print()
                self._imprimir_debug_mic(detector, espera.motivo_debug)
                return "erro", None
            if espera.mensagem_exibida and not espera.parou_por_enter and not silenciar_prints:
                print()

            self._imprimir_debug_mic(detector, espera.motivo_debug)

            if aceitar_teclado_texto and espera.texto_teclado is not None:
                return "teclado", espera.texto_teclado

            if espera.sem_fala:
                return "vazio", None

            if duracao < DURACAO_MINIMA_SEGUNDOS:
                return "vazio", None

            if not arquivo_wav.is_file() or arquivo_wav.stat().st_size == 0:
                return "vazio", None

            try:
                audio, taxa = sf.read(str(arquivo_wav), dtype="float32")
            except Exception as erro:
                self._desativar_com_aviso(f"Falha ao ler áudio gravado ({erro}).")
                return "erro", None

            if taxa != TAXA_AMOSTRAGEM:
                self._desativar_com_aviso(
                    f"Taxa de amostragem inesperada ({taxa} Hz; esperado {TAXA_AMOSTRAGEM} Hz)."
                )
                return "erro", None

            if audio.ndim > 1:
                audio = audio.mean(axis=1, dtype=np.float32)
            audio = np.ascontiguousarray(audio, dtype=np.float32)

            if audio.size == 0 or (audio.shape[0] / taxa) < DURACAO_MINIMA_SEGUNDOS:
                return "vazio", None

            return "audio", audio

    def _transcrever_audio(
        self,
        audio: Any,
        *,
        initial_prompt: str = PROMPT_INICIAL_WHISPER,
        validar_confianca: bool = False,
        silenciar_prints: bool = False,
    ) -> ResultadoTranscricao | None:
        """Transcreve array numpy com faster-whisper e filtro opcional de confiança."""
        if not silenciar_prints:
            print("[transcrevendo...]", flush=True)
        modelo = self._obter_modelo()
        if modelo is None:
            return None

        try:
            inicio_transcricao = time.perf_counter()
            segmentos, _ = modelo.transcribe(
                audio,
                language="pt",
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 300},
                beam_size=1,
                best_of=1,
                condition_on_previous_text=False,
                initial_prompt=initial_prompt,
            )
            lista_segmentos = list(segmentos)
            tempo_ms = (time.perf_counter() - inicio_transcricao) * 1000.0
        except Exception as erro:
            self._desativar_com_aviso(f"Falha ao transcrever áudio ({erro}).")
            return None

        if validar_confianca:
            if not lista_segmentos:
                return ResultadoTranscricao(texto="", tempo_transcricao_ms=tempo_ms)
            for seg in lista_segmentos:
                no_speech = getattr(seg, "no_speech_prob", 0.0)
                avg_logprob = getattr(seg, "avg_logprob", 0.0)
                if (no_speech is not None and no_speech > MAX_NO_SPEECH_PROB) or (
                    avg_logprob is not None and avg_logprob < MIN_AVG_LOGPROB
                ):
                    return ResultadoTranscricao(texto="", tempo_transcricao_ms=tempo_ms)

        texto = " ".join(
            trecho for seg in lista_segmentos if (trecho := seg.text.strip())
        ).strip()
        return ResultadoTranscricao(texto=texto, tempo_transcricao_ms=tempo_ms)

    def gravar_e_transcrever(
        self,
        *,
        evento_parar: threading.Event | None = None,
        on_nivel: Callable[[float], None] | None = None,
        usar_stdin: bool = True,
        silenciar_prints: bool = False,
    ) -> ResultadoTranscricao | None:
        """Grava áudio temporário, transcreve via array numpy e garante limpeza do WAV."""
        mensagem = (
            "[gravando... fale, eu paro quando você terminar | Enter para parar] "
            if self._parada_automatica
            else "[gravando... Enter para parar] "
        )
        estado, payload = self._gravar_audio_temporario(
            parada_automatica=self._parada_automatica,
            mensagem_gravacao=mensagem,
            evento_parar=evento_parar,
            on_nivel=on_nivel,
            usar_stdin=usar_stdin,
            silenciar_prints=silenciar_prints,
        )
        if estado == "cancelado":
            if not silenciar_prints:
                print("[gravação cancelada]")
            return None
        if estado == "erro":
            return None
        if estado == "vazio":
            return ResultadoTranscricao(texto="")
        return self._transcrever_audio(
            payload,
            initial_prompt=PROMPT_INICIAL_WHISPER,
            silenciar_prints=silenciar_prints,
        )

    def capturar_confirmacao(
        self,
        *,
        evento_parar: threading.Event | None = None,
        on_nivel: Callable[[float], None] | None = None,
        usar_stdin: bool = True,
        silenciar_prints: bool = False,
    ) -> ResultadoConfirmacaoCaptura:
        """Grava confirmação com parada automática (8 s sem fala) aceitando teclado em paralelo."""
        estado, payload = self._gravar_audio_temporario(
            parada_automatica=True,
            mensagem_gravacao="[gravando... fale, eu paro quando você terminar | Enter para parar] ",
            aceitar_teclado_texto=True,
            sem_fala_timeout_segundos=SEM_FALA_TIMEOUT_SEGUNDOS,
            evento_parar=evento_parar,
            on_nivel=on_nivel,
            usar_stdin=usar_stdin,
            silenciar_prints=silenciar_prints,
        )
        if estado == "cancelado" or (not usar_stdin and evento_parar is not None and evento_parar.is_set()):
            return ResultadoConfirmacaoCaptura(origem="cancelado")
        if estado == "erro":
            return ResultadoConfirmacaoCaptura(origem="erro")
        if estado == "teclado":
            return ResultadoConfirmacaoCaptura(origem="teclado", texto=str(payload))
        if estado == "vazio":
            return ResultadoConfirmacaoCaptura(origem="voz", texto="")

        resultado = self._transcrever_audio(
            payload,
            initial_prompt=PROMPT_CONFIRMACAO_WHISPER,
            validar_confianca=True,
            silenciar_prints=silenciar_prints,
        )
        if resultado is None:
            return ResultadoConfirmacaoCaptura(origem="erro")
        return ResultadoConfirmacaoCaptura(origem="voz", texto=resultado.texto)


def _energias_banda(amostras: Any, taxa: int = TAXA_AMOSTRAGEM) -> Any:
    """Calcula vetor de energia espectral por banda em Hz para comparação anti-eco."""
    if np is None:
        return None
    arr = np.asarray(amostras, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    arr = arr.reshape(-1)
    n_bandas = len(_BANDAS_ECO) - 1
    if arr.size < 16 or taxa <= 0:
        return np.zeros(n_bandas, dtype=np.float32)
    janela = np.hanning(arr.size).astype(np.float32)
    espectro = np.abs(np.fft.rfft(arr * janela)) ** 2
    freqs = np.fft.rfftfreq(arr.size, d=1.0 / float(taxa))
    energias = np.empty(n_bandas, dtype=np.float32)
    for idx in range(n_bandas):
        f_ini = _BANDAS_ECO[idx]
        f_fim = _BANDAS_ECO[idx + 1]
        mascara = (freqs >= f_ini) & (freqs < f_fim)
        energias[idx] = float(np.sqrt(np.sum(espectro[mascara]))) if np.any(mascara) else 0.0
    return energias


class FiltroEco:
    """Rejeita eco acústico comparando perfil espectral com saída TTS recente."""

    def __init__(
        self,
        *,
        cauda_s: float = CAUDA_ECO_SEGUNDOS,
        historico_s: float = HISTORICO_ECO_SEGUNDOS,
        limiar_residual: float = LIMIAR_RESIDUAL_ECO,
    ) -> None:
        self._cauda_s = max(0.0, float(cauda_s))
        self._historico_s = max(0.1, float(historico_s))
        self._limiar_residual = float(limiar_residual)
        self._lock = threading.Lock()
        self._historico: deque[tuple[float, Any]] = deque()
        self._falando = False
        self._ultimo_fim_fala = 0.0

    def marcar_inicio_fala(self) -> None:
        """Sinaliza início da reprodução de uma frase de saída."""
        with self._lock:
            self._falando = True

    def marcar_fim_fala(self) -> None:
        """Sinaliza fim da reprodução e inicia contagem da cauda de eco."""
        with self._lock:
            self._falando = False
            self._ultimo_fim_fala = time.monotonic()

    def em_cauda_eco(self) -> bool:
        """Indica se há reprodução ativa ou cauda acústica recente."""
        agora = time.monotonic()
        with self._lock:
            if self._falando:
                return True
            if self._ultimo_fim_fala <= 0.0:
                return False
            return (agora - self._ultimo_fim_fala) <= self._cauda_s

    def limpar(self) -> None:
        """Descarta histórico espectral e estado de fala ativa."""
        with self._lock:
            self._historico.clear()
            self._falando = False
            self._ultimo_fim_fala = 0.0

    def registrar_saida(self, samples: Any, taxa: int) -> None:
        """Registra áudio enviado ao alto-falante para detecção de eco."""
        if np is None or taxa <= 0:
            return
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        arr = arr.reshape(-1)
        if arr.size < 16:
            return

        agora = time.monotonic()
        duracao = arr.size / float(taxa)
        passo = max(16, int(taxa * 0.12))
        entradas: list[tuple[float, Any]] = []

        if arr.size <= passo * 2:
            vec = _energias_banda(arr, taxa)
            if vec is not None and float(np.linalg.norm(vec)) > 1e-6:
                entradas.append((agora, vec))
        else:
            vec_global = _energias_banda(arr, taxa)
            if vec_global is not None and float(np.linalg.norm(vec_global)) > 1e-6:
                entradas.append((agora, vec_global))
                entradas.append((agora + duracao, vec_global))
            for ini in range(0, arr.size, passo):
                fatia = arr[ini : ini + passo]
                if fatia.size < max(16, passo // 4):
                    continue
                vec = _energias_banda(fatia, taxa)
                if vec is not None and float(np.linalg.norm(vec)) > 1e-6:
                    entradas.append((agora + (ini / float(taxa)), vec))

        limite_antigo = agora - self._historico_s
        with self._lock:
            while self._historico and self._historico[0][0] < limite_antigo:
                self._historico.popleft()
            self._historico.extend(entradas)

    def e_eco(self, amostras: Any, taxa: int = TAXA_AMOSTRAGEM) -> bool:
        """Retorna True se o sinal de entrada bate espectralmente com saída TTS recente."""
        if np is None or taxa <= 0:
            return False
        arr = np.asarray(amostras, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        arr = arr.reshape(-1)
        if arr.size < 16:
            return False
        if float(np.sqrt(np.mean(arr * arr))) < 1e-4:
            return False

        vec_mic = _energias_banda(arr, taxa)
        if vec_mic is None:
            return False
        norm_mic = float(np.linalg.norm(vec_mic))
        if norm_mic <= 1e-6:
            return False

        agora = time.monotonic()
        limite_antigo = agora - self._historico_s
        limite_futuro = agora + 0.25
        with self._lock:
            while self._historico and self._historico[0][0] < limite_antigo:
                self._historico.popleft()
            candidatos = [
                vec for ts, vec in self._historico if limite_antigo <= ts <= limite_futuro
            ]
            if not candidatos:
                return False

        for vec_ref in candidatos:
            denom = float(np.dot(vec_ref, vec_ref)) + 1e-12
            coef = max(0.0, float(np.dot(vec_mic, vec_ref)) / denom)
            residuo = vec_mic - coef * vec_ref
            rel = float(np.linalg.norm(residuo)) / (norm_mic + 1e-12)
            if rel < self._limiar_residual:
                return True
        return False


class DetectorFalaContinua:
    """Segmentador contínuo de voz com calibração adaptativa, pré-rolagem e histerese."""

    def __init__(
        self,
        *,
        taxa: int = TAXA_AMOSTRAGEM,
        janela_ms: int = JANELA_MS,
        calibracao_s: float = CALIBRACAO_SEGUNDOS,
        fator_limiar: float = FATOR_LIMIAR,
        fator_limiar_fim: float = FATOR_LIMIAR_FIM,
        limiar_minimo: float = LIMIAR_MINIMO,
        fala_minima_s: float = FALA_MINIMA_SEGUNDOS,
        silencio_fim_s: float = SILENCIO_FIM_SEGUNDOS,
        duracao_maxima_s: float = DURACAO_MAXIMA_SEGUNDOS,
        preroll_janelas: int = PREROLL_JANELAS,
    ) -> None:
        self._taxa = taxa
        self._janela_ms = max(10, janela_ms)
        self._fator_limiar = float(fator_limiar)
        self._fator_limiar_fim = float(fator_limiar_fim)
        self._limiar_minimo = float(limiar_minimo)
        self._preroll_janelas = max(0, preroll_janelas)

        self._janelas_calib = max(1, round(calibracao_s * 1000.0 / self._janela_ms))
        self._janelas_fala_min = max(1, round(fala_minima_s * 1000.0 / self._janela_ms))
        self._janelas_silencio_fim = max(1, round(silencio_fim_s * 1000.0 / self._janela_ms))
        self._janelas_max = max(self._janelas_fala_min + 1, round(duracao_maxima_s * 1000.0 / self._janela_ms))

        self._calibrado = False
        self._amostras_calib: list[float] = []
        self._ruido_fundo = 0.0
        self._limiar_inicio = self._limiar_minimo
        self._limiar_fim = self._limiar_minimo * 0.7

        self._preroll: deque[Any] = deque(maxlen=self._preroll_janelas)
        self._buffer_inicio: list[Any] = []
        self._gravacao: list[Any] = []
        self._em_fala = False
        self._janelas_silencio = 0

    @property
    def calibrado(self) -> bool:
        """Indica se a calibração inicial de ruído ambiente já terminou."""
        return self._calibrado

    @property
    def em_fala(self) -> bool:
        """Indica se o detector está no meio de um enunciado ativo."""
        return self._em_fala

    @property
    def ruido_fundo(self) -> float:
        """Estimativa atual do RMS de ruído de fundo."""
        return self._ruido_fundo

    @property
    def limiar_inicio(self) -> float:
        """Limiar RMS para disparar detecção de fala."""
        return self._limiar_inicio

    def _recalcular_limiares(self) -> None:
        self._limiar_inicio = max(self._ruido_fundo * self._fator_limiar, self._limiar_minimo)
        self._limiar_fim = max(
            self._ruido_fundo * self._fator_limiar_fim,
            self._limiar_minimo * 0.7,
        )

    def resetar_fala(self) -> None:
        """Limpa apenas o enunciado em curso, preservando a calibração de ruído."""
        self._preroll.clear()
        self._buffer_inicio.clear()
        self._gravacao.clear()
        self._em_fala = False
        self._janelas_silencio = 0

    def resetar_inicio(self) -> None:
        """Descarta acúmulo parcial de início antes de confirmar fala."""
        self._buffer_inicio.clear()

    def alimentar(self, janela: bytes | Any) -> Any | None:
        """Processa uma janela de áudio e retorna float32 completo ao término da fala."""
        if np is None:
            return None
        if isinstance(janela, (bytes, bytearray, memoryview)):
            arr = np.frombuffer(janela, dtype=np.int16).astype(np.float32) / 32768.0
        else:
            arr = np.asarray(janela)
            if arr.dtype == np.int16:
                arr = arr.astype(np.float32) / 32768.0
            else:
                arr = arr.astype(np.float32, copy=False)
            arr = arr.reshape(-1)

        if arr.size == 0:
            return None

        rms = float(np.sqrt(np.mean(arr * arr)))

        if not self._calibrado:
            self._amostras_calib.append(rms)
            self._preroll.append(arr.copy())
            if len(self._amostras_calib) >= self._janelas_calib:
                self._ruido_fundo = float(np.percentile(self._amostras_calib, 25))
                self._recalcular_limiares()
                self._calibrado = True
            return None

        if not self._em_fala:
            if rms >= self._limiar_inicio:
                self._buffer_inicio.append(arr.copy())
                if len(self._buffer_inicio) >= self._janelas_fala_min:
                    self._em_fala = True
                    self._gravacao = list(self._preroll) + list(self._buffer_inicio)
                    self._preroll.clear()
                    self._buffer_inicio.clear()
                    self._janelas_silencio = 0
                return None

            if self._buffer_inicio:
                self._preroll.extend(self._buffer_inicio)
                self._buffer_inicio.clear()
            self._preroll.append(arr.copy())
            # Adapta ruído ambiente lentamente apenas em janelas tranquilas.
            self._ruido_fundo = (0.98 * self._ruido_fundo) + (0.02 * rms)
            self._recalcular_limiares()
            return None

        self._gravacao.append(arr.copy())
        if rms >= self._limiar_fim:
            self._janelas_silencio = 0
        else:
            self._janelas_silencio += 1

        if (
            self._janelas_silencio >= self._janelas_silencio_fim
            or len(self._gravacao) >= self._janelas_max
        ):
            audio = np.concatenate(self._gravacao).astype(np.float32, copy=False)
            self.resetar_fala()
            return audio
        return None


class EscutaContinua:
    """Captura contínua via pw-record --raw com detecção de fala e filtro anti-eco."""

    def __init__(
        self,
        *,
        pw_record: str,
        on_fala_completa: Callable[[Any], None],
        filtro_eco: FiltroEco | None = None,
        esta_bloqueado: Callable[[], bool] | None = None,
        on_nivel: Callable[[float], None] | None = None,
        on_estado_fala: Callable[[bool], None] | None = None,
        on_erro: Callable[[str], None] | None = None,
        popen_factory: Callable[..., Any] | None = None,
        detector: DetectorFalaContinua | None = None,
    ) -> None:
        self._pw_record = pw_record
        self._on_fala_completa = on_fala_completa
        self._filtro_eco = filtro_eco
        self._esta_bloqueado = esta_bloqueado
        self._on_nivel = on_nivel
        self._on_estado_fala = on_estado_fala
        self._on_erro = on_erro
        self._popen_factory = popen_factory or subprocess.Popen
        self._detector = detector or DetectorFalaContinua()

        self._lock = threading.Lock()
        self._evento_parar = threading.Event()
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._ativo = False

    @property
    def ativo(self) -> bool:
        """Indica se a thread de escuta contínua está em execução."""
        with self._lock:
            return self._ativo and not self._evento_parar.is_set()

    def iniciar(self) -> bool:
        """Inicia o processo pw-record em streaming contínuo e a thread leitora."""
        if np is None:
            self._notificar_erro("Dependência numpy indisponível para escuta contínua.")
            return False
        with self._lock:
            if self._ativo:
                return True
            self._evento_parar.clear()
            self._detector.resetar_fala()
            self._ativo = True
            self._thread = threading.Thread(
                target=self._loop,
                name="lain-escuta-continua",
                daemon=True,
            )
            self._thread.start()
        return True

    def parar(self) -> None:
        """Interrompe a captura contínua e encerra o subprocesso sem vazar recursos."""
        self._evento_parar.set()
        with self._lock:
            proc = self._proc
            thread = self._thread
        if proc is not None:
            _encerrar_gravacao(proc)
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        with self._lock:
            self._ativo = False
            self._proc = None
            if thread is not threading.current_thread():
                self._thread = None

    def _notificar_nivel(self, nivel: float) -> None:
        if self._on_nivel is None:
            return
        try:
            self._on_nivel(nivel)
        except Exception:
            pass

    def _notificar_estado_fala(self, falando: bool) -> None:
        if self._on_estado_fala is None:
            return
        try:
            self._on_estado_fala(falando)
        except Exception:
            pass

    def _notificar_erro(self, mensagem: str) -> None:
        if self._on_erro is None:
            return
        try:
            self._on_erro(mensagem)
        except Exception:
            pass

    def _loop(self) -> None:
        bytes_janela = max(32, int(TAXA_AMOSTRAGEM * JANELA_MS / 1000) * 2)
        cmd = [
            self._pw_record,
            "--raw",
            "--latency",
            "30ms",
            "--format",
            "s16",
            "--rate",
            str(TAXA_AMOSTRAGEM),
            "--channels",
            str(CANAIS),
            "-",
        ]
        pasta_tmp: tempfile.TemporaryDirectory[str] | None = None
        stderr_arq: Any = None
        proc: subprocess.Popen[bytes] | None = None
        em_fala_anterior = False

        try:
            pasta_tmp = tempfile.TemporaryDirectory(prefix="lain_escuta_")
            caminho_err = Path(pasta_tmp.name) / "pw_record.err"
            stderr_arq = open(caminho_err, "w", encoding="utf-8")
            proc = self._popen_factory(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=stderr_arq,
                shell=False,
                start_new_session=True,
            )
            with self._lock:
                self._proc = proc

            stdout = proc.stdout
            if stdout is None:
                self._notificar_erro("pw-record não abriu stdout para escuta contínua.")
                return

            fd = stdout.fileno()
            try:
                os.set_blocking(fd, False)
            except OSError:
                pass

            buf = bytearray()
            while not self._evento_parar.is_set():
                try:
                    prontos, _, _ = select.select([fd], [], [], 0.1)
                except (ValueError, OSError):
                    break

                if not prontos:
                    if proc.poll() is not None and not self._evento_parar.is_set():
                        self._notificar_erro("Captura contínua encerrada inesperadamente.")
                        break
                    continue

                try:
                    chunk = os.read(fd, 4096)
                except BlockingIOError:
                    continue
                except OSError:
                    break

                if not chunk:
                    if proc.poll() is not None and not self._evento_parar.is_set():
                        self._notificar_erro("Fluxo de áudio contínuo fechado.")
                    break

                buf.extend(chunk)
                while len(buf) >= bytes_janela and not self._evento_parar.is_set():
                    quadro = bytes(buf[:bytes_janela])
                    del buf[:bytes_janela]
                    amostras = np.frombuffer(quadro, dtype=np.int16).astype(np.float32) / 32768.0
                    rms = float(np.sqrt(np.mean(amostras * amostras)))

                    bloqueado = bool(self._esta_bloqueado()) if self._esta_bloqueado else False
                    cauda_eco = bool(self._filtro_eco.em_cauda_eco()) if self._filtro_eco else False
                    if bloqueado or cauda_eco:
                        if self._detector.em_fala or em_fala_anterior:
                            self._detector.resetar_fala()
                            if em_fala_anterior:
                                em_fala_anterior = False
                                self._notificar_estado_fala(False)
                        else:
                            self._detector.resetar_inicio()
                        self._notificar_nivel(0.0)
                        continue

                    if (
                        self._filtro_eco is not None
                        and self._detector.calibrado
                        and rms >= self._detector.limiar_inicio
                        and not self._detector.em_fala
                        and self._filtro_eco.e_eco(amostras, TAXA_AMOSTRAGEM)
                    ):
                        self._detector.resetar_inicio()
                        self._notificar_nivel(0.0)
                        continue

                    self._notificar_nivel(min(1.0, rms * 8.0))
                    resultado = self._detector.alimentar(amostras)

                    em_fala_atual = self._detector.em_fala
                    if em_fala_atual != em_fala_anterior:
                        em_fala_anterior = em_fala_atual
                        self._notificar_estado_fala(em_fala_atual)

                    if resultado is not None:
                        if em_fala_anterior:
                            em_fala_anterior = False
                            self._notificar_estado_fala(False)
                        if (
                            self._filtro_eco is not None
                            and self._filtro_eco.e_eco(resultado, TAXA_AMOSTRAGEM)
                        ):
                            continue
                        try:
                            self._on_fala_completa(resultado)
                        except Exception:
                            pass
        except OSError as erro:
            if not self._evento_parar.is_set():
                self._notificar_erro(f"Falha ao iniciar captura contínua: {erro}")
        finally:
            if em_fala_anterior:
                self._notificar_estado_fala(False)
            self._notificar_nivel(0.0)
            if proc is not None:
                _encerrar_gravacao(proc)
                if proc.stdout is not None:
                    try:
                        proc.stdout.close()
                    except OSError:
                        pass
            if stderr_arq is not None:
                try:
                    stderr_arq.close()
                except OSError:
                    pass
            if pasta_tmp is not None:
                try:
                    pasta_tmp.cleanup()
                except OSError:
                    pass
            with self._lock:
                self._ativo = False
                self._proc = None

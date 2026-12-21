"""Entrada por microfone push-to-talk usando pw-record, soundfile e faster-whisper."""

from dataclasses import dataclass
from pathlib import Path
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any

try:
    from faster_whisper import WhisperModel
    import numpy as np
    import soundfile as sf
except ImportError:
    WhisperModel = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]
    sf = None  # type: ignore[assignment]

MODELO_WHISPER = "small"
TAXA_AMOSTRAGEM = 16000
CANAIS = 1
DURACAO_MINIMA_SEGUNDOS = 0.5
DURACAO_MAXIMA_SEGUNDOS = 30.0
TIMEOUT_INICIO_GRAVACAO_SEGUNDOS = 5.0
PROMPT_INICIAL_WHISPER = "Conversa em português do Brasil."


@dataclass(frozen=True)
class ResultadoTranscricao:
    """Resultado de uma captura de voz (texto vazio indica nada ouvido)."""

    texto: str
    tempo_transcricao_ms: float | None = None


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


def _ler_stderr(proc: subprocess.Popen[bytes]) -> str:
    """Extrai a primeira linha de stderr do processo, se disponível."""
    if proc.stderr is None:
        return ""
    try:
        texto = proc.stderr.read().decode("utf-8", errors="replace").strip()
    except OSError:
        return ""
    return texto.splitlines()[0] if texto else ""


class GerenciadorMicrofone:
    """Controla gravação push-to-talk com pw-record e transcrição lazy com faster-whisper."""

    def __init__(self, ativo: bool = True) -> None:
        self._ativo = ativo
        self._disponivel = False
        self._aviso_emitido = False
        self._pw_record: str | None = None
        self._modelo: Any | None = None

    @property
    def ativo(self) -> bool:
        """Indica se o microfone foi habilitado na inicialização (sem --sem-microfone)."""
        return self._ativo

    @property
    def disponivel(self) -> bool:
        """Indica se o microfone está pronto para uso nesta sessão."""
        return self._ativo and self._disponivel

    def _desativar_com_aviso(self, mensagem: str) -> None:
        """Desativa o microfone e exibe aviso curto uma única vez."""
        self._disponivel = False
        if not self._aviso_emitido:
            self._aviso_emitido = True
            print(f"[microfone] {mensagem} Seguindo só com teclado.", flush=True)

    def iniciar(self) -> None:
        """Verifica dependências de gravação e transcrição sem carregar o modelo ainda."""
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

    def _obter_modelo(self) -> Any | None:
        """Carrega WhisperModel sob demanda na primeira utilização e mantém em memória."""
        if self._modelo is not None:
            return self._modelo
        try:
            self._modelo = WhisperModel(
                MODELO_WHISPER,
                device="cpu",
                compute_type="int8",
            )
        except Exception as erro:
            self._desativar_com_aviso(f"Falha ao carregar Whisper ({erro}).")
            return None
        return self._modelo

    def _aguardar_inicio_gravacao(
        self, proc: subprocess.Popen[bytes], arquivo_wav: Path
    ) -> bool:
        """Aguarda o arquivo WAV surgir e confirma que pw-record está gravando."""
        limite = time.monotonic() + TIMEOUT_INICIO_GRAVACAO_SEGUNDOS
        while time.monotonic() < limite:
            if proc.poll() is not None:
                detalhe = _ler_stderr(proc) or f"código {proc.returncode}"
                self._desativar_com_aviso(f"pw-record encerrou ao iniciar ({detalhe}).")
                return False
            if arquivo_wav.is_file():
                return True
            time.sleep(0.02)

        self._desativar_com_aviso("pw-record demorou para iniciar a gravação.")
        return False

    def _aguardar_fim_gravacao(
        self, proc: subprocess.Popen[bytes], inicio_gravacao: float
    ) -> tuple[bool, bool]:
        """Aguarda Enter do usuário, limite de 30 s ou queda do pw-record.

        Retorna (gravacao_ok, parou_por_limite).
        """
        while True:
            if proc.poll() is not None:
                detalhe = _ler_stderr(proc) or f"código {proc.returncode}"
                self._desativar_com_aviso(f"pw-record interrompido ({detalhe}).")
                return False, False

            restante = DURACAO_MAXIMA_SEGUNDOS - (time.monotonic() - inicio_gravacao)
            if restante <= 0:
                return True, True

            try:
                prontos, _, _ = select.select([sys.stdin], [], [], min(0.1, restante))
            except (OSError, ValueError) as erro:
                self._desativar_com_aviso(f"Falha ao aguardar teclado ({erro}).")
                return False, False

            if prontos:
                sys.stdin.readline()
                return True, False

    def gravar_e_transcrever(self) -> ResultadoTranscricao | None:
        """Grava áudio temporário, transcreve via array numpy e garante limpeza do WAV.

        Retorna:
            - ResultadoTranscricao(texto=...) em captura normal (texto vazio = nada ouvido);
            - None em cancelamento (Ctrl+C) ou falha do microfone/transcrição.
        """
        if not self.disponivel or self._pw_record is None:
            return None

        with tempfile.TemporaryDirectory(prefix="lain_mic_") as pasta_tmp:
            arquivo_wav = Path(pasta_tmp) / "fala.wav"
            comando = [
                self._pw_record,
                "--rate",
                str(TAXA_AMOSTRAGEM),
                "--channels",
                str(CANAIS),
                str(arquivo_wav),
            ]
            try:
                proc = subprocess.Popen(
                    comando,
                    shell=False,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
            except OSError as erro:
                self._desativar_com_aviso(f"Não foi possível iniciar pw-record ({erro}).")
                return None

            cancelado = False
            gravacao_ok = False
            parou_por_limite = False
            duracao = 0.0
            try:
                if not self._aguardar_inicio_gravacao(proc, arquivo_wav):
                    return None
                inicio_gravacao = time.monotonic()
                print("[gravando... Enter para parar] ", end="", flush=True)
                gravacao_ok, parou_por_limite = self._aguardar_fim_gravacao(
                    proc, inicio_gravacao
                )
                duracao = time.monotonic() - inicio_gravacao
            except KeyboardInterrupt:
                cancelado = True
            finally:
                _encerrar_gravacao(proc)
                if proc.stderr is not None:
                    try:
                        proc.stderr.close()
                    except OSError:
                        pass

            if cancelado:
                print("\n[gravação cancelada]")
                return None
            if not gravacao_ok:
                print()
                return None
            if parou_por_limite:
                print()

            if duracao < DURACAO_MINIMA_SEGUNDOS:
                return ResultadoTranscricao(texto="")

            if not arquivo_wav.is_file() or arquivo_wav.stat().st_size == 0:
                return ResultadoTranscricao(texto="")

            try:
                audio, taxa = sf.read(str(arquivo_wav), dtype="float32")
            except Exception as erro:
                self._desativar_com_aviso(f"Falha ao ler áudio gravado ({erro}).")
                return None

            if taxa != TAXA_AMOSTRAGEM:
                self._desativar_com_aviso(
                    f"Taxa de amostragem inesperada ({taxa} Hz; esperado {TAXA_AMOSTRAGEM} Hz)."
                )
                return None

            if audio.ndim > 1:
                audio = audio.mean(axis=1, dtype=np.float32)
            audio = np.ascontiguousarray(audio, dtype=np.float32)

            if audio.size == 0 or (audio.shape[0] / taxa) < DURACAO_MINIMA_SEGUNDOS:
                return ResultadoTranscricao(texto="")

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
                    beam_size=1,
                    initial_prompt=PROMPT_INICIAL_WHISPER,
                )
                texto = " ".join(
                    trecho for seg in segmentos if (trecho := seg.text.strip())
                ).strip()
                tempo_ms = (time.perf_counter() - inicio_transcricao) * 1000.0
            except Exception as erro:
                self._desativar_com_aviso(f"Falha ao transcrever áudio ({erro}).")
                return None

            return ResultadoTranscricao(texto=texto, tempo_transcricao_ms=tempo_ms)

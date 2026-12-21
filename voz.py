"""Síntese de voz local da Lain usando Kokoro (kokoro-onnx), sox e pw-play/paplay."""

from collections import deque
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
from typing import Any

try:
    from kokoro_onnx import Kokoro
    import soundfile as sf
except ImportError as _erro_import:
    Kokoro = None  # type: ignore[assignment]
    sf = None  # type: ignore[assignment]
    _ERRO_IMPORT_DEPS: str | None = str(_erro_import)
else:
    _ERRO_IMPORT_DEPS = None

PASTA_VOZ = Path.home() / "lain" / "voz"
MODELO_KOKORO = "kokoro-v1.0.onnx"
VOZES_KOKORO = "voices-v1.0.bin"

VOZ_KOKORO = "pf_dora"
IDIOMA_KOKORO = "pt-br"
VELOCIDADE = 1.0

# Efeitos opcionais via sox (0 desativa a etapa correspondente)
EFEITOS_ATIVOS = True
EFEITO_PITCH_CENTS = 0
EFEITO_LOFI_TAXA_HZ = 0
EFEITO_REVERB_REVERBERANCIA = 20
EFEITO_REVERB_DAMPING = 50
EFEITO_REVERB_SALA = 40
EFEITO_GANHO_DB = -1

REPRODUTORES_AUDIO: tuple[str, ...] = ("pw-play", "paplay")


def _encontrar_reprodutor() -> str | None:
    """Retorna o primeiro reprodutor suportado disponível no PATH."""
    for comando in REPRODUTORES_AUDIO:
        caminho = shutil.which(comando)
        if caminho:
            return caminho
    return None


def _montar_efeitos_sox() -> list[str]:
    """Monta a cadeia de argumentos de efeitos do sox, pulando etapas em zero."""
    if not EFEITOS_ATIVOS:
        return []

    efeitos: list[str] = []
    if EFEITO_PITCH_CENTS != 0:
        efeitos.extend(["pitch", str(EFEITO_PITCH_CENTS)])
    if EFEITO_LOFI_TAXA_HZ > 0:
        efeitos.extend(["rate", str(EFEITO_LOFI_TAXA_HZ)])
    if EFEITO_REVERB_REVERBERANCIA > 0:
        efeitos.extend(
            [
                "reverb",
                str(EFEITO_REVERB_REVERBERANCIA),
                str(EFEITO_REVERB_DAMPING),
                str(EFEITO_REVERB_SALA),
            ]
        )
    if EFEITO_GANHO_DB != 0:
        efeitos.extend(["gain", str(EFEITO_GANHO_DB)])
    return efeitos


class GerenciadorVoz:
    """Controla carregamento único do Kokoro e reprodução de falas em segundo plano."""

    def __init__(self, ativo: bool = True) -> None:
        self._ativo = ativo
        self._mudo = False
        self._encerrado = False
        self._indisponivel = not ativo
        self._aviso_emitido = False
        self._sox_desativado = False
        self._carregamento_concluido = not ativo
        self._sintetizando = False
        self._tocando = False

        self._modelo: Any | None = None
        self._reprodutor: str | None = None
        self._sox: str | None = None

        self._geracao = 0
        self._fila_texto: deque[tuple[int, str]] = deque()
        self._fila_audio: deque[tuple[int, tempfile.TemporaryDirectory[str], Path]] = deque()
        self._proc_sintese: subprocess.Popen[bytes] | None = None
        self._proc_play: subprocess.Popen[bytes] | None = None

        self._lock = threading.Lock()
        self._condicao = threading.Condition(self._lock)
        self._thread_sintese: threading.Thread | None = None
        self._thread_play: threading.Thread | None = None

    @property
    def ativo(self) -> bool:
        """Indica se a voz foi habilitada na inicialização (sem --sem-voz)."""
        return self._ativo

    def _avisar_uma_vez(self, mensagem: str) -> None:
        """Exibe apenas um aviso por execução em caso de falha de voz."""
        with self._lock:
            if self._aviso_emitido:
                return
            self._aviso_emitido = True
        print(f"[voz] {mensagem}", flush=True)

    def iniciar(self) -> None:
        """Valida ambiente e inicia o carregamento do Kokoro em segundo plano."""
        if not self._ativo:
            return

        if Kokoro is None or sf is None:
            self._indisponivel = True
            self._carregamento_concluido = True
            self._avisar_uma_vez(
                "kokoro_onnx/soundfile indisponível; rode com ~/lain/venv/bin/python ~/lain/lain.py. Seguindo em texto."
            )
            return

        reprodutor = _encontrar_reprodutor()
        if reprodutor is None:
            self._indisponivel = True
            self._carregamento_concluido = True
            self._avisar_uma_vez(
                "Nenhum reprodutor encontrado (pw-play ou paplay). Seguindo em texto."
            )
            return

        caminho_modelo = PASTA_VOZ / MODELO_KOKORO
        caminho_vozes = PASTA_VOZ / VOZES_KOKORO
        if not caminho_modelo.is_file() or not caminho_vozes.is_file():
            self._indisponivel = True
            self._carregamento_concluido = True
            self._avisar_uma_vez(
                f"Arquivos do Kokoro não encontrados em {PASTA_VOZ}. Seguindo em texto."
            )
            return

        self._reprodutor = reprodutor
        self._sox = shutil.which("sox")
        self._thread_sintese = threading.Thread(
            target=self._loop_sintese,
            name="lain-voz-sintese",
            daemon=True,
        )
        self._thread_play = threading.Thread(
            target=self._loop_reproducao,
            name="lain-voz-play",
            daemon=True,
        )
        self._thread_sintese.start()
        self._thread_play.start()

    def falar_frase(self, texto: str) -> None:
        """Enfileira uma frase para síntese e reprodução em ordem, sem interromper a atual."""
        texto_limpo = texto.strip()
        if not texto_limpo:
            return

        with self._condicao:
            if not self._ativo or self._mudo or self._encerrado or self._indisponivel:
                return
            self._fila_texto.append((self._geracao, texto_limpo))
            self._condicao.notify_all()

    def falar(self, texto: str) -> None:
        """Interrompe a fala anterior, limpa a fila e inicia nova fala em segundo plano."""
        texto_limpo = texto.strip()
        if not texto_limpo:
            return

        with self._condicao:
            if not self._ativo or self._mudo or self._encerrado or self._indisponivel:
                return
            self._geracao += 1
            dirs_descartados = self._limpar_filas_bloqueado()
            self._interromper_processos_bloqueado()
            self._fila_texto.append((self._geracao, texto_limpo))
            self._condicao.notify_all()

        self._limpar_diretorios(dirs_descartados)

    def parar(self) -> None:
        """Interrompe a fala atual e descarta todas as frases pendentes na fila."""
        with self._condicao:
            self._geracao += 1
            dirs_descartados = self._limpar_filas_bloqueado()
            self._interromper_processos_bloqueado()
            self._condicao.notify_all()

        self._limpar_diretorios(dirs_descartados)

    def alternar_mudo(self) -> bool:
        """Alterna modo mudo; ao silenciar, limpa a fila e interrompe a fala atual."""
        dirs_descartados: list[tempfile.TemporaryDirectory[str]] = []
        with self._condicao:
            self._mudo = not self._mudo
            if self._mudo:
                self._geracao += 1
                dirs_descartados = self._limpar_filas_bloqueado()
                self._interromper_processos_bloqueado()
                self._condicao.notify_all()
            mudo = self._mudo
        self._limpar_diretorios(dirs_descartados)
        return mudo

    def aguardar(self) -> None:
        """Aguarda síntese e reprodução de todas as frases enfileiradas (modo --once)."""
        with self._condicao:
            while (
                not self._encerrado
                and not self._indisponivel
                and (
                    not self._carregamento_concluido
                    or bool(self._fila_texto)
                    or bool(self._fila_audio)
                    or self._sintetizando
                    or self._tocando
                )
            ):
                self._condicao.wait(timeout=0.2)

    def encerrar(self) -> None:
        """Interrompe processos ativos e aguarda limpeza de temporários."""
        with self._condicao:
            self._encerrado = True
            self._geracao += 1
            dirs_descartados = self._limpar_filas_bloqueado()
            procs = self._interromper_processos_bloqueado()
            deve_aguardar_sintese = self._sintetizando
            deve_aguardar_play = self._tocando
            thread_sintese = self._thread_sintese
            thread_play = self._thread_play
            self._condicao.notify_all()

        self._limpar_diretorios(dirs_descartados)

        for proc in procs:
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                proc.kill()

        if deve_aguardar_play and thread_play is not None and thread_play.is_alive():
            thread_play.join(timeout=1.0)
        if deve_aguardar_sintese and thread_sintese is not None and thread_sintese.is_alive():
            thread_sintese.join(timeout=1.0)

    def _limpar_filas_bloqueado(self) -> list[tempfile.TemporaryDirectory[str]]:
        """Limpa filas de texto e áudio (chamado com self._lock adquirido)."""
        self._fila_texto.clear()
        dirs_descartados = [pasta_tmp for _, pasta_tmp, _ in self._fila_audio]
        self._fila_audio.clear()
        return dirs_descartados

    @staticmethod
    def _limpar_diretorios(diretorios: list[tempfile.TemporaryDirectory[str]]) -> None:
        """Remove diretórios temporários descartados fora do lock."""
        for pasta_tmp in diretorios:
            try:
                pasta_tmp.cleanup()
            except OSError:
                pass

    def _interromper_processos_bloqueado(self) -> list[subprocess.Popen[bytes]]:
        """Envia SIGTERM aos subprocessos ativos de sox/reprodução (com self._lock)."""
        ativos: list[subprocess.Popen[bytes]] = []
        for proc in (self._proc_sintese, self._proc_play):
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
                ativos.append(proc)
        return ativos

    def _deve_interromper_bloqueado(self, geracao: int) -> bool:
        """Verifica se a fala da geração informada foi substituída, mutada ou encerrada."""
        return self._encerrado or self._mudo or geracao != self._geracao

    def _executar_subprocesso(
        self, comando: list[str], geracao: int, atributo_proc: str
    ) -> tuple[bool, str]:
        """Executa comando com shell=False, respeitando interrupção imediata."""
        with self._lock:
            if self._deve_interromper_bloqueado(geracao):
                return False, ""
            try:
                proc = subprocess.Popen(
                    comando,
                    shell=False,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
            except OSError as erro:
                return False, str(erro)
            setattr(self, atributo_proc, proc)

        try:
            _, stderr_bytes = proc.communicate()
        finally:
            with self._lock:
                if getattr(self, atributo_proc) is proc:
                    setattr(self, atributo_proc, None)

        with self._lock:
            if self._deve_interromper_bloqueado(geracao):
                return False, ""

        if proc.returncode != 0:
            detalhe = stderr_bytes.decode("utf-8", errors="replace").strip()
            primeira_linha = detalhe.splitlines()[0] if detalhe else f"código {proc.returncode}"
            return False, primeira_linha
        return True, ""

    def _loop_sintese(self) -> None:
        """Carrega o Kokoro uma vez e sintetiza frases da fila em paralelo à reprodução."""
        try:
            modelo = Kokoro(str(PASTA_VOZ / MODELO_KOKORO), str(PASTA_VOZ / VOZES_KOKORO))
        except Exception as erro:
            with self._condicao:
                self._indisponivel = True
                self._carregamento_concluido = True
                dirs_descartados = self._limpar_filas_bloqueado()
                self._condicao.notify_all()
            self._limpar_diretorios(dirs_descartados)
            self._avisar_uma_vez(f"Falha ao carregar Kokoro ({erro}). Seguindo em texto.")
            return

        with self._condicao:
            self._modelo = modelo
            self._carregamento_concluido = True
            self._condicao.notify_all()

        while True:
            with self._condicao:
                while not self._encerrado and not self._fila_texto:
                    self._condicao.wait()
                if self._encerrado:
                    return
                geracao, texto = self._fila_texto.popleft()
                if self._deve_interromper_bloqueado(geracao):
                    continue
                self._sintetizando = True

            try:
                self._sintetizar_para_fila(texto, geracao)
            finally:
                with self._condicao:
                    self._sintetizando = False
                    self._condicao.notify_all()

    def _sintetizar_para_fila(self, texto: str, geracao: int) -> None:
        """Sintetiza a frase com Kokoro, aplica sox (se ativo) e envia o WAV à fila de áudio."""
        assert self._modelo is not None
        try:
            samples, taxa = self._modelo.create(
                texto,
                voice=VOZ_KOKORO,
                speed=VELOCIDADE,
                lang=IDIOMA_KOKORO,
            )
        except Exception as erro:
            self._avisar_uma_vez(f"Falha ao sintetizar voz ({erro}). Seguindo em texto.")
            return

        if len(samples) == 0:
            return

        with self._lock:
            if self._deve_interromper_bloqueado(geracao):
                return

        pasta_tmp = tempfile.TemporaryDirectory(prefix="lain_voz_")
        entregue_para_fila = False
        try:
            wav_bruto = Path(pasta_tmp.name) / "fala_bruta.wav"
            try:
                sf.write(str(wav_bruto), samples, taxa)
            except Exception as erro:
                self._avisar_uma_vez(f"Falha ao gravar áudio temporário ({erro}).")
                return

            wav_final = wav_bruto
            efeitos = _montar_efeitos_sox()
            if efeitos and not self._sox_desativado:
                if self._sox is None:
                    self._sox_desativado = True
                    self._avisar_uma_vez("sox não encontrado; reproduzindo voz sem efeitos.")
                else:
                    wav_efeito = Path(pasta_tmp.name) / "fala_efeito.wav"
                    ok, erro_sox = self._executar_subprocesso(
                        [self._sox, str(wav_bruto), str(wav_efeito), *efeitos],
                        geracao,
                        "_proc_sintese",
                    )
                    if ok and wav_efeito.is_file():
                        wav_final = wav_efeito
                    elif erro_sox:
                        self._sox_desativado = True
                        self._avisar_uma_vez(
                            f"sox falhou ({erro_sox}); reproduzindo voz sem efeitos."
                        )

            with self._condicao:
                if self._deve_interromper_bloqueado(geracao):
                    return
                self._fila_audio.append((geracao, pasta_tmp, wav_final))
                entregue_para_fila = True
                self._condicao.notify_all()
        finally:
            if not entregue_para_fila:
                try:
                    pasta_tmp.cleanup()
                except OSError:
                    pass

    def _loop_reproducao(self) -> None:
        """Reproduz os WAVs prontos em ordem e garante limpeza dos diretórios temporários."""
        while True:
            with self._condicao:
                while not self._encerrado and not self._indisponivel and not self._fila_audio:
                    self._condicao.wait()
                if self._encerrado or (self._indisponivel and not self._fila_audio):
                    return
                geracao, pasta_tmp, wav_final = self._fila_audio.popleft()
                self._tocando = True

            try:
                with self._lock:
                    if self._deve_interromper_bloqueado(geracao):
                        continue

                assert self._reprodutor is not None
                ok, erro_play = self._executar_subprocesso(
                    [self._reprodutor, str(wav_final)],
                    geracao,
                    "_proc_play",
                )
                if not ok and erro_play:
                    self._avisar_uma_vez(
                        f"Falha ao reproduzir áudio com {Path(self._reprodutor).name} ({erro_play})."
                    )
            finally:
                try:
                    pasta_tmp.cleanup()
                except OSError:
                    pass
                with self._condicao:
                    self._tocando = False
                    self._condicao.notify_all()

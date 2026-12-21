"""Ponto de entrada CLI do assistente local da Lain (Etapa 9: banco de exemplos com busca TF-IDF).

Execute com ~/lain/venv/bin/python ~/lain/lain.py para habilitar voz via Kokoro.
"""

import argparse
import readline  # noqa: F401 - habilita edição de linha e setas no input() no Linux
import sys
import time

from acoes import detectar_acao, formatar_acao
from executor import (
    ErroExecucaoAcao,
    ErroValidacaoAcao,
    executar_plano,
    formatar_comando,
    preparar_acao,
    registrar_log,
)
from exemplos import ExemploEscolhido
from llm import ErroOllama, MODELO, enviar_mensagem
from memoria import ErroValidacaoMemoria, GerenciadorMemoria, MAX_FATOS
from microfone import GerenciadorMicrofone
from visual import VisualWired
from voz import GerenciadorVoz

MENSAGEM_SAIDA = "Até logo... a Wired continua aqui."
RESPOSTAS_CONFIRMACAO: frozenset[str] = frozenset({"s", "sim"})


def _pedir_confirmacao(comando_formatado: str, visual: VisualWired) -> bool:
    """Pede confirmação explícita antes de executar um comando."""
    try:
        prompt = visual.prompt_sistema(f"Executar: {comando_formatado}? [s/n] ")
        resposta = input(prompt).strip().lower()
    except (KeyboardInterrupt, EOFError):
        print()
        return False
    return resposta in RESPOSTAS_CONFIRMACAO


def _confirmar_apagar_memoria(visual: VisualWired) -> bool:
    """Pede confirmação explícita antes de apagar todo o banco de memória."""
    try:
        prompt = visual.prompt_sistema("Apagar todo o histórico e fatos da memória? [s/n] ")
        resposta = input(prompt).strip().lower()
    except (KeyboardInterrupt, EOFError):
        print()
        return False
    return resposta in RESPOSTAS_CONFIRMACAO


def _processar_acao_se_detectada(
    texto_usuario: str, modelo: str, visual: VisualWired
) -> None:
    """Detecta, valida, confirma, registra no log e executa eventual ação."""
    resultado = detectar_acao(texto_usuario, modelo=modelo)
    if resultado.acao == "nenhuma":
        return

    print(visual.texto_sistema(formatar_acao(resultado)))

    try:
        plano = preparar_acao(resultado)
    except ErroValidacaoAcao as erro:
        print(visual.texto_sistema(f"[ação recusada] {erro}"))
        registrar_log(resultado.acao, resultado.arg, "cancelada")
        return

    if not _pedir_confirmacao(formatar_comando(plano.comando), visual):
        print(visual.texto_sistema("[ação cancelada]"))
        registrar_log(plano.acao, plano.arg, "cancelada")
        return

    registrar_log(plano.acao, plano.arg, "confirmada")
    try:
        executar_plano(plano)
    except ErroExecucaoAcao as erro:
        print(visual.texto_erro(f"[erro] {erro}"))
        return
    print(visual.texto_sistema(f"[ação executada] {plano.acao}"))


def _obter_resposta_em_stream(
    historico: list[dict[str, str]],
    texto_usuario: str,
    modelo: str,
    fatos: list[str],
    voz: GerenciadorVoz,
    visual: VisualWired,
    mostrar_tempos: bool,
    usar_exemplos_fixos: bool = False,
    debug_exemplos: bool = False,
    tempo_transcricao_ms: float | None = None,
) -> str:
    """Lê a resposta em stream, imprime trechos ao vivo e enfileira frases na voz."""
    eh_tty = sys.stdout.isatty()
    inicio = time.perf_counter()
    primeiro_trecho_ms: float | None = None
    primeira_frase_ms: float | None = None
    cabecalho_impresso = False
    exemplos_escolhidos: list[ExemploEscolhido] = []

    if eh_tty:
        print(visual.texto_sistema("..."), end="", flush=True)

    def _on_trecho(trecho: str) -> None:
        nonlocal primeiro_trecho_ms, cabecalho_impresso
        if not cabecalho_impresso:
            primeiro_trecho_ms = (time.perf_counter() - inicio) * 1000.0
            if eh_tty:
                print("\r\033[K", end="", flush=True)
            visual.iniciar_resposta_lain()
            cabecalho_impresso = True
        visual.escrever_trecho_lain(trecho)

    def _on_frase(frase: str) -> None:
        nonlocal primeira_frase_ms
        if primeira_frase_ms is None:
            primeira_frase_ms = (time.perf_counter() - inicio) * 1000.0
        voz.falar_frase(frase)

    def _on_exemplos(itens: list[ExemploEscolhido]) -> None:
        nonlocal exemplos_escolhidos
        exemplos_escolhidos = itens

    try:
        resposta = enviar_mensagem(
            historico,
            texto_usuario,
            modelo=modelo,
            fatos=fatos,
            on_trecho=_on_trecho,
            on_frase=_on_frase,
            usar_exemplos_fixos=usar_exemplos_fixos,
            on_exemplos=_on_exemplos if debug_exemplos else None,
        )
    except ErroOllama:
        voz.parar()
        if cabecalho_impresso:
            visual.finalizar_resposta_lain()
        elif eh_tty:
            print("\r\033[K", end="", flush=True)
        raise

    if cabecalho_impresso:
        visual.finalizar_resposta_lain()
    else:
        if eh_tty:
            print("\r\033[K", end="", flush=True)
        print(visual.texto_lain(f"Lain > {resposta}"), flush=True)

    if mostrar_tempos:
        t_trecho = f"{primeiro_trecho_ms:.0f} ms" if primeiro_trecho_ms is not None else "n/d"
        t_frase = f"{primeira_frase_ms:.0f} ms" if primeira_frase_ms is not None else "n/d"
        if tempo_transcricao_ms is not None:
            print(
                visual.texto_sistema(
                    f"[tempos] transcrição: {tempo_transcricao_ms:.0f} ms | "
                    f"primeiro trecho: {t_trecho} | primeira frase: {t_frase}"
                )
            )
        else:
            print(
                visual.texto_sistema(
                    f"[tempos] primeiro trecho: {t_trecho} | primeira frase: {t_frase}"
                )
            )

    if debug_exemplos and exemplos_escolhidos:
        print(visual.texto_sistema(f"[exemplos] escolhidos ({len(exemplos_escolhidos)}):"))
        for item in exemplos_escolhidos:
            if item.origem == "fixo":
                etiqueta = "fixo"
            elif item.origem == "nucleo":
                etiqueta = "núcleo"
            elif item.origem == "sorteado":
                etiqueta = f"{item.pontuacao:.2f}, sorteado"
            else:
                etiqueta = f"{item.pontuacao:.2f}"
            print(visual.texto_sistema(f"  ({etiqueta}) [{item.categoria}] {item.pergunta}"))

    return resposta


def executar_chat(
    modelo: str,
    voz: GerenciadorVoz,
    memoria: GerenciadorMemoria,
    microfone: GerenciadorMicrofone,
    visual: VisualWired,
    mostrar_tempos: bool = False,
    usar_exemplos_fixos: bool = False,
    debug_exemplos: bool = False,
) -> int:
    """Executa o loop interativo de conversa no terminal."""
    try:
        visual.exibir_intro()
    except KeyboardInterrupt:
        visual.exibir_saida(MENSAGEM_SAIDA, quebra_antes=True)
        return 0

    print(
        visual.texto_sistema(
            f"[ WIRED // LAIN — Etapa 9: Exemplos + Wired + Voz + Microfone + Memória + Ações (CPU | {modelo}) ]"
        )
    )
    atalho_voz = "Enter vazio = falar | " if microfone.ativo else ""
    print(
        visual.texto_sistema(
            f"Comandos: {atalho_voz}/lembrar TEXTO | /memorias | /esquecer N | /apagar_memoria | "
            "/mudo | /limpar | /sair"
        )
    )
    voz.iniciar()
    memoria.iniciar()
    microfone.iniciar()

    historico = memoria.carregar_ultimas_mensagens()
    if historico:
        print(visual.texto_sistema(f"[memória] {len(historico)} mensagens recentes recarregadas."))

    try:
        while True:
            try:
                entrada = input(visual.prompt_usuario()).strip()
            except (KeyboardInterrupt, EOFError):
                visual.exibir_saida(MENSAGEM_SAIDA, quebra_antes=True)
                return 0

            tempo_transcricao_ms: float | None = None
            if not entrada:
                if not microfone.disponivel:
                    continue
                voz.parar()
                resultado_voz = microfone.gravar_e_transcrever()
                if resultado_voz is None:
                    continue
                if not resultado_voz.texto:
                    print(visual.texto_sistema("[não ouvi nada]"))
                    continue
                entrada = resultado_voz.texto
                tempo_transcricao_ms = resultado_voz.tempo_transcricao_ms
                print(visual.texto_usuario(f"Você (voz) > {entrada}"))
            else:
                partes = entrada.split(maxsplit=1)
                comando = partes[0].lower()
                argumento = partes[1].strip() if len(partes) > 1 else ""
                if comando == "/sair":
                    visual.exibir_saida(MENSAGEM_SAIDA)
                    return 0

                if comando == "/mudo":
                    if not voz.ativo:
                        print(visual.texto_sistema("[voz] Voz desativada por --sem-voz."))
                    else:
                        mudo = voz.alternar_mudo()
                        if mudo:
                            print(
                                visual.texto_sistema(
                                    "[voz] Voz silenciada. Use /mudo para reativar."
                                )
                            )
                        else:
                            print(visual.texto_sistema("[voz] Voz reativada."))
                    continue

                if comando == "/limpar":
                    historico.clear()
                    print(
                        visual.texto_sistema(
                            "[memória] Histórico da sessão limpo (banco preservado)."
                        )
                    )
                    continue

                if comando == "/lembrar":
                    if not memoria.disponivel:
                        print(visual.texto_sistema("[memória] Memória indisponível nesta sessão."))
                        continue
                    try:
                        fato = memoria.adicionar_fato(argumento)
                    except ErroValidacaoMemoria as erro:
                        print(visual.texto_sistema(f"[memória] {erro}"))
                        continue
                    if fato is not None:
                        print(visual.texto_sistema(f"[memória] Fato salvo: {fato.texto}"))
                    continue

                if comando == "/memorias":
                    if not memoria.disponivel:
                        print(visual.texto_sistema("[memória] Memória indisponível nesta sessão."))
                        continue
                    fatos = memoria.listar_fatos()
                    if not fatos:
                        if memoria.disponivel:
                            print(
                                visual.texto_sistema(
                                    "[memória] Nenhum fato salvo. Use /lembrar TEXTO para adicionar."
                                )
                            )
                        continue
                    print(visual.texto_sistema(f"[memória] Fatos salvos ({len(fatos)}/{MAX_FATOS}):"))
                    for indice, fato in enumerate(fatos, start=1):
                        print(visual.texto_sistema(f"  {indice}. {fato.texto}"))
                    continue

                if comando == "/esquecer":
                    if not memoria.disponivel:
                        print(visual.texto_sistema("[memória] Memória indisponível nesta sessão."))
                        continue
                    if not argumento or not argumento.isascii() or not argumento.isdigit():
                        print(
                            visual.texto_sistema(
                                "[memória] Uso: /esquecer <número>. Use /memorias para ver os números."
                            )
                        )
                        continue
                    try:
                        removido = memoria.remover_fato(int(argumento))
                    except ErroValidacaoMemoria as erro:
                        print(visual.texto_sistema(f"[memória] {erro}"))
                        continue
                    if removido is not None:
                        print(visual.texto_sistema(f"[memória] Fato removido: {removido.texto}"))
                    continue

                if comando == "/apagar_memoria":
                    if not memoria.disponivel:
                        print(visual.texto_sistema("[memória] Memória indisponível nesta sessão."))
                        continue
                    if not _confirmar_apagar_memoria(visual):
                        print(visual.texto_sistema("[memória] Operação cancelada."))
                        continue
                    if memoria.apagar_tudo():
                        historico.clear()
                        print(
                            visual.texto_sistema(
                                "[memória] Toda a memória (histórico e fatos) foi apagada."
                            )
                        )
                    continue

                if comando.startswith("/"):
                    print(
                        visual.texto_sistema(
                            "[comando] Desconhecido. Use /lembrar, /memorias, /esquecer, "
                            "/apagar_memoria, /mudo, /limpar ou /sair."
                        )
                    )
                    continue

                voz.parar()

            try:
                resposta = _obter_resposta_em_stream(
                    historico,
                    entrada,
                    modelo=modelo,
                    fatos=memoria.obter_textos_fatos(),
                    voz=voz,
                    visual=visual,
                    mostrar_tempos=mostrar_tempos,
                    usar_exemplos_fixos=usar_exemplos_fixos,
                    debug_exemplos=debug_exemplos,
                    tempo_transcricao_ms=tempo_transcricao_ms,
                )
            except ErroOllama as erro:
                print(visual.texto_erro(f"[erro] {erro}"))
                continue

            memoria.registrar_troca(entrada, resposta)
            _processar_acao_se_detectada(entrada, modelo, visual)
            visual.talvez_exibir_status_wired()
    finally:
        voz.encerrar()
        memoria.fechar()


def main() -> int:
    """Analisa argumentos da linha de comando e inicia o chat ou envio único."""
    parser = argparse.ArgumentParser(
        description="Assistente local da Lain (Etapa 9: banco de exemplos + Wired + voz + microfone + memória + ações)."
    )
    parser.add_argument(
        "--modelo",
        default=MODELO,
        help=f"Modelo Ollama a usar (padrão: {MODELO}).",
    )
    parser.add_argument(
        "--once",
        metavar="TEXTO",
        help="Envia uma única mensagem, imprime a resposta e encerra.",
    )
    parser.add_argument(
        "--sem-voz",
        action="store_true",
        help="Executa apenas em texto, sem carregar ou sintetizar voz.",
    )
    parser.add_argument(
        "--sem-microfone",
        action="store_true",
        help="Desativa entrada por microfone (Enter vazio volta a ser ignorado).",
    )
    parser.add_argument(
        "--sem-efeitos",
        action="store_true",
        help="Desliga cores, intro, glitch e mensagens ocasionais da Wired.",
    )
    parser.add_argument(
        "--sem-intro",
        action="store_true",
        help="Pula a animação curta de introdução ao abrir o chat.",
    )
    parser.add_argument(
        "--exemplos-fixos",
        action="store_true",
        help="Usa a lista fixa EXEMPLOS do persona.py em vez de buscar em exemplos.db.",
    )
    parser.add_argument(
        "--debug-exemplos",
        action="store_true",
        help="Exibe em cinza, após cada resposta, as perguntas dos exemplos escolhidos e a pontuação.",
    )
    parser.add_argument(
        "--tempos",
        action="store_true",
        help="Exibe tempo até o primeiro trecho e até a primeira frase completa (ms).",
    )
    args = parser.parse_args()

    visual = VisualWired(sem_efeitos=args.sem_efeitos, sem_intro=args.sem_intro)

    if args.once is not None:
        texto = args.once.strip()
        if not texto:
            print("[erro] O argumento --once não pode estar vazio.", file=sys.stderr)
            return 2

        voz = GerenciadorVoz(ativo=not args.sem_voz)
        memoria = GerenciadorMemoria()
        voz.iniciar()
        memoria.iniciar()
        try:
            try:
                resposta = _obter_resposta_em_stream(
                    [],
                    texto,
                    modelo=args.modelo,
                    fatos=memoria.obter_textos_fatos(),
                    voz=voz,
                    visual=visual,
                    mostrar_tempos=args.tempos,
                    usar_exemplos_fixos=args.exemplos_fixos,
                    debug_exemplos=args.debug_exemplos,
                )
            except ErroOllama as erro:
                print(f"[erro] {erro}", file=sys.stderr)
                return 1
            memoria.registrar_troca(texto, resposta)
            _processar_acao_se_detectada(texto, args.modelo, visual)
            voz.aguardar()
            return 0
        except KeyboardInterrupt:
            print()
            return 130
        finally:
            voz.encerrar()
            memoria.fechar()

    return executar_chat(
        args.modelo,
        GerenciadorVoz(ativo=not args.sem_voz),
        GerenciadorMemoria(),
        GerenciadorMicrofone(ativo=not args.sem_microfone),
        visual,
        mostrar_tempos=args.tempos,
        usar_exemplos_fixos=args.exemplos_fixos,
        debug_exemplos=args.debug_exemplos,
    )


if __name__ == "__main__":
    raise SystemExit(main())

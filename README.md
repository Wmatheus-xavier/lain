# Lain — Assistente Local (Wired CLI & HUD PyQt6)

Assistente local inspirada em *Serial Experiments Lain* que roda no Linux em CPU (via Ollama), com streaming de texto, síntese de voz frase por frase (Kokoro), entrada por microfone com parada automática por silêncio e escuta contínua mãos-livres (`faster-whisper`), memória persistente em SQLite, busca TF-IDF com 328 exemplos de fala, estética ANSI da Wired no terminal, interface gráfica translúcida em PyQt6 (`--gui`) com avatar 2.5D e efeito TV de tubo (CRT) global, além de execução segura de ações com confirmação explícita.

---

## O que já vem pronto neste repositório

- **Núcleo e CLI (`lain.py`):**
  - `lain.py`: ponto de entrada CLI/GUI, chat interativo, streaming de resposta, comandos `/`, confirmação `[s/n]` (teclado e voz) e flags.
  - `persona.py`: `SYSTEM_PROMPT` e lista `EXEMPLOS` de fallback.
  - `llm.py`: cliente HTTP local para o Ollama (`llama3.2:3b` em CPU, streaming NDJSON, corte em até 2 frases).
  - `exemplos.py` e `importar_exemplos.py`: seletor TF-IDF somente leitura + validador/importador idempotente.
  - `dados/exemplos_seed.jsonl` e `exemplos.db`: **328 exemplos validados já importados** (prontos para uso imediato).
  - `memoria.py`: banco `~/lain/memoria.db` criado automaticamente na primeira execução (histórico + fatos via `/lembrar`).
  - `voz.py`: síntese Kokoro (`pf_dora`, `pt-br`), efeitos via `sox` e reprodução com `pw-play`/`paplay`, além de envio de envelopes/frases para animação labial.
  - `microfone.py`: gravação com `pw-record`, parada automática por detecção de silêncio, escuta contínua mãos-livres com filtro de eco, decisão estrita de confirmação por voz e transcrição via `faster-whisper` (`base` ou `small`, `int8`).
  - `acoes.py` e `executor.py`: detecção de intenção e execução segura (`abrir_app`, `mudar_volume`, `trocar_wallpaper`, `controlar_midia`, `mudar_brilho`, `tirar_screenshot`) com `shell=False`, allowlists fechadas, confirmação `[s/n]` e log `0600` em `~/lain/acoes.log`.
  - `visual.py`: cores ANSI sóbrias no terminal, intro curta, glitch visual durante streaming e status ocasional da Wired.
- **Interface gráfica PyQt6 (`--gui`):**
  - `ui_lain.py`: janela principal translúcida (`0.75`), cabeçalho, registro do chat, escuta contínua, banners de confirmação e atalhos.
  - `ui_avatar.py`: retrato 2.5D da Lain construído a partir de `base/lain tv.webp`, com olhar seguindo o cursor, piscada, movimento labial sincronizado por visemas e modo alternativo Núcleo.
  - `ui_crt.py`: overlay global de TV de tubo (scanlines, faixa de sincronismo, chuvisco RF, aberração cromática e tremidinhas horizontais/verticais em toda a janela).
  - `ui_estilo.py`: paleta CRT harmonizada e helpers de transparência.
  - `ui_telemetria.py`: painel lateral esquerdo de telemetria (CPU, memória, rede, GPU, temperatura, uptime, bateria e status dos subsistemas).
  - `ui_gavetas.py`: gavetas flutuantes de Memória (`MEM`) e Controles (`⚙`).
  - `ui_visemas.py`: extração de visemas a 50 Hz a partir do áudio sintetizado + texto.
  - `base/lain tv.webp`: imagem base do avatar 2.5D.
- `requirements.txt` (versões Python pinadas) e `setup.sh` (com validação SHA256 dos modelos Kokoro).

---

## O que falta para funcionar em outro PC

Por tamanho ou privacidade, alguns itens **não** vão para o GitHub e precisam ser preparados na máquina nova (o script `./setup.sh` automatiza a maior parte, exceto os pacotes do sistema):

1. **Caminho padrão em `~/lain`:** os módulos usam `Path.home() / "lain"` (`exemplos.db`, `memoria.db`, `acoes.log`, `voz/`). Clone o repositório diretamente em `~/lain`.
2. **Pacotes do sistema (Linux):**
   - Obrigatórios para chat + voz + microfone + GUI: `python3` (com `venv`), `ollama`, `sox`, `espeak-ng`, `pipewire` (`pw-play` e `pw-record`; alternativa de saída: `paplay`).
   - Opcionais para ações do sistema: `wireplumber` (`wpctl` para volume), `swww` (wallpaper em `~/Pictures/wallpapers`), `playerctl` (controle de mídia), `brightnessctl` (brilho de tela) e `grim` (screenshots Wayland em `~/Pictures/screenshots`).
   - **Arch / CachyOS:**
     ```bash
     sudo pacman -S python ollama sox espeak-ng pipewire wireplumber playerctl brightnessctl grim swww
     ```
   - **Debian / Ubuntu:**
     ```bash
     sudo apt update && sudo apt install -y python3 python3-venv sox espeak-ng pipewire-audio wireplumber playerctl brightnessctl grim curl
     ```
     *(e instale o Ollama pelo instalador oficial em https://ollama.com)*
   - **Fedora:**
     ```bash
     sudo dnf install python3 sox espeak-ng pipewire-utils wireplumber playerctl brightnessctl grim curl
     ```
3. **Modelo do Ollama (`llama3.2:3b`):**
   - Garanta que o serviço está ativo (`systemctl enable --now ollama` ou `ollama serve`) e baixe o modelo:
     ```bash
     ollama pull llama3.2:3b
     ```
4. **Ambiente virtual Python (`~/lain/venv`):**
   - Contém as dependências pinadas em `requirements.txt` (`kokoro-onnx`, `soundfile`, `faster-whisper`, `PyQt6`, `numpy`), fora do Git.
5. **Modelos de voz do Kokoro (~350 MB — fora do Git pelo limite de 100 MB do GitHub):**
   - Precisam estar em `~/lain/voz/` (baixados e validados por SHA256 pelo `./setup.sh`):
     - `kokoro-v1.0.onnx`: `https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx`
     - `voices-v1.0.bin`: `https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin`
6. **Modelo do `faster-whisper` (`base` por padrão, opcional `small`):**
   - O modelo é baixado automaticamente pelo Hugging Face na **primeira vez** que você usar o microfone (precisa de internet nessa primeira transcrição). Depois de salvo no cache local, passa a carregar com `local_files_only=True` e `HF_HUB_DISABLE_TELEMETRY=1`.
7. **Seus dados locais:**
   - `memoria.db` e `acoes.log` são ignorados no `.gitignore` para não vazar seu histórico pessoal; serão criados automaticamente na máquina nova.

> **Observação:** mesmo sem microfone, sem Kokoro ou sem `exemplos.db`, o chat continua funcionando normalmente em texto com avisos únicos e fallback seguro.

---

## Instalação rápida em outro PC

```bash
git clone https://github.com/Wmatheus-xavier/lain.git ~/lain
cd ~/lain
./setup.sh
```

Depois de concluir, inicie no terminal ou na interface gráfica:

```bash
# Modo terminal (CLI)
~/lain/venv/bin/python ~/lain/lain.py

# Interface gráfica translúcida (PyQt6)
~/lain/venv/bin/python ~/lain/lain.py --gui
```

---

## Como usar

### Interface gráfica (`--gui`)
- Janela translúcida com opacidade de fundo `0.75`, avatar 2.5D com sincronização labial por visemas e efeito global de **TV CRT** em toda a janela.
- **Cabeçalho (`MEM` e `⚙`):** abre a gaveta de fatos salvos em `memoria.db` ou os controles do HUD (`Escuta contínua`, `Voz`, `Avatar/Núcleo`, `Telemetria`, `TV CRT: ON/OFF`, `Métricas de tempo`, `Limpar registro` e `Tela cheia`).
- **Mãos-livres:** inicia ativo se houver microfone disponível (ou use `--sem-maos-livres` / `F3`), com filtro de eco para evitar capturar a própria voz da Lain.

Atalhos na GUI:
- `F2`: falar sob demanda (ou parar gravação manual)
- `F3`: alternar escuta contínua mãos-livres
- `F4`: silenciar / reativar voz
- `F5`: mostrar / ocultar painel de telemetria
- `F6`: alternar visualização entre Avatar e Núcleo
- `Esc`: interromper turno atual ou fechar gavetas
- `F11`: alternar tela cheia

### Comandos no chat e microfone (CLI e GUI)
- **Enter vazio (CLI):** inicia gravação no microfone com calibração rápida de ruído ambiente e **parada automática após silêncio** (1,4 s depois da fala, ou timeout de 8 s sem fala); apertar **Enter** encerra na hora. Com `--enter-manual`, volta para parada exclusivamente manual.
- **Confirmação por voz:** quando o pedido de ação veio por voz, você pode responder `"sim"`, `"confirmo"`, `"confirma"` ou `"pode"` (com comparação exata e negação por padrão, ou confirmar/cancelar pelo teclado/banner). Comandos `/apagar_memoria` continuam exigindo confirmação por teclado.
- `/lembrar TEXTO`: salva um fato explícito sobre você (máx. 200 caracteres, até 10 fatos).
- `/memorias`: lista os fatos salvos numerados.
- `/esquecer N`: apaga o fato número `N`.
- `/apagar_memoria`: apaga histórico e fatos de `memoria.db` após confirmação explícita.
- `/mudo`: silencia ou reativa a voz da Lain.
- `/limpar`: limpa apenas o histórico em RAM da sessão atual (preserva `memoria.db`).
- `/sair` (ou `Ctrl+C` / `Ctrl+D`): encerra o chat (`Ctrl+C` durante geração, transcrição ou ação cancela apenas o turno atual e volta ao prompt).

### Ações seguras disponíveis
Todas as ações usam `shell=False`, allowlists estritas, confirmação explícita antes de rodar e registro com permissão `0600` em `~/lain/acoes.log`:
- **`abrir_app`**: abre `firefox` (`navegador`), `kitty` (`terminal`), `foot`, `dolphin` (`arquivos` / `gerenciador de arquivos`), `nautilus`, `code` (`vscode` / `vs code`), `spotify` e `btop` (`monitor do sistema`, aberto em `kitty btop`).
- **`mudar_volume`**: ajusta o sink padrão via `wpctl` (`0` a `100`, `aumentar`, `diminuir`, `mute` ou `unmute`, teto em 100%).
- **`trocar_wallpaper`**: troca o fundo de tela com `swww img` usando imagens `.jpg`, `.jpeg`, `.png` ou `.webp` dentro de `~/Pictures/wallpapers`.
- **`controlar_midia`**: controla players MPRIS via `playerctl` (`play`, `pause`, `play-pause`, `next`, `previous` ou `stop`).
- **`mudar_brilho`**: ajusta o backlight com `brightnessctl -c backlight` entre **5% e 100%** (`5` a `100`, `aumentar` ou `diminuir` com piso automático em 5%).
- **`tirar_screenshot`**: salva capturas PNG em `~/Pictures/screenshots` com `grim` usando timestamp automático ou nome seguro validado, sem sobrescrever arquivos nem seguir symlinks.

### Opções de linha de comando
```bash
~/lain/venv/bin/python ~/lain/lain.py [OPÇÕES]
```
- `--modelo NOME`: modelo no Ollama a usar (padrão: `llama3.2:3b`).
- `--once TEXTO`: envia uma única mensagem, imprime a resposta e encerra (sem microfone).
- `--sem-voz`: executa apenas em texto, sem carregar ou sintetizar voz.
- `--sem-microfone`: desativa entrada por microfone (Enter vazio volta a ser ignorado).
- `--enter-manual`: desliga a parada automática da gravação (volta a parar só com Enter).
- `--whisper {base,small}`: modelo do `faster-whisper` (padrão: `base`; use `small` para maior precisão).
- `--debug-mic`: imprime ao fim de cada gravação ruído de fundo, limiar, pico de RMS e motivo da parada.
- `--sem-memoria`: no modo `--once`, não lê nem grava no banco de memória.
- `--sem-acoes`: no modo `--once`, desativa detecção e execução de ações (em `--once`, ações também ficam desativadas por padrão sem TTY).
- `--sem-efeitos`: desliga cores ANSI, intro, glitch e mensagens ocasionais da Wired (também respeita a variável de ambiente `NO_COLOR`).
- `--sem-intro`: pula apenas a animação curta de introdução ao abrir o chat.
- `--exemplos-fixos`: usa a lista fixa `EXEMPLOS` de `persona.py` em vez de buscar em `exemplos.db`.
- `--debug-exemplos`: exibe em cinza, após cada resposta, as perguntas dos exemplos escolhidos e a pontuação.
- `--tempos`: exibe latência até o primeiro trecho e até a primeira frase completa (ms).
- `--gui`: abre a interface gráfica translúcida (PyQt6).
- `--sem-maos-livres`: na interface gráfica (`--gui`), inicia sem escuta contínua (use `F3` para ativar).

### Gerenciar banco de exemplos
```bash
# Validar um arquivo .jsonl sem gravar no banco
~/lain/venv/bin/python ~/lain/importar_exemplos.py --estatisticas --amostra 15 ~/lain/dados/exemplos_seed.jsonl

# Ver estatísticas atuais de exemplos.db
~/lain/venv/bin/python ~/lain/importar_exemplos.py --estatisticas

# Importar novos pares validados (idempotente)
~/lain/venv/bin/python ~/lain/importar_exemplos.py ~/lain/dados/exemplos_seed.jsonl
```

---

## Solução de problemas

- **Ollama não responde ou erro de conexão em `127.0.0.1:11434`:** verifique se o daemon está rodando (`ollama serve` ou `systemctl status ollama`) e se o modelo foi baixado (`ollama pull llama3.2:3b`).
- **Microfone não capta ou para cedo/tarde demais:** confirme que `pw-record` está instalado e funcionando no PipeWire; rode com `--debug-mic` para inspecionar ruído de fundo, limiar e pico de RMS, ou use `--enter-manual` se o ambiente estiver muito barulhento.
- **Erro ao carregar Whisper na primeira vez:** o download inicial de `base` no Hugging Face exige acesso à internet uma única vez; depois disso ele usa o cache local offline.
- **Sem voz ou aviso do Kokoro/`sox`:** confira se `kokoro-v1.0.onnx` e `voices-v1.0.bin` estão em `~/lain/voz/` (pode rodar `./setup.sh` para verificar/baixar) e se `sox`, `espeak-ng` e `pw-play`/`paplay` estão no `PATH`.
- **Transparência ou efeitos na `--gui` em Wayland:** a janela usa `WA_TranslucentBackground` e composição do sistema (ex.: Hyprland); se preferir menos carga visual, desligue o efeito CRT em `⚙ -> TV CRT: ON/OFF` ou troque para Núcleo (`F6`).
- **Alguma ação falha na execução:** confirme se o utilitário correspondente está instalado e ativo na sessão (`wpctl`, `swww`, `playerctl`, `brightnessctl` com permissão de backlight ou `grim` em Wayland).

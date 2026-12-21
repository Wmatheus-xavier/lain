# Lain — Assistente Local (Wired CLI)

Assistente local inspirada em *Serial Experiments Lain* que roda no terminal Linux em CPU (via Ollama), com streaming de texto, síntese de voz frase por frase (Kokoro), entrada por microfone *push-to-talk* (`faster-whisper`), memória persistente em SQLite, busca TF-IDF de exemplos de fala, estética ANSI da Wired e execução segura de ações com confirmação explícita.

---

## O que já vem pronto neste repositório

- **Código completo** dividido em módulos pequenos e independentes:
  - `lain.py`: CLI principal, chat interativo, streaming, comandos `/` e flags.
  - `persona.py`: `SYSTEM_PROMPT` e lista `EXEMPLOS` de fallback.
  - `llm.py`: cliente HTTP local para o Ollama (`llama3.2:3b` em CPU, streaming NDJSON, corte em até 2 frases).
  - `exemplos.py` e `importar_exemplos.py`: seletor TF-IDF somente leitura + validador/importador idempotente.
  - `dados/exemplos_seed.jsonl` e `exemplos.db`: **320 exemplos validados já importados** (prontos para uso imediato).
  - `memoria.py`: banco `~/lain/memoria.db` criado automaticamente na primeira execução (histórico + fatos via `/lembrar`).
  - `voz.py`: síntese Kokoro (`pf_dora`, `pt-br`), efeitos opcionais via `sox` e reprodução com `pw-play`/`paplay`.
  - `microfone.py`: gravação com `pw-record` e transcrição via array `numpy` com `faster-whisper` (`base`, `int8`).
  - `acoes.py` e `executor.py`: detecção de intenção e execução segura (`abrir_app`, `mudar_volume`, `trocar_wallpaper`) com whitelist, confirmação `[s/n]` e log.
  - `visual.py`: cores ANSI sóbrias, intro curta, glitch visual durante streaming e status ocasional da Wired.
- `requirements.txt` e `setup.sh` para automatizar a preparação em outro PC Linux.

---

## O que falta para funcionar em outro PC

Por tamanho ou privacidade, alguns itens **não** vão para o GitHub e precisam ser preparados na máquina nova (o script `./setup.sh` automatiza a maior parte, exceto os pacotes do sistema):

1. **Caminho padrão em `~/lain`:** os módulos usam `Path.home() / "lain"` (`exemplos.db`, `memoria.db`, `acoes.log`, `voz/`). Clone o repositório diretamente em `~/lain`.
2. **Pacotes do sistema (Linux):**
   - Obrigatórios para chat + voz + microfone: `python3` (com `venv`), `ollama`, `sox`, `espeak-ng`, `pipewire` (`pw-play` e `pw-record`; alternativa de saída: `paplay`).
   - Opcionais para ações do sistema: `wireplumber` (`wpctl` para volume) e `swww` (para trocar wallpaper usando imagens em `~/Pictures/wallpapers`).
   - **Arch / CachyOS:**
     ```bash
     sudo pacman -S python ollama sox espeak-ng pipewire wireplumber
     ```
   - **Debian / Ubuntu:**
     ```bash
     sudo apt update && sudo apt install -y python3 python3-venv sox espeak-ng pipewire-audio wireplumber curl
     ```
     *(e instale o Ollama pelo instalador oficial em https://ollama.com)*
   - **Fedora:**
     ```bash
     sudo dnf install python3 sox espeak-ng pipewire-utils wireplumber curl
     ```
3. **Modelo do Ollama (`llama3.2:3b`):**
   - Garanta que o serviço está ativo (`systemctl enable --now ollama` ou `ollama serve`) e baixe o modelo:
     ```bash
     ollama pull llama3.2:3b
     ```
4. **Ambiente virtual Python (`~/lain/venv`):**
   - Contém `kokoro-onnx`, `soundfile` e `faster-whisper` (não versionado no Git).
5. **Modelos de voz do Kokoro (~350 MB — fora do Git pelo limite de 100 MB do GitHub):**
   - Precisam estar em `~/lain/voz/`:
     - `kokoro-v1.0.onnx`: `https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx`
     - `voices-v1.0.bin`: `https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin`
6. **Modelo `base` do `faster-whisper`:**
   - É baixado automaticamente pelo Hugging Face na **primeira vez** que você apertar Enter vazio para falar no microfone. (Precisa de internet nessa primeira transcrição.)
7. **Seus dados locais:**
   - `memoria.db` e `acoes.log` são ignorados no `.gitignore` para não vazar seu histórico pessoal; serão criados vazios na máquina nova.

> **Observação:** mesmo sem microfone, sem Kokoro ou sem `exemplos.db`, o chat continua funcionando normalmente em texto com avisos únicos e fallback seguro.

---

## Instalação rápida em outro PC

```bash
git clone https://github.com/Wmatheus-xavier/lain.git ~/lain
cd ~/lain
./setup.sh
```

Depois de concluir, inicie o chat com:

```bash
~/lain/venv/bin/python ~/lain/lain.py
```

---

## Como usar

### Comandos no chat
- **Enter vazio**: inicia gravação no microfone (*push-to-talk*); aperte **Enter** novamente para parar e transcrever.
- `/lembrar TEXTO`: salva um fato explícito sobre você (máx. 200 caracteres, até 10 fatos).
- `/memorias`: lista os fatos salvos numerados.
- `/esquecer N`: apaga o fato número `N`.
- `/apagar_memoria`: apaga histórico e fatos de `memoria.db` após confirmação `[s/n]`.
- `/mudo`: silencia ou reativa a voz da Lain.
- `/limpar`: limpa apenas o histórico em RAM da sessão atual (preserva `memoria.db`).
- `/sair` (ou `Ctrl+C` / `Ctrl+D`): encerra o chat.

### Opções de linha de comando
```bash
~/lain/venv/bin/python ~/lain/lain.py [OPÇÕES]
```
- `--modelo NOME`: usa outro modelo no Ollama (padrão: `llama3.2:3b`).
- `--once "TEXTO"`: envia uma única pergunta, responde e encerra (sem microfone).
- `--sem-voz`: desativa o Kokoro.
- `--sem-microfone`: desativa a captura por microfone.
- `--sem-efeitos`: desativa cores ANSI, intro, glitch e status da Wired.
- `--sem-intro`: pula apenas a animação inicial.
- `--exemplos-fixos`: usa a lista fixa de `persona.py` em vez de `exemplos.db`.
- `--debug-exemplos`: mostra em cinza os exemplos escolhidos e pontuações após cada resposta.
- `--tempos`: mostra latências de transcrição, primeiro trecho e primeira frase completa em ms.

### Gerenciar banco de exemplos
```bash
# Validar um arquivo .jsonl sem gravar no banco
~/lain/venv/bin/python ~/lain/importar_exemplos.py --estatisticas --amostra 15 ~/lain/dados/exemplos_seed.jsonl

# Ver estatísticas atuais de exemplos.db
~/lain/venv/bin/python ~/lain/importar_exemplos.py --estatisticas

# Importar novos pares validados (idempotente)
~/lain/venv/bin/python ~/lain/importar_exemplos.py ~/lain/dados/exemplos_seed.jsonl
```

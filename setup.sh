#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ESPERADO="$HOME/lain"

if [[ "$DIR" != "$ESPERADO" ]]; then
    echo "[aviso] Este projeto usa caminhos padrão em $ESPERADO, mas está em $DIR."
    echo "        Se quiser rodar sem ajustes, mova ou clone para $ESPERADO."
fi

echo "== Verificando dependências do sistema =="
faltando=()
for binario in python3 ollama sox espeak-ng; do
    if ! command -v "$binario" >/dev/null 2>&1; then
        faltando+=("$binario")
    fi
done

if ! command -v pw-play >/dev/null 2>&1 && ! command -v paplay >/dev/null 2>&1; then
    faltando+=("pw-play ou paplay (pipewire-audio / pulseaudio-utils)")
fi

if ! command -v pw-record >/dev/null 2>&1; then
    faltando+=("pw-record (pipewire-audio)")
fi

if ((${#faltando[@]} > 0)); then
    echo "[aviso] Programas não encontrados no PATH:"
    for item in "${faltando[@]}"; do
        echo "  - $item"
    done
    echo "Instale os pacotes do sistema manualmente (ex. no Arch/CachyOS: sudo pacman -S python ollama sox espeak-ng pipewire wireplumber)."
    echo "No Debian/Ubuntu: sudo apt install python3 python3-venv sox espeak-ng pipewire-audio wireplumber."
fi

echo "== Criando/atualizando venv em $DIR/venv =="
if [[ ! -d "$DIR/venv" ]]; then
    python3 -m venv "$DIR/venv"
fi

"$DIR/venv/bin/pip" install --upgrade pip
"$DIR/venv/bin/pip" install -r "$DIR/requirements.txt"

baixar_arquivo() {
    local url="$1"
    local destino="$2"
    if [[ -f "$destino" ]]; then
        echo "[ok] Já existe: $destino"
        return 0
    fi
    echo "Baixando $(basename "$destino")..."
    if command -v curl >/dev/null 2>&1; then
        curl -fL "$url" -o "$destino"
    elif command -v wget >/dev/null 2>&1; then
        wget -O "$destino" "$url"
    else
        echo "[erro] Instale curl ou wget para baixar $url" >&2
        return 1
    fi
}

echo "== Verificando modelos Kokoro em $DIR/voz =="
mkdir -p "$DIR/voz"
baixar_arquivo \
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx" \
    "$DIR/voz/kokoro-v1.0.onnx"
baixar_arquivo \
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin" \
    "$DIR/voz/voices-v1.0.bin"

if [[ ! -f "$DIR/exemplos.db" && -f "$DIR/dados/exemplos_seed.jsonl" ]]; then
    echo "== Gerando $DIR/exemplos.db a partir do seed =="
    "$DIR/venv/bin/python" "$DIR/importar_exemplos.py" "$DIR/dados/exemplos_seed.jsonl"
else
    echo "[ok] Banco de exemplos pronto: $DIR/exemplos.db"
fi

if command -v ollama >/dev/null 2>&1; then
    if ollama list >/dev/null 2>&1; then
        echo "== Baixando modelo llama3.2:3b no Ollama =="
        ollama pull llama3.2:3b
    else
        echo "[aviso] Ollama instalado, mas o servidor não está respondendo. Rode 'ollama serve' e depois 'ollama pull llama3.2:3b'."
    fi
fi

echo
echo "Pronto. Para iniciar a Lain:"
echo "  $DIR/venv/bin/python $DIR/lain.py"

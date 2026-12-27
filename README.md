# sail

Hub CLI portátil para modelos locais (Ollama, RAG SQLite FTS5 e runners opcionais de imagem, 3D, LoRA e áudio).

Portable CLI hub for local models (Ollama, SQLite FTS5 RAG, and optional image, 3D, LoRA, and audio runners).

---

## Instalação / Installation

**Linux / macOS:**
```bash
curl -fsSL https://raw.githubusercontent.com/madhyn/sail/main/install.sh | bash
```

**Windows (PowerShell):**
```powershell
irm https://raw.githubusercontent.com/madhyn/sail/main/install.ps1 | iex
```

- **Sem Git no Windows / No Git required on Windows:** o instalador baixa o ZIP diretamente e instala o Python 3.12 via `winget` se necessário (ignorando o atalho da Microsoft Store).
- **Fallback automático / Auto fallback:** se o comando `sail` já existir (ex.: Laravel Sail), instala automaticamente como `sail-ai`.

---

## Uso / Usage

```bash
sail            # modo seguro / safe mode (confirma antes de rodar tools)
sail --yolo     # modo automático / auto-approve mode
sail --boat     # animação ASCII 52x52 (92 frames)
```

## Configuração opcional / Optional config

- **RAG:** coloque arquivos `*.db` (SQLite FTS5) em `~/.config/sail/rag/` ou defina `SAIL_RAG_DIR`.
- **Modelos de mídia / Media runners:** `~/.config/sail/models.json`.
- **Ollama remoto / Remote Ollama:** `OLLAMA_URLS=http://host1:11434,http://127.0.0.1:11434`.

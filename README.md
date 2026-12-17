<div align="center">

# DocSummarizer

**Offline document summarization, powered by a local language model.**

Extract, chunk, and summarize academic papers and long documents entirely on your own machine — no cloud, no telemetry, no data leaving the device.

[![CI](https://github.com/Wintersta7e/Doc-Summarizer/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/Wintersta7e/Doc-Summarizer/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Wintersta7e/Doc-Summarizer?label=release&sort=semver)](https://github.com/Wintersta7e/Doc-Summarizer/releases/latest)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![Platforms](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-lightgrey)](#system-requirements)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Lint: Ruff](https://img.shields.io/badge/lint-ruff-261230)](https://docs.astral.sh/ruff/)
[![Types: basedpyright](https://img.shields.io/badge/types-basedpyright-blue)](https://docs.basedpyright.com/)
[![Offline](https://img.shields.io/badge/network-100%25%20offline-success)](#privacy--security)

<img src="assets/screenshot.png" alt="DocSummarizer — Abstract Console" width="820">

</div>

---

## Overview

DocSummarizer is a desktop application that summarizes documents with a quantized local LLM
([Qwen3 4B Instruct](https://github.com/QwenLM/Qwen3), run via [llama.cpp](https://github.com/ggerganov/llama.cpp)).
It is built for researchers who work with sensitive or unpublished material and cannot send it to a
third-party API. After a one-time model download the entire pipeline — text extraction, chunking,
inference, and provenance grounding — runs locally and air-gapped.

Long documents are handled by **map-reduce summarization** (chunk → summarize each → consolidate):
every part of a long document is read, and parts that could not be summarized are reported. Each summary point can be traced back to
the **source sentence** it was derived from.

## Highlights

- **Fully offline & private** — no network after the model download; nothing is uploaded or logged.
- **Faithful long-document handling** — every part of a long document is read, and parts that could not be summarized are reported.
- **Source-grounded provenance** — click a key point to highlight the sentence it came from.
- **Three summary modes** — brief, detailed (key points), and structured (Purpose / Method / Results / Conclusions).
- **Batch mode** — summarize an entire folder with live per-file status.
- **Broad format support** — PDF, DOCX, RTF, TXT, Markdown.
- **GUI and CLI** — a Qt/QML desktop console and a scriptable command line; the command line comes with a source/pip install, not with the portable file.
- **Single-file portable build** — ship one `.exe`; users install nothing.

## Architecture

```mermaid
flowchart TD
    A["Document<br/>PDF · DOCX · RTF · TXT · MD"] --> B["Text extraction<br/>(pypdf · python-docx · striprtf)"]
    B --> C{"Fits context<br/>window?"}
    C -- yes --> D["Single pass"]
    C -- no --> E["Map-reduce<br/>chunking"]
    D --> F["Local LLM<br/>Qwen3-4B · llama.cpp"]
    E --> F
    F --> G["Summary<br/>brief / detailed / structured"]
    G --> H["Provenance grounding<br/>point → source sentence"]
    H --> I["GUI / CLI output<br/>(.txt · .md · .docx)"]
```

| Layer | Module | Responsibility |
|-------|--------|----------------|
| UI | `ui/` (`ConsoleBridge` + QML) | Qt/QML desktop console, async orchestration |
| CLI | `cli.py` | Scriptable batch/single-file entry point |
| Parsing | `document_parser.py` | Text extraction per format |
| Inference | `model_manager.py` | Model download, chat-completion, map-reduce |
| Grounding | `provenance.py` | Summary point → source-sentence matching |

## System Requirements

| | Minimum | Recommended |
|---|---------|-------------|
| OS | Windows 10 · Linux | Latest |
| RAM | 8 GB | 16 GB+ |
| Storage | 4 GB free | 8 GB free |
| CPU | 4 cores | 8+ performance cores |
| Python (from source) | 3.11 | 3.12 |

The prebuilt executables run on the **CPU** and require no GPU. GPU acceleration is a build-from-source
option — see [Building from source](#building-from-source).

## Quick Start

### Option A — Download the portable executable (no Python required)

1. Open [Releases](https://github.com/Wintersta7e/Doc-Summarizer/releases/latest).
2. Download `DocSummarizer-vX.Y.Z-windows-x64.exe` (Windows) or `DocSummarizer-vX.Y.Z-linux-x64` (Linux).
3. Run it. On first launch, download the recommended model (one-time; its size is shown first), use a `.gguf` file you already have, or choose Not now and explore first.

### Verify a download

Each release now carries, beside the two executables:

- `SHA256SUMS` — the SHA-256 of each executable.
- A build provenance attestation per executable, signed by the release workflow.
- An SPDX SBOM per executable — `DocSummarizer-vX.Y.Z-linux-x64.spdx.json` and
  `DocSummarizer-vX.Y.Z-windows-x64.exe.spdx.json` — listing the Python packages
  of the environment it was built from.

Download `SHA256SUMS` into the folder holding the executable, then (with your
version in place of `vX.Y.Z`):

```bash
sha256sum -c SHA256SUMS --ignore-missing          # Linux: prints "<file>: OK"
gh attestation verify DocSummarizer-vX.Y.Z-linux-x64 --repo Wintersta7e/Doc-Summarizer --signer-workflow Wintersta7e/Doc-Summarizer/.github/workflows/release.yml --source-ref refs/tags/vX.Y.Z
```

```powershell
# Windows: prints True when the hash matches the line in SHA256SUMS
(Get-FileHash .\DocSummarizer-vX.Y.Z-windows-x64.exe).Hash -eq (Select-String 'windows-x64\.exe$' .\SHA256SUMS).Line.Split(' ')[0]
gh attestation verify .\DocSummarizer-vX.Y.Z-windows-x64.exe --repo Wintersta7e/Doc-Summarizer --signer-workflow Wintersta7e/Doc-Summarizer/.github/workflows/release.yml --source-ref refs/tags/vX.Y.Z
```

`gh attestation verify` needs the [GitHub CLI](https://cli.github.com/), signed in.
`--signer-workflow` and `--source-ref` accept only an attestation signed by the
release workflow running from that version's tag, so one made by an edited copy
of the workflow on another branch fails the check.

### Option B — Run from source

```bash
git clone https://github.com/Wintersta7e/Doc-Summarizer.git
cd Doc-Summarizer
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[gui,runtime]" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu --only-binary=llama-cpp-python
docsummarizer                                     # launch the GUI
```

## Usage

### Desktop app

1. **Drop a document** onto the window (or click **Select File**).
2. Pick a mode — **Brief**, **Detailed**, or **Structured**.
3. Press **Summarize**. In Detailed/Structured, click a point to trace it to its source.
4. **Copy** or **Save Summary** (`.txt` / `.docx`). Use **Batch** for a whole folder.

### Command line

The command line needs a source install ([Option B](#option-b--run-from-source)); the portable
executable runs the desktop app only.

```bash
docsummarizer-cli document.pdf                             # detailed summary to stdout
docsummarizer-cli document.pdf -t structured               # brief | detailed | structured
docsummarizer-cli document.pdf -o summary.txt              # write to a file; .txt, .md or .docx picks the format
docsummarizer-cli document.pdf --format md | less          # Markdown to stdout, ready to pipe
docsummarizer-cli ./papers/ -o ./summaries/                # batch a folder → <name>.<type>.txt, skipping existing ones
docsummarizer-cli ./papers/ -o ./summaries/ -r --overwrite # include subfolders, replace existing summaries
docsummarizer-cli document.pdf -l Chinese                  # write the summary in a given language
docsummarizer-cli document.pdf --gpu                       # require the GPU; fail rather than run on the CPU
docsummarizer-cli document.pdf --no-gpu --threads 8        # CPU only, with 8 threads, for this run
docsummarizer-cli document.pdf -m ./my-model.gguf          # summarize with another GGUF model file
docsummarizer-cli --list-models                            # the models here or downloadable; * marks the saved one
docsummarizer-cli --download-only                          # fetch, verify or repair the model, then exit (a run without it asks first on a terminal, else exits 3)
```

### Summary modes

| Mode | Output | Best for |
|------|--------|----------|
| **Brief** | One paragraph (3–5 sentences) | A quick gist |
| **Detailed** | Lead + traceable key points | Reading comprehension |
| **Structured** | Purpose · Method · Results · Conclusions | Academic papers |

## Configuration

Settings persist in the app-data `config/` directory and survive restarts.

- **CPU threads** — defaults to the processor's performance cores (at least four, or all of them on a
  smaller processor). A change applies to the next summary, without reloading the model. Raising it
  further can *reduce* throughput.
- **Graphics card** — *Automatic* runs the model on a supported graphics card when it fits, and on the
  processor otherwise; *Off* always uses the processor. Config shows which one is in use and why.
- **Appearance** — System / Light / Dark, restored on launch.
- **Summary language** — `Auto` (the default) writes the summary in the document's own language;
  pick a language to pin it instead. The CLI's `-l/--language` overrides the setting for one run and
  accepts any language name, not only those the picker lists.

Model and logs are stored under the platform app-data directory
(`%LOCALAPPDATA%\DocSummarizer\` on Windows, `~/Library/Application Support/DocSummarizer/` on macOS,
`~/.local/share/DocSummarizer/` on Linux). Logs record startup, timing, and errors — **never document content**.

## Performance

Summarization is compute-bound; with map-reduce, time scales with document length.

## Building from source

In a fresh Python 3.12 virtual environment, from the repository root:

```bash
python scripts/stage_native.py --legacy        # fetch, verify and stage the llama.cpp library sets
python -m pip install --require-hashes -r release-requirements.txt
python -m pip install --no-deps "$(python scripts/stage_native.py --print-wheel cpu)"
python -m pip install --no-deps -e .
pyinstaller --noconfirm DocSummarizer.spec     # → dist/DocSummarizer[.exe]
```

`--legacy` builds the SSE4.2 set from llama.cpp's source and needs a C/C++ compiler. The installs
are the release build's own: the hash-locked environment, then the verified CPU wheel and the package
without dependencies.

The spec bundles the QML tree, fonts, the three llama.cpp library sets — Vulkan, CPU (AVX2) and
legacy (SSE4.2) — and a generated `THIRD_PARTY_NOTICES.txt` into one portable file. The app picks
one set at start: Vulkan when a GPU is usable, otherwise the fastest set the processor supports.

## Privacy & Security

- **No network** after the model download — fully air-gapped.
- **No telemetry**, no usage tracking, no document content in logs.
- **In-memory processing** — documents are not persisted by the app.
- **Open source** — auditable end to end.

## Development

Tooling is intentionally strict (broad Ruff ruleset, basedpyright `all`, pytest with a coverage floor).
The quality gate (matches CI):

```bash
uv sync --locked --extra dev --extra gui
python scripts/check.py all
```

## License

MIT — see [LICENSE](LICENSE).

## Acknowledgments

- [llama.cpp](https://github.com/ggerganov/llama.cpp) — efficient local LLM inference
- [Qwen3](https://github.com/QwenLM/Qwen3) — base model (Qwen3 4B Instruct)
- [Unsloth](https://huggingface.co/unsloth) — quantized GGUF distributions
- [PySide6 / Qt](https://doc.qt.io/qtforpython/) — Qt/QML desktop UI

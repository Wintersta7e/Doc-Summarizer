<div align="center">

# DocSummarizer

Summarize documents on your own computer. A local language model does the work, and nothing is uploaded.

[![CI](https://img.shields.io/github/actions/workflow/status/Wintersta7e/Doc-Summarizer/ci.yml?branch=master&label=CI)](https://github.com/Wintersta7e/Doc-Summarizer/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Wintersta7e/Doc-Summarizer?sort=semver)](https://github.com/Wintersta7e/Doc-Summarizer/releases/latest)
[![Release date](https://img.shields.io/github/release-date/Wintersta7e/Doc-Summarizer)](https://github.com/Wintersta7e/Doc-Summarizer/releases/latest)
[![Downloads](https://img.shields.io/github/downloads/Wintersta7e/Doc-Summarizer/total)](https://github.com/Wintersta7e/Doc-Summarizer/releases)
[![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2FWintersta7e%2FDoc-Summarizer%2Fmaster%2Fpyproject.toml)](pyproject.toml)
[![License](https://img.shields.io/github/license/Wintersta7e/Doc-Summarizer)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-lightgrey)](#system-requirements)

<img src="assets/screenshot.png" alt="The DocSummarizer window with a document on the left and its summary on the right" width="820">

</div>

## What it does

DocSummarizer reads a PDF, Word, RTF, plain-text or Markdown file and writes a summary of it.
The summary comes from a language model ([Qwen3 4B Instruct](https://github.com/QwenLM/Qwen3))
that runs on your computer through [llama.cpp](https://github.com/ggerganov/llama.cpp). You
download the model once. After that the app makes no network connections, so you can use it on
documents you are not allowed to send to an online service.

- Long documents are split into parts. Each part is summarized and the results are combined, so
  nothing is cut off. If a part could not be summarized, the app says so.
- In Detailed and Structured mode you can click a point to see the sentence it came from. A point
  whose quote cannot be found in the document gets no link.
- Batch mode summarizes every document in a folder.
- There is a desktop app and a command line. The command line needs a source install.

## How it works

```mermaid
flowchart LR
    doc["Document<br/>PDF · DOCX · RTF<br/>TXT · MD"] --> text["Extract the text,<br/>detect its language"]
    text --> fits{"Fits in one<br/>model pass?"}
    fits -- yes --> one["Summarize it"]
    fits -- no --> split["Split into parts,<br/>summarize each,<br/>combine the results"]
    one --> trace["Link each point to<br/>its source sentence<br/>(Detailed, Structured)"]
    split --> trace
    trace --> save["Show, copy<br/>or save"]
```

When the app can tell the document's language, it writes the summary in that language, unless you
pick another one. A longer document
has more parts to summarize, so it takes longer.

| Layer | Module | What it does |
|-------|--------|--------------|
| UI | `ui/` (`ConsoleBridge` + QML) | The Qt/QML desktop window; runs jobs in the background |
| CLI | `cli.py` | Command-line entry point for one file or a folder |
| Parsing | `document_parser.py` | Extracts text from each file format |
| Inference | `model_manager.py` | Loads the model, builds prompts, splits and combines |
| Source links | `provenance.py` | Matches each summary point to a source sentence |

## System Requirements

| | Minimum | Recommended |
|---|---------|-------------|
| OS | Windows 11 (10 not tested) · Linux with glibc ≥ 2.35 (Ubuntu 22.04, Debian 12 or newer) | Latest |
| RAM | 8 GB (may be slow) | 16 GB+ |
| Storage | 4 GB free | 8 GB free |
| CPU | 4 cores, x86-64 with SSE4.2 (AVX2 for a source install) | 8+ performance cores |
| Python (from source) | 3.11 | 3.12 |

16 GB recommended; 8 GB may be slow. The portable executables run on any x86-64 CPU with SSE4.2;
a CPU without AVX2 runs a slower compatibility mode.

No graphics card is needed. If a Windows computer has one that works with Vulkan, the app can run
the model on it, which is faster. GPU acceleration tested on NVIDIA; other Vulkan GPUs expected to
work; CPU fallback is automatic. The Linux executable has no GPU path and runs on the processor
only. This is how the app decides:

```mermaid
flowchart TD
    start(["App starts"]) --> gpu{"Graphics card<br/>usable through Vulkan?"}
    gpu -- "yes (Windows only)" --> vk["Load the Vulkan library"]
    gpu -- no --> avx{"Processor<br/>supports AVX2?"}
    avx -- yes --> cpu["Load the AVX2 library"]
    avx -- no --> sse["Load the SSE4.2 library"]
    vk --> fit{"Graphics card setting<br/>and free video memory"}
    fit -- "Automatic, model fits" --> full["Whole model on the card"]
    fit -- "Automatic, partly fits" --> part["Part on the card,<br/>the rest on the processor"]
    fit -- "Off, or too little memory" --> proc["Processor only"]
    cpu --> proc
    sse --> proc
```

If loading on the graphics card fails, the app falls back to the processor. The first start on a
graphics card takes about 20 seconds longer, once per version of the app. The Config screen shows
which one is in use and why.

## Get started

### Download the app

You do not need Python for this.

1. Open [Releases](https://github.com/Wintersta7e/Doc-Summarizer/releases/latest).
2. Download `DocSummarizer-vX.Y.Z-windows-x64.exe` (Windows) or `DocSummarizer-vX.Y.Z-linux-x64` (Linux).
3. Run it. On first launch, download the recommended model (about 2.5 GB, one-time), use a `.gguf` file you already have, or choose Not now and explore first.

On Linux, make the file executable first: `chmod +x DocSummarizer-vX.Y.Z-linux-x64`. The executables
are not signed, so Windows may warn before the first start. Where Smart App Control is on, it refuses
to start them.

### Verify a download

Each release includes, next to the two executables:

- `SHA256SUMS`, the SHA-256 hash of each executable.
- A build provenance attestation for each executable, signed by the release workflow.
- An SPDX SBOM for each executable, `DocSummarizer-vX.Y.Z-linux-x64.spdx.json` and
  `DocSummarizer-vX.Y.Z-windows-x64.exe.spdx.json`, listing the Python packages it was built from.

Put `SHA256SUMS` in the folder with the executable, then run (with your version in place of
`vX.Y.Z`):

```bash
sha256sum -c SHA256SUMS --ignore-missing          # Linux: prints "<file>: OK"
gh attestation verify DocSummarizer-vX.Y.Z-linux-x64 --repo Wintersta7e/Doc-Summarizer --signer-workflow Wintersta7e/Doc-Summarizer/.github/workflows/release.yml --source-ref refs/tags/vX.Y.Z
```

```powershell
# Windows: prints True when the hash matches the line in SHA256SUMS
(Get-FileHash .\DocSummarizer-vX.Y.Z-windows-x64.exe).Hash -eq (Select-String 'windows-x64\.exe$' .\SHA256SUMS).Line.Split(' ')[0]
gh attestation verify .\DocSummarizer-vX.Y.Z-windows-x64.exe --repo Wintersta7e/Doc-Summarizer --signer-workflow Wintersta7e/Doc-Summarizer/.github/workflows/release.yml --source-ref refs/tags/vX.Y.Z
```

`gh attestation verify` needs the [GitHub CLI](https://cli.github.com/), signed in. The
`--signer-workflow` and `--source-ref` flags accept only an attestation signed by the release
workflow running from that version's tag. An attestation made by an edited copy of the workflow
on another branch fails the check.

### Run from source

```bash
git clone https://github.com/Wintersta7e/Doc-Summarizer.git
cd Doc-Summarizer
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[gui,runtime]" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu --only-binary=llama-cpp-python
docsummarizer                                     # launch the GUI
```

On Windows, `--gpu` needs the Vulkan build of llama.cpp, which this PowerShell command installs over
the processor-only one:
`python -m pip install --no-deps --force-reinstall "$(python scripts/stage_native.py --print-wheel vulkan)"`.

## Usage

### Desktop app

1. **Drop a document** onto the window (or click **Select File**).
2. Pick a mode: **Brief**, **Detailed** or **Structured**.
3. The summary starts by itself once the model is ready; **Regenerate** writes a new wording. In Detailed/Structured, click a point to trace it to its source.
4. **Copy** or **Save Summary** (`.txt` / `.md` / `.docx`). Use **Batch** for a whole folder.

### Command line

The command line needs a source install ([Run from source](#run-from-source)). The downloaded
executable runs only the desktop app.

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

| Mode | Output | Good for |
|------|--------|----------|
| **Brief** | One paragraph of 3–5 sentences | The gist |
| **Detailed** | A lead sentence and key points you can trace | Understanding a document |
| **Structured** | Purpose · Method · Results · Conclusions | Research papers |

## Configuration

Settings are saved in the app-data `config/` folder and kept between runs.

- **CPU threads**: by default, the processor's performance cores (at least four, or all of them on
  a smaller processor). A change applies to the next summary without reloading the model. More
  threads than that can make it slower.
- **Graphics card**: *Automatic* uses a supported graphics card when the model fits, runs
  part of it on the card when only a part fits, and uses the processor otherwise. *Off* always uses
  the processor.
- **Appearance**: System, Light or Dark.
- **Summary language**: *Auto* (the default) writes the summary in the document's language. Pick a
  language to always use that one. On the command line, `-l/--language` overrides the setting for
  one run and accepts any language name, not only the ones in the list.

The app turns off a model's reasoning mode where the model's chat template allows it, and checks
every answer for leaked reasoning. Model files you add yourself are not tested by DocSummarizer.

Models are stored in the models folder. By default that is `models/` under the platform app-data
directory (`%LOCALAPPDATA%\DocSummarizer\` on Windows, `~/.local/share/DocSummarizer/` on Linux),
and the Config screen can point it at another folder. Logs stay under the app-data directory. They record
startup, timings and errors, and never contain document text.

## Building from source

In a new Python 3.12 virtual environment, from the repository root:

```bash
python scripts/stage_native.py --legacy        # fetch, verify and stage the llama.cpp libraries
python -m pip install --require-hashes -r release-requirements.txt
python -m pip install --no-deps "$(python scripts/stage_native.py --print-wheel cpu)"
python -m pip install --no-deps -e .
pyinstaller --noconfirm DocSummarizer.spec     # → dist/DocSummarizer[.exe]
```

These are the same steps the release build runs. `--legacy` compiles the SSE4.2 library from
llama.cpp's source, so it needs a C/C++ compiler.

The result is one file. It contains the QML screens, the fonts, the llama.cpp libraries (on Windows
three: Vulkan, AVX2 and SSE4.2; on Linux two: AVX2 and SSE4.2), one of which is picked at start as
shown [above](#system-requirements), and a generated `THIRD_PARTY_NOTICES.txt`.

## Privacy

- After the model download, the app makes no network connections.
- There is no telemetry or usage tracking.
- Logs never contain document text.
- The source is open, so you can check all of the above.

## Development

The checks CI runs: Ruff with a broad rule set, basedpyright in `all` mode, QML lint, and pytest
with a coverage floor.

```bash
uv sync --locked --extra dev --extra gui
python scripts/check.py all
```

## License

MIT. See [LICENSE](LICENSE).

## Acknowledgments

- [llama.cpp](https://github.com/ggerganov/llama.cpp) runs the model.
- [Qwen3](https://github.com/QwenLM/Qwen3) is the default model (Qwen3 4B Instruct).
- [Unsloth](https://huggingface.co/unsloth) publishes the quantized GGUF files.
- [PySide6 / Qt](https://doc.qt.io/qtforpython/) draws the desktop window.

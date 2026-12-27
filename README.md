# Backend de Fluye: instalación

La presentación del proyecto está en el [README principal](../README.md).

Necesita Windows, una GPU NVIDIA de 8 GB, [uv](https://docs.astral.sh/uv/) y [Ollama](https://ollama.com). Todavía no hay instalador ni Docker Compose; los pesos se descargan a mano una vez, desde la raíz del repositorio:

```powershell
ollama pull qwen3.5:4b
uv sync --project backend
mkdir models/kokoro, models/phonemes
curl.exe -L -o models/kokoro/kokoro-v1.0.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
curl.exe -L -o models/kokoro/voices-v1.0.bin https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
curl.exe -L -o models/phonemes/model_int8.onnx https://huggingface.co/onnx-community/wav2vec2-lv-60-espeak-cv-ft-ONNX/resolve/main/onnx/model_int8.onnx
curl.exe -L -o models/phonemes/vocab.json https://huggingface.co/onnx-community/wav2vec2-lv-60-espeak-cv-ft-ONNX/resolve/main/vocab.json
uv run --project backend python -c "from faster_whisper import download_model as d; d('large-v3-turbo', cache_dir='models/whisper')"
```

Para hablar con el tutor, desde `backend/`:

```powershell
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Abre http://localhost:8000, usa audífonos y permite el micrófono.

## Comprobar que todo funciona

Desde `backend/`:

```powershell
uv run pytest
uv run ruff check .
```

# Instalar y probar Fluye

Necesita Windows, una GPU NVIDIA de 8 GB, [uv](https://docs.astral.sh/uv/) y [Ollama](https://ollama.com). Todavía no hay instalador ni Docker Compose; los pesos se descargan a mano una vez, desde la carpeta del proyecto:

```powershell
ollama pull qwen3.5:4b
uv sync
mkdir models/kokoro, models/phonemes
curl.exe -L -o models/kokoro/kokoro-v1.0.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
curl.exe -L -o models/kokoro/voices-v1.0.bin https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
curl.exe -L -o models/phonemes/model_int8.onnx https://huggingface.co/onnx-community/wav2vec2-lv-60-espeak-cv-ft-ONNX/resolve/main/onnx/model_int8.onnx
curl.exe -L -o models/phonemes/vocab.json https://huggingface.co/onnx-community/wav2vec2-lv-60-espeak-cv-ft-ONNX/resolve/main/vocab.json
uv run python -c "from faster_whisper import download_model as d; d('large-v3-turbo', cache_dir='models/whisper')"
```

Para hablar con el tutor:

```powershell
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Sin la interfaz, esa dirección muestra una página de prueba. Para tener la completa, clona [Fluye-Frontend](https://github.com/7Steng7/Fluye-Frontend) en una carpeta llamada `frontend`, junto a la de este proyecto, y corre ahí `npm install` y `npm run build`.

Abre http://localhost:8000, usa audífonos y permite el micrófono.

## Comprobar que todo funciona

```powershell
uv run pytest
uv run ruff check .
```

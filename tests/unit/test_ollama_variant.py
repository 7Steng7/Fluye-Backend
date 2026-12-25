from app.adapters.ollama import text_only_variant

SHOW = {
    "modelfile": "# comment\nFROM /root/.ollama/models/blobs/sha256-aaa1\nFROM /root/.ollama/models/blobs/sha256-bbb2\n"
    "TEMPLATE {{ .Prompt }}\nRENDERER qwen3.5\nPARSER qwen3.5\n",
    "template": "{{ .Prompt }}",
    "parameters": "presence_penalty               1.5\ntop_k                          20\n",
}


def test_variant_keeps_the_text_model_and_drops_the_vision_module():
    body = text_only_variant("fluye-x", SHOW, context=2048)
    assert body["files"] == {"model.gguf": "sha256:aaa1"}
    assert (body["renderer"], body["parser"], body["template"]) == ("qwen3.5", "qwen3.5", "{{ .Prompt }}")


def test_variant_keeps_parameters_and_sets_the_context():
    body = text_only_variant("fluye-x", SHOW, context=2048)
    assert body["parameters"] == {"presence_penalty": 1.5, "top_k": 20, "num_ctx": 2048}

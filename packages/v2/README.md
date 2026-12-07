# OpenCode Dynamic BibuLM Provider
**Fork of [opencode-dynamic-custom-providers-v2](https://github.com/b3nw/opencode-dynamic-custom-providers/) by b3nw**

This plugin extends **OpenCode v2** with dynamic model discovery for models served by the [BibuLM server](https://github.com/Capybaraclette/BibuLM).

It relies on a custom endpoint to fetch additional model data (type, context length, reasoning levels, formats, ...)

## Usage

In your opencode.json(c) add:

```json
"plugins": [
  "opencode-bibulm-providers-v2@latest"
],
"providers": {
  "bibulm": {
    "package": "@opencode/ai/providers/openai-compatible",
    "settings": {
      "baseURL": "http://127.0.0.1:1234/v1"
    }
  }
}
```
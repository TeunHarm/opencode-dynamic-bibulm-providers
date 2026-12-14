import { test } from "node:test"
import assert from "node:assert"
import {
  bibulmModelsURL,
  clearModelsDevCache,
  discoverAndEnrich,
  fetchEndpointModels,
  modelsURL,
  normalizeModelId,
} from "../dist/discovery.js"

test("normalizeModelId strips models/ prefix and org prefixes", () => {
  assert.strictEqual(normalizeModelId("gpt-4o"), "gpt-4o")
  assert.strictEqual(normalizeModelId("models/gemini-2.5-flash"), "gemini-2.5-flash")
  assert.strictEqual(normalizeModelId("meta-llama/llama-3-8b"), "llama-3-8b")
  assert.strictEqual(normalizeModelId("openai/gpt-4o-mini"), "gpt-4o-mini")
})

test("normalizeModelId maps colons to hyphens", () => {
  assert.strictEqual(normalizeModelId("deepseek-ai/deepseek-coder:6.7b"), "deepseek-coder-6.7b")
})

const originalFetch = globalThis.fetch
const KEY = "synthetic-origin-key-0001"

async function requestFor(baseURL, { failBibulmWith = null } = {}) {
  const requests = []
  globalThis.fetch = async (url, init) => {
    const urlStr = String(url)
    requests.push({ url: urlStr, authorization: init?.headers?.Authorization })
    if (failBibulmWith !== null && new URL(urlStr).pathname.endsWith("/bibulm/models")) {
      return typeof failBibulmWith === "function" ? failBibulmWith(urlStr) : failBibulmWith
    }
    return new Response(JSON.stringify({ data: [{ id: "m" }] }), { status: 200 })
  }
  try {
    await fetchEndpointModels(baseURL, KEY)
  } finally {
    globalThis.fetch = originalFetch
  }
  for (const r of requests) {
    assert.strictEqual(r.authorization, `Bearer ${KEY}`)
  }
  return requests
}

test("fetchEndpointModels keeps authority-looking base paths on the base origin", async () => {
  const cases = [
    ["https://approved.example//attacker.example/v1", "https://approved.example//attacker.example/bibulm/models", "https://approved.example//attacker.example/v1/models"],
    ["https://approved.example///attacker.example/v1", "https://approved.example///attacker.example/bibulm/models", "https://approved.example///attacker.example/v1/models"],
    ["https://approved.example//attacker.example", "https://approved.example//attacker.example/bibulm/models", "https://approved.example//attacker.example/models"],
    ["https://approved.example//user@attacker.example/v1", "https://approved.example//user@attacker.example/bibulm/models", "https://approved.example//user@attacker.example/v1/models"],
    ["https://approved.example/\\attacker.example/v1", "https://approved.example//attacker.example/bibulm/models", "https://approved.example//attacker.example/v1/models"],
    ["https://approved.example//attacker.example/v1?a=1", "https://approved.example//attacker.example/bibulm/models?a=1", "https://approved.example//attacker.example/v1/models?a=1"],
    ["http://127.0.0.1:8080//attacker.example:9000/v1", "http://127.0.0.1:8080//attacker.example:9000/bibulm/models", "http://127.0.0.1:8080//attacker.example:9000/v1/models"],
  ]
  for (const [base, expectedBibulm, expectedFallback] of cases) {
    assert.strictEqual(bibulmModelsURL(base).href, expectedBibulm)
    assert.strictEqual(modelsURL(base).href, expectedFallback)

    const primaryReqs = await requestFor(base)
    assert.strictEqual(primaryReqs.length, 1)
    assert.strictEqual(new URL(primaryReqs[0].url).origin, new URL(base).origin, `request origin for ${base}`)
    assert.strictEqual(primaryReqs[0].url, expectedBibulm)

    const fallbackReqs = await requestFor(base, {
      failBibulmWith: () => new Response("Not Found", { status: 404 }),
    })
    assert.strictEqual(fallbackReqs.length, 2)
    assert.strictEqual(fallbackReqs[0].url, expectedBibulm)
    assert.strictEqual(fallbackReqs[1].url, expectedFallback)
  }
})

test("fetchEndpointModels builds expected URLs and falls back on 404/405/non-JSON", async () => {
  const cases = [
    ["https://example.test/v1", "https://example.test/bibulm/models", "https://example.test/v1/models"],
    ["https://example.test/v1/", "https://example.test/bibulm/models", "https://example.test/v1/models"],
    ["https://example.test", "https://example.test/bibulm/models", "https://example.test/models"],
    ["https://example.test/v1/models", "https://example.test/bibulm/models", "https://example.test/v1/models"],
    ["https://example.test/v1/models/", "https://example.test/bibulm/models", "https://example.test/v1/models"],
    ["https://example.test:8443/api/v1?x=1&y=2", "https://example.test:8443/api/bibulm/models?x=1&y=2", "https://example.test:8443/api/v1/models?x=1&y=2"],
    ["https://example.test/v1#frag", "https://example.test/bibulm/models", "https://example.test/v1/models"],
    ["https://user:pass@example.test/v1", "https://example.test/bibulm/models", "https://example.test/v1/models"],
    ["https://example.test/v1?", "https://example.test/bibulm/models", "https://example.test/v1/models"],
  ]
  for (const [base, expectedBibulm, expectedFallback] of cases) {
    assert.strictEqual(bibulmModelsURL(base).href, expectedBibulm)
    assert.strictEqual(modelsURL(base).href, expectedFallback)

    const okReqs = await requestFor(base)
    assert.deepStrictEqual(okReqs.map((r) => r.url), [expectedBibulm])

    const htmlFallbackReqs = await requestFor(base, {
      failBibulmWith: () => new Response("<html>not json</html>", { status: 200 }),
    })
    assert.deepStrictEqual(htmlFallbackReqs.map((r) => r.url), [expectedBibulm, expectedFallback])
  }
})

test("fetchEndpointModels does not fall back on 401 unauthorized", async () => {
  const requests = []
  globalThis.fetch = async (url) => {
    requests.push(String(url))
    return new Response("unauthorized", { status: 401 })
  }
  try {
    await assert.rejects(
      fetchEndpointModels("https://example.test/v1", KEY),
      /HTTP 401/,
    )
    assert.deepStrictEqual(requests, ["https://example.test/bibulm/models"])
  } finally {
    globalThis.fetch = originalFetch
  }
})

test("discoverAndEnrich uses opencode.v1 metadata from /bibulm/models and filters embeddings", async () => {
  clearModelsDevCache()
  const requests = []
  globalThis.fetch = async (url) => {
    const urlStr = String(url)
    requests.push(urlStr)
    if (urlStr === "https://models.dev/api.json") {
      throw new Error("should not fetch models.dev when all models include opencode.v1")
    }
    return new Response(JSON.stringify({
      object: "list",
      provider: "bibulm",
      data: [
        {
          id: "qwen3-coder-30b",
          name: "Qwen3 Coder 30B",
          type: "chat",
          opencode: {
            v1: {
              id: "qwen3-coder-30b",
              name: "Qwen3 Coder 30B",
              family: "qwen3moe",
              attachment: true,
              reasoning: true,
              temperature: true,
              tool_call: true,
              interleaved: { field: "reasoning_content" },
              cost: { input: 0, output: 0, cache_read: 0, cache_write: 0 },
              limit: { context: 65536, output: 32768 },
              modalities: { input: ["text", "image"], output: ["text"] },
              status: "active",
            },
          },
        },
        {
          id: "nomic-embed-text",
          name: "Nomic Embed",
          type: "embedding",
          capabilities: { embeddings: true },
        },
      ],
    }), { status: 200 })
  }

  try {
    const slugModels = await discoverAndEnrich("http://127.0.0.1:1234/v1", KEY, "slug")
    assert.deepStrictEqual(Object.keys(slugModels), ["qwen3-coder-30b"])
    assert.deepStrictEqual(slugModels["qwen3-coder-30b"], {
      name: "qwen3-coder-30b",
      family: "qwen3moe",
      status: "active",
      attachment: true,
      reasoning: true,
      temperature: true,
      tool_call: true,
      interleaved: { field: "reasoning_content" },
      cost: { input: 0, output: 0, cache_read: 0, cache_write: 0 },
      limit: { context: 65536, output: 32768 },
      modalities: { input: ["text", "image"], output: ["text"] },
    })

    const namedModels = await discoverAndEnrich("http://127.0.0.1:1234/v1", KEY, "name")
    assert.strictEqual(namedModels["qwen3-coder-30b"].name, "Qwen3 Coder 30B")
    assert.deepStrictEqual(requests, [
      "http://127.0.0.1:1234/bibulm/models",
      "http://127.0.0.1:1234/bibulm/models",
    ])
  } finally {
    globalThis.fetch = originalFetch
  }
})

test("discoverAndEnrich maps canonical BibuLM /bibulm/models without opencode block or models.dev", async () => {
  clearModelsDevCache()
  const requests = []
  globalThis.fetch = async (url) => {
    const urlStr = String(url)
    requests.push(urlStr)
    if (urlStr === "https://models.dev/api.json") {
      throw new Error("should not fetch models.dev for canonical /bibulm/models")
    }
    return new Response(JSON.stringify({
      object: "list",
      provider: "bibulm",
      data: [
        {
          id: "qwen3-coder-30b",
          name: "Qwen3 Coder 30B",
          type: "chat",
          architecture: "qwen3moe",
          context_length: 65536,
          max_output_tokens: 32768,
          reasoning_field: "reasoning_content",
          reasoning_effort_levels: ["minimal", "low", "medium", "high", "xhigh", "max"],
          modalities: { input: ["text", "image"], output: ["text"] },
          capabilities: {
            tools: true,
            vision: true,
            reasoning: true,
            reasoning_effort: true,
            enable_thinking: true,
            embeddings: false,
            structured_output: true,
            temperature: true,
          },
        },
        {
          id: "nomic-embed-text",
          name: "Nomic Embed",
          type: "embedding",
          context_length: 8192,
          capabilities: { embeddings: true },
        },
      ],
    }), { status: 200 })
  }

  try {
    const models = await discoverAndEnrich("http://127.0.0.1:1234/v1", KEY, "name")
    assert.deepStrictEqual(Object.keys(models), ["qwen3-coder-30b"])
    assert.deepStrictEqual(models["qwen3-coder-30b"], {
      name: "Qwen3 Coder 30B",
      family: "qwen3moe",
      attachment: true,
      reasoning: true,
      temperature: true,
      tool_call: true,
      interleaved: { field: "reasoning_content" },
      limit: { context: 65536, output: 32768 },
      modalities: { input: ["text", "image"], output: ["text"] },
    })
    assert.deepStrictEqual(requests, ["http://127.0.0.1:1234/bibulm/models"])
  } finally {
    globalThis.fetch = originalFetch
  }
})


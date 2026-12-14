import * as fs from "node:fs"
import * as os from "node:os"
import * as path from "node:path"
import { CancelledError, SafeError, containsSecret } from "./secure.js"

/**
 * V2 endpoint discovery and models.dev enrichment. Mirrors the V1 enrichment
 * rules, but owns its network behaviour: caller AbortSignals, a fixed redirect
 * policy, and diagnostics that never include remote response bodies.
 */

export type DisplayStyle = "name" | "slug"

export interface ModelCompatibility {
  readonly reasoningField?: string
  readonly requireReasoning?: boolean
  readonly maxTokensField?: "max_completion_tokens" | "max_tokens"
  readonly requireFinishReason?: boolean
  readonly requireAssistantAfterTool?: boolean
  readonly supportsPromptCacheKey?: boolean
}

export interface ReasoningControls {
  readonly supported: boolean
  readonly toggle?: boolean
  readonly effort?: readonly string[]
}

export interface EnrichedModel {
  name: string
  type?: string
  family?: string
  release_date?: string
  status?: string
  attachment?: boolean
  reasoning?: boolean
  temperature?: boolean
  tool_call?: boolean
  cost?: { input: number; output: number; cache_read?: number; cache_write?: number }
  limit: { context: number; input?: number; output: number }
  modalities?: { input: string[]; output: string[] }
  compatibility?: ModelCompatibility
  reasoning_controls?: ReasoningControls
}

interface ModelsDevModel {
  id: string
  name: string
  family?: string
  release_date: string
  attachment: boolean
  reasoning: boolean
  temperature: boolean
  tool_call: boolean
  cost?: { input: number; output: number; cache_read?: number; cache_write?: number }
  limit: { context: number; input?: number; output: number }
  modalities?: { input: string[]; output: string[] }
  status?: string
}

interface OpenCodeV2Payload {
  modelID?: string
  name?: string
  type?: string
  family?: string
  releaseDate?: string
  capabilities?: {
    tools?: boolean
    input?: string[]
    output?: string[]
    temperature?: boolean
    reasoning?: {
      supported?: boolean
      toggle?: boolean
      effort?: string[]
    }
  }
  compatibility?: Record<string, unknown>
  cost?: {
    input?: number
    output?: number
    cache?: { read?: number; write?: number }
  }
  limit?: {
    context?: number
    input?: number
    output?: number
  }
}

interface EndpointModel {
  id: string
  name?: string
  type?: string
  family?: string
  architecture?: string
  status?: string
  context_length?: number
  max_completion_tokens?: number
  max_output_tokens?: number
  max_model_len?: number
  context_window?: number
  input_cost?: number
  output_cost?: number
  /** Canonical BibuLM field: response-side reasoning field name (e.g. "reasoning_content"). */
  reasoning_field?: string
  /** Canonical BibuLM field: supported reasoning effort levels (e.g. ["low", "medium", "high"]). */
  reasoning_effort_levels?: string[]
  limit?: { context?: number; input?: number; output?: number }
  cost?: { input?: number; output?: number; cache_read?: number; cache_write?: number }
  modalities?: { input?: string[]; output?: string[] }
  capabilities?: {
    tools?: boolean
    tool_choice?: boolean
    function_calling?: boolean
    reasoning?: boolean
    reasoning_effort?: boolean
    enable_thinking?: boolean
    vision?: boolean
    temperature?: boolean
    structured_output?: boolean
    embeddings?: boolean
  }
  supported_parameters?: string[]
  opencode?: {
    v1?: Record<string, unknown>
    v2?: OpenCodeV2Payload
  }
}

export interface DiscoverOptions {
  readonly apiKey?: string
  readonly signal?: AbortSignal
  readonly displayStyle?: DisplayStyle
  /** Secrets that must never appear in returned model IDs/names (e.g. the key, URL query values). */
  readonly secrets?: readonly string[]
}

const MODELS_DEV_URL = "https://models.dev/api.json"
/** models.dev cache under `$XDG_CACHE_HOME` (default `~/.cache`), resolved per use. */
function cacheFile(): string {
  const root = process.env.XDG_CACHE_HOME || path.join(os.homedir() || os.tmpdir(), ".cache")
  return path.join(root, "opencode-dynamic-providers-v2", "models-dev.json")
}
const CACHE_TTL = 6 * 60 * 60 * 1000
const ENDPOINT_TIMEOUT = 15_000
const CATALOG_TIMEOUT = 10_000
const MAX_REDIRECTS = 3
const MAX_BODY = 8 * 1024 * 1024

const STATUS_TEXT: Record<number, string> = {
  400: "Bad Request",
  401: "Unauthorized",
  403: "Forbidden",
  404: "Not Found",
  405: "Method Not Allowed",
  408: "Request Timeout",
  429: "Too Many Requests",
  500: "Internal Server Error",
  502: "Bad Gateway",
  503: "Service Unavailable",
  504: "Gateway Timeout",
}

// ── models.dev catalog ──

let lookup: Promise<Map<string, ModelsDevModel>> | null = null

export function clearModelsDevCache(): void {
  lookup = null
  try {
    fs.rmSync(cacheFile(), { force: true })
  } catch {
    // ignore
  }
}

export function normalizeModelId(id: string): string {
  let normalized = id.toLowerCase()
  if (normalized.startsWith("models/")) normalized = normalized.slice(7)
  const slash = normalized.lastIndexOf("/")
  if (slash !== -1) normalized = normalized.slice(slash + 1)
  return normalized.replaceAll(":", "-")
}

export function sanitizeModelId(id: string): string {
  return id.trim().replaceAll(/[^a-zA-Z0-9/_\-:.]/g, "_")
}

function readCache(): { timestamp: number; data: Record<string, { models?: Record<string, ModelsDevModel> }> } | null {
  try {
    return JSON.parse(fs.readFileSync(cacheFile(), "utf8"))
  } catch {
    return null
  }
}

function writeCache(data: unknown): void {
  try {
    const file = cacheFile()
    fs.mkdirSync(path.dirname(file), { recursive: true, mode: 0o700 })
    fs.writeFileSync(file, JSON.stringify({ timestamp: Date.now(), data }), { mode: 0o600 })
  } catch {
    // ignore
  }
}

async function loadCatalog(signal?: AbortSignal): Promise<Record<string, { models?: Record<string, ModelsDevModel> }>> {
  const entry = readCache()
  if (entry && Date.now() - entry.timestamp <= CACHE_TTL) return entry.data
  try {
    const timeout = AbortSignal.timeout(CATALOG_TIMEOUT)
    const res = await fetch(MODELS_DEV_URL, {
      headers: { "User-Agent": "opencode-dynamic-custom-providers-v2" },
      signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
    })
    if (res.ok) {
      const data = (await res.json()) as Record<string, { models?: Record<string, ModelsDevModel> }>
      writeCache(data)
      return data
    }
  } catch {
    // fall back to stale cache
  }
  return entry?.data ?? {}
}

function getLookup(signal?: AbortSignal): Promise<Map<string, ModelsDevModel>> {
  if (!lookup) {
    const pending = loadCatalog(signal).then((catalog) => {
      const map = new Map<string, ModelsDevModel>()
      for (const provider of Object.values(catalog)) {
        for (const model of Object.values(provider?.models ?? {})) {
          if (typeof model?.id !== "string") continue
          const key = normalizeModelId(model.id)
          if (!map.has(key)) map.set(key, model)
        }
      }
      return map
    })
    lookup = pending
    // A cancelled load must not poison later callers.
    pending.then(
      (map) => {
        if (map.size === 0 && signal?.aborted && lookup === pending) lookup = null
      },
      () => {
        if (lookup === pending) lookup = null
      },
    )
  }
  return lookup
}

// ── endpoint ──

const FALLBACK_HTTP_STATUSES = new Set([404, 405, 501])

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value)
}

/**
 * `<baseURL>/models` with the base query. The path is set on the parsed URL, never
 * re-parsed as a relative reference: a base path such as `//other.host/v1` must stay
 * a path on the base origin, not become a new authority.
 */
export function modelsURL(baseURL: string): URL {
  const url = new URL(baseURL)
  const target = new URL(url.href)
  target.username = ""
  target.password = ""
  target.hash = ""
  const clean = url.pathname.replace(/\/+$/, "")
  target.pathname = clean.endsWith("/models") ? clean : `${clean}/models`
  if (target.origin !== url.origin) throw new SafeError("models URL does not match the base URL origin", "invalid")
  return target
}

/**
 * Derives `<prefix>/bibulm/models` from `<baseURL>` while preserving the base origin
 * and query parameters. Strips a trailing `/v1/models`, `/models`, or `/v1`.
 */
export function bibulmModelsURL(baseURL: string): URL {
  const url = new URL(baseURL)
  const target = new URL(url.href)
  target.username = ""
  target.password = ""
  target.hash = ""
  const clean = url.pathname.replace(/\/+$/, "")
  if (clean.endsWith("/bibulm/models")) {
    target.pathname = clean
  } else {
    let prefix = clean
    if (prefix.endsWith("/v1/models")) prefix = prefix.slice(0, -"/v1/models".length)
    else if (prefix.endsWith("/models")) prefix = prefix.slice(0, -"/models".length)
    else if (prefix.endsWith("/v1")) prefix = prefix.slice(0, -"/v1".length)
    target.pathname = `${prefix}/bibulm/models`
  }
  if (target.origin !== url.origin) throw new SafeError("models URL does not match the base URL origin", "invalid")
  return target
}

function networkMessage(error: unknown): string {
  const cause = (error as { cause?: { code?: unknown } })?.cause
  const code = typeof cause?.code === "string" ? cause.code : typeof (error as { code?: unknown })?.code === "string" ? (error as { code: string }).code : ""
  if (code === "ECONNREFUSED") return "connection refused"
  if (code === "ENOTFOUND" || code === "EAI_AGAIN") return "host not found"
  if (code === "ECONNRESET" || code === "UND_ERR_SOCKET") return "connection reset"
  if (code.startsWith("ERR_TLS") || code.includes("CERT")) return "TLS error"
  return "network error"
}

type FetchAttempt =
  | { readonly ok: true; readonly items: EndpointModel[] }
  | { readonly ok: false; readonly fallback: boolean; readonly error: SafeError }

async function fetchFromURL(start: URL, options: DiscoverOptions): Promise<FetchAttempt> {
  const timeout = AbortSignal.timeout(ENDPOINT_TIMEOUT)
  const signal = options.signal ? AbortSignal.any([options.signal, timeout]) : timeout
  const headers: Record<string, string> = { Accept: "application/json" }
  if (options.apiKey) headers.Authorization = `Bearer ${options.apiKey}`

  let target = start
  let res: Response | undefined
  for (let hop = 0; ; hop++) {
    if (options.signal?.aborted) throw new CancelledError()
    try {
      res = await fetch(target, { headers, signal, redirect: "manual" })
    } catch (error) {
      if (options.signal?.aborted) throw new CancelledError()
      if (timeout.aborted) throw new SafeError("request timed out", "timeout")
      throw new SafeError(networkMessage(error), "network")
    }
    if (res.status < 300 || res.status >= 400 || res.status === 304) break
    await res.body?.cancel().catch(() => undefined)
    const location = res.headers.get("location")
    if (!location) throw new SafeError(`HTTP ${res.status} redirect without a location`, "redirect")
    let next: URL
    try {
      next = new URL(location, target)
    } catch {
      throw new SafeError(`HTTP ${res.status} redirect to an invalid location`, "redirect")
    }
    if (next.origin !== start.origin) {
      throw new SafeError(
        `HTTP ${res.status} redirect to a different origin was not followed (credentials are only sent to ${start.origin}). Update the provider base URL instead.`,
        "redirect",
      )
    }
    if (hop + 1 >= MAX_REDIRECTS) throw new SafeError("too many redirects", "redirect")
    target = next
  }

  if (!res.ok) {
    await res.body?.cancel().catch(() => undefined)
    const phrase = STATUS_TEXT[res.status]
    return {
      ok: false,
      fallback: FALLBACK_HTTP_STATUSES.has(res.status),
      error: new SafeError(`HTTP ${res.status}${phrase ? ` ${phrase}` : ""}`, "http"),
    }
  }
  let raw: unknown
  try {
    const text = await res.text()
    if (text.length > MAX_BODY) return { ok: false, fallback: false, error: new SafeError("response too large", "format") }
    raw = JSON.parse(text)
  } catch (error) {
    if (error instanceof SafeError) throw error
    if (options.signal?.aborted) throw new CancelledError()
    if (timeout.aborted) throw new SafeError("request timed out", "timeout")
    return { ok: false, fallback: true, error: new SafeError("endpoint did not return valid JSON", "format") }
  }
  const data = Array.isArray(raw) ? raw : isRecord(raw) && Array.isArray(raw.data) ? raw.data : null
  if (!data) {
    return { ok: false, fallback: true, error: new SafeError("unexpected response format from /models", "format") }
  }
  return {
    ok: true,
    items: data.filter((item): item is EndpointModel => isRecord(item) && typeof item.id === "string"),
  }
}

/**
 * Tries GET `<prefix>/bibulm/models` first for BibuLM-enriched model metadata and
 * falls back to GET `<baseURL>/models` when the endpoint is unavailable (404/405/501
 * or non-JSON format). Credentials are only sent to the base URL's origin.
 */
export async function fetchEndpointModels(baseURL: string, options: DiscoverOptions = {}): Promise<EndpointModel[]> {
  const bibulmStart = bibulmModelsURL(baseURL)
  const standardStart = modelsURL(baseURL)

  const primary = await fetchFromURL(bibulmStart, options)
  if (primary.ok) return primary.items

  if (primary.fallback && bibulmStart.href !== standardStart.href) {
    const fallback = await fetchFromURL(standardStart, options)
    if (fallback.ok) return fallback.items
    throw fallback.error
  }

  throw primary.error
}

function capabilities(item: EndpointModel) {
  let toolCall = false
  let reasoning = false
  let temperature = false
  let vision = false
  if (item.capabilities) {
    if (item.capabilities.tools || item.capabilities.function_calling || item.capabilities.tool_choice) toolCall = true
    if (item.capabilities.reasoning) reasoning = true
    if (item.capabilities.temperature) temperature = true
    if (item.capabilities.vision) vision = true
  }
  if (Array.isArray(item.supported_parameters)) {
    if (item.supported_parameters.includes("tools") || item.supported_parameters.includes("tool_choice")) toolCall = true
    if (item.supported_parameters.includes("temperature")) temperature = true
    if (item.supported_parameters.includes("reasoning") || item.supported_parameters.includes("reasoning_effort")) reasoning = true
  }
  if (Array.isArray(item.modalities?.input) && item.modalities.input.includes("image")) {
    vision = true
  }
  return { toolCall, reasoning, temperature, vision }
}

function num(value: unknown): number | undefined {
  return typeof value === "number" ? value : undefined
}

function isEmbeddingModel(item: EndpointModel): boolean {
  return item.type === "embedding" || item.capabilities?.embeddings === true
}

function isCanonicalBibulmItem(item: EndpointModel): boolean {
  return isRecord(item.capabilities) && typeof item.context_length === "number"
}

function buildFromCanonicalBibulm(
  id: string,
  item: EndpointModel,
  displayStyle: DisplayStyle | undefined,
  secrets: readonly string[],
): EnrichedModel {
  const caps = capabilities(item)
  const remoteName = typeof item.name === "string" && item.name !== item.id && !containsSecret(item.name, secrets) ? item.name : undefined
  const fallbackInput = caps.vision ? ["text", "image"] : ["text"]
  const epModalities = item.modalities?.input?.length
    ? {
        input: item.modalities.input,
        output: item.modalities.output?.length ? item.modalities.output : ["text"],
      }
    : undefined
  const family =
    typeof item.architecture === "string" && item.architecture.length > 0
      ? item.architecture
      : typeof item.family === "string" && item.family.length > 0
        ? item.family
        : undefined
  const reasoningField = typeof item.reasoning_field === "string" && item.reasoning_field.length > 0 ? item.reasoning_field : undefined
  const effortLevels = Array.isArray(item.reasoning_effort_levels)
    ? item.reasoning_effort_levels.filter((e): e is string => typeof e === "string" && e.length > 0)
    : undefined

  const model: EnrichedModel = {
    name: displayStyle === "name" ? remoteName ?? id : id,
    limit: {
      context: num(item.context_length) ?? 128_000,
      ...(num(item.limit?.input) !== undefined ? { input: num(item.limit?.input) } : {}),
      output: num(item.max_output_tokens) ?? 4096,
    },
    modalities: epModalities ?? { input: fallbackInput, output: ["text"] },
    ...(typeof item.type === "string" ? { type: item.type } : {}),
    ...(family !== undefined ? { family } : {}),
    ...(caps.reasoning ? { reasoning: true } : {}),
    ...(caps.temperature ? { temperature: true } : {}),
    ...(caps.toolCall ? { tool_call: true } : {}),
    ...(caps.vision ? { attachment: true } : {}),
    ...(reasoningField !== undefined ? { compatibility: { reasoningField } } : {}),
  }

  if (caps.reasoning) {
    const toggle = item.capabilities?.enable_thinking === true || item.capabilities?.reasoning_effort === true
    model.reasoning_controls = {
      supported: true,
      ...(toggle ? { toggle: true } : {}),
      ...(effortLevels && effortLevels.length > 0 ? { effort: effortLevels } : {}),
    }
  }

  return model
}

function parseCompatibility(raw: unknown): ModelCompatibility | undefined {
  if (!isRecord(raw)) return undefined
  const out: {
    reasoningField?: string
    requireReasoning?: boolean
    maxTokensField?: "max_completion_tokens" | "max_tokens"
    requireFinishReason?: boolean
    requireAssistantAfterTool?: boolean
    supportsPromptCacheKey?: boolean
  } = {}
  if (typeof raw.reasoningField === "string" && raw.reasoningField.length > 0) out.reasoningField = raw.reasoningField
  if (typeof raw.requireReasoning === "boolean") out.requireReasoning = raw.requireReasoning
  if (raw.maxTokensField === "max_completion_tokens" || raw.maxTokensField === "max_tokens") {
    out.maxTokensField = raw.maxTokensField
  }
  if (typeof raw.requireFinishReason === "boolean") out.requireFinishReason = raw.requireFinishReason
  if (typeof raw.requireAssistantAfterTool === "boolean") out.requireAssistantAfterTool = raw.requireAssistantAfterTool
  if (typeof raw.supportsPromptCacheKey === "boolean") out.supportsPromptCacheKey = raw.supportsPromptCacheKey
  return Object.keys(out).length > 0 ? out : undefined
}

function parseReasoningControls(raw: unknown): ReasoningControls | undefined {
  if (!isRecord(raw) || typeof raw.supported !== "boolean") return undefined
  const effort = Array.isArray(raw.effort)
    ? raw.effort.filter((e): e is string => typeof e === "string" && e.length > 0)
    : undefined
  return {
    supported: raw.supported,
    ...(typeof raw.toggle === "boolean" ? { toggle: raw.toggle } : {}),
    ...(effort && effort.length > 0 ? { effort } : {}),
  }
}

function buildFromOpenCodeV2(
  id: string,
  item: EndpointModel,
  v2: OpenCodeV2Payload,
  displayStyle: DisplayStyle | undefined,
  secrets: readonly string[],
): EnrichedModel {
  const v2Name = typeof v2.name === "string" && v2.name !== item.id && !containsSecret(v2.name, secrets) ? v2.name : undefined
  const remoteName = typeof item.name === "string" && item.name !== item.id && !containsSecret(item.name, secrets) ? item.name : undefined
  const name = displayStyle === "name" ? v2Name ?? remoteName ?? id : id

  const input = Array.isArray(v2.capabilities?.input) && v2.capabilities.input.length > 0
    ? v2.capabilities.input
    : ["text"]
  const output = Array.isArray(v2.capabilities?.output) && v2.capabilities.output.length > 0
    ? v2.capabilities.output
    : ["text"]

  const context = num(v2.limit?.context ?? item.limit?.context ?? item.context_window ?? item.max_model_len ?? item.context_length) ?? 128_000
  const limitInput = num(v2.limit?.input ?? item.limit?.input)
  const limitOutput = num(v2.limit?.output ?? item.limit?.output ?? item.max_completion_tokens ?? item.max_output_tokens) ?? 4096

  const reasoningControls = parseReasoningControls(v2.capabilities?.reasoning)
  const compatibility = parseCompatibility(v2.compatibility)
  const family = typeof v2.family === "string" && v2.family.length > 0
    ? v2.family
    : typeof item.family === "string" && item.family.length > 0
      ? item.family
      : undefined

  const model: EnrichedModel = {
    name,
    limit: {
      context,
      ...(limitInput !== undefined ? { input: limitInput } : {}),
      output: limitOutput,
    },
    modalities: { input, output },
    ...(typeof v2.type === "string" ? { type: v2.type } : typeof item.type === "string" ? { type: item.type } : {}),
    ...(family !== undefined ? { family } : {}),
    ...(typeof v2.releaseDate === "string" ? { release_date: v2.releaseDate } : {}),
    ...(typeof item.status === "string" ? { status: item.status } : {}),
    ...(typeof v2.capabilities?.tools === "boolean" ? { tool_call: v2.capabilities.tools } : {}),
    ...(typeof v2.capabilities?.temperature === "boolean" ? { temperature: v2.capabilities.temperature } : {}),
    ...(reasoningControls?.supported ? { reasoning: true } : {}),
    ...(input.includes("image") ? { attachment: true } : {}),
    ...(compatibility ? { compatibility } : {}),
    ...(reasoningControls ? { reasoning_controls: reasoningControls } : {}),
  }

  if (v2.cost && (typeof v2.cost.input === "number" || typeof v2.cost.output === "number")) {
    model.cost = {
      input: num(v2.cost.input) ?? 0,
      output: num(v2.cost.output) ?? 0,
      ...(typeof v2.cost.cache?.read === "number" ? { cache_read: v2.cost.cache.read } : {}),
      ...(typeof v2.cost.cache?.write === "number" ? { cache_write: v2.cost.cache.write } : {}),
    }
  }

  return model
}

/**
 * Discovers and enriches models. Model IDs/names that echo a known secret are
 * dropped so a hostile endpoint cannot reflect a credential into the model list.
 */
export async function discoverAndEnrich(baseURL: string, options: DiscoverOptions = {}): Promise<Record<string, EnrichedModel>> {
  const items = await fetchEndpointModels(baseURL, options)
  if (options.signal?.aborted) throw new CancelledError()
  const needsModelsDev = items.some(
    (item) => !isEmbeddingModel(item) && !isRecord(item.opencode?.v2) && !isCanonicalBibulmItem(item),
  )
  const table = needsModelsDev ? await getLookup(options.signal) : new Map<string, ModelsDevModel>()
  if (options.signal?.aborted) throw new CancelledError()
  const secrets = [options.apiKey, ...(options.secrets ?? [])].filter((value): value is string => !!value)
  const result: Record<string, EnrichedModel> = {}
  for (const item of items) {
    if (isEmbeddingModel(item)) continue
    const id = sanitizeModelId(item.id)
    if (secrets.length > 0 && (containsSecret(item.id, secrets) || containsSecret(id, secrets))) continue

    if (isRecord(item.opencode?.v2)) {
      result[id] = buildFromOpenCodeV2(id, item, item.opencode.v2 as OpenCodeV2Payload, options.displayStyle, secrets)
      continue
    }
    if (isCanonicalBibulmItem(item)) {
      result[id] = buildFromCanonicalBibulm(id, item, options.displayStyle, secrets)
      continue
    }

    const meta = table.get(normalizeModelId(id))
    const caps = capabilities(item)
    const remoteName = typeof item.name === "string" && item.name !== item.id && !containsSecret(item.name, secrets) ? item.name : undefined
    const fallbackInput = caps.vision ? ["text", "image"] : ["text"]
    const epModalities = item.modalities?.input?.length
      ? {
          input: item.modalities.input,
          output: item.modalities.output?.length ? item.modalities.output : ["text"],
        }
      : undefined
    const model: EnrichedModel = {
      name: options.displayStyle === "name" ? remoteName ?? meta?.name ?? id : id,
      limit: {
        context: num(item.limit?.context ?? item.context_window ?? item.max_model_len ?? item.context_length) ?? meta?.limit?.context ?? 128_000,
        input: num(item.limit?.input) ?? meta?.limit?.input,
        output: num(item.limit?.output ?? item.max_completion_tokens ?? item.max_output_tokens) ?? meta?.limit?.output ?? 4096,
      },
      modalities: meta?.modalities ?? epModalities ?? { input: fallbackInput, output: ["text"] },
    }
    if (meta) {
      model.reasoning = caps.reasoning || meta.reasoning
      model.temperature = caps.temperature || meta.temperature
      model.tool_call = caps.toolCall || meta.tool_call
      model.attachment = caps.vision || meta.attachment
      model.family = meta.family
      model.release_date = meta.release_date
      model.status = meta.status
      model.cost = {
        input: meta.cost?.input ?? 0,
        output: meta.cost?.output ?? 0,
        cache_read: meta.cost?.cache_read,
        cache_write: meta.cost?.cache_write,
      }
    } else {
      // Unknown models default to no tool calls.
      if (caps.reasoning) model.reasoning = true
      if (caps.temperature) model.temperature = true
      if (caps.toolCall) model.tool_call = true
      if (caps.vision) model.attachment = true
      if (typeof item.input_cost === "number" || typeof item.output_cost === "number") {
        model.cost = { input: num(item.input_cost) ?? 0, output: num(item.output_cost) ?? 0 }
      }
    }
    if (!model.reasoning) delete model.reasoning
    if (!model.temperature) delete model.temperature
    if (!model.attachment) delete model.attachment
    if (model.family === undefined) delete model.family
    if (model.release_date === undefined) delete model.release_date
    if (model.status === undefined) delete model.status
    result[id] = model
  }
  return result
}

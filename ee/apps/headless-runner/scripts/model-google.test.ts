import assert from "node:assert/strict"
import test from "node:test"
import {
  GOOGLE_SKIP_THOUGHT_SIGNATURE,
  googleModel,
  ModelError,
  sanitizeGoogleSchema,
  toGoogleContents,
} from "../src/model.js"
import type { Message } from "../src/types.js"

const tool = {
  name: "desktop",
  description: "Drive browser or computer",
  inputSchema: {
    $schema: "https://json-schema.org/draft/2020-12/schema",
    type: "object",
    additionalProperties: false,
    properties: {
      view: { type: "string", enum: ["browser", "computer"] },
      description: { type: "string" },
      target: { $ref: "#/$defs/target" },
      nullableNote: { type: ["string", "null"] },
    },
    required: ["view"],
    $defs: {
      target: { type: "string", description: "Target selector" },
    },
  },
}

const request = (extra: Partial<Parameters<ReturnType<typeof googleModel>["complete"]>[0]> = {}) => ({
  system: "You are helpful.",
  messages: [{ role: "user", text: "Open example.com" }] as Message[],
  tools: [tool],
  model: "gemini-2.5-flash",
  apiKey: "gemini-key",
  signal: new AbortController().signal,
  ...extra,
})

const recorder = (respond: (url: string, headers: Headers, body: Record<string, unknown>) => Response) => {
  const calls: { url: string; headers: Headers; body: Record<string, unknown> }[] = []
  const fetch = (async (url: string | URL | Request, init?: RequestInit) => {
    const headers = new Headers(init?.headers)
    const body = JSON.parse(String(init?.body)) as Record<string, unknown>
    calls.push({ url: String(url), headers, body })
    return respond(String(url), headers, body)
  }) as typeof globalThis.fetch
  return { calls, fetch }
}

const sse = (events: unknown[]) =>
  new Response(events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(""), {
    headers: { "content-type": "text/event-stream" },
  })

test("sanitizeGoogleSchema strips unsupported JSON Schema keys, resolves local $ref, and handles nullable types", () => {
  assert.deepEqual(sanitizeGoogleSchema(tool.inputSchema), {
    type: "object",
    properties: {
      view: { type: "string", enum: ["browser", "computer"] },
      description: { type: "string" },
      target: { type: "string", description: "Target selector" },
      nullableNote: { type: "string", nullable: true },
    },
    required: ["view"],
  })
  assert.deepEqual(sanitizeGoogleSchema({ type: "object", properties: {} }), { type: "object", properties: {} })
})

test("toGoogleContents maps media, tool calls with thought signatures, and merges tool results with returned images", () => {
  const signatures = new Map<string, string>([["call_signed", "sig-123"]])
  const contents = toGoogleContents(
    [
      {
        role: "user",
        text: "Check this",
        documents: [{ mediaType: "application/pdf", data: "PDFDATA", name: "doc.pdf" }],
        images: [{ mediaType: "image/png", data: "IMGDATA" }],
      },
      {
        role: "assistant",
        text: "Checking.",
        toolCalls: [{ id: "call_signed", name: "desktop", input: { view: "browser" } }],
      },
      {
        role: "tool",
        callId: "call_signed",
        name: "desktop",
        output: "ok",
        isError: false,
        images: [{ mediaType: "image/png", data: "SHOT" }],
      },
      {
        role: "assistant",
        text: "",
        toolCalls: [{ id: "call_unsigned", name: "mail_search", input: { query: "invoice" } }],
      },
      {
        role: "tool",
        callId: "call_unsigned",
        name: "mail_search",
        output: "boom",
        isError: true,
      },
    ],
    signatures,
  )
  assert.deepEqual(contents, [
    {
      role: "user",
      parts: [
        { inlineData: { mimeType: "application/pdf", data: "PDFDATA" } },
        { inlineData: { mimeType: "image/png", data: "IMGDATA" } },
        { text: "Check this" },
      ],
    },
    {
      role: "model",
      parts: [
        { text: "Checking." },
        { functionCall: { name: "desktop", args: { view: "browser" } }, thoughtSignature: "sig-123" },
      ],
    },
    {
      role: "user",
      parts: [
        { functionResponse: { name: "desktop", response: { result: "ok" } } },
        { text: "Images returned by desktop:" },
        { inlineData: { mimeType: "image/png", data: "SHOT" } },
      ],
    },
    {
      role: "model",
      parts: [
        {
          functionCall: { name: "mail_search", args: { query: "invoice" } },
          thoughtSignature: GOOGLE_SKIP_THOUGHT_SIGNATURE,
        },
      ],
    },
    {
      role: "user",
      parts: [{ functionResponse: { name: "mail_search", response: { error: "boom" } } }],
    },
  ])
})

test("googleModel non-streaming call sends x-goog-api-key, skips thoughts, remembers thoughtSignature, and omits empty parameters", async () => {
  const { calls, fetch } = recorder(() =>
    Response.json({
      modelVersion: "gemini-2.5-flash-001",
      candidates: [
        {
          content: {
            parts: [
              { text: "internal reasoning", thought: true },
              { text: "Opening now." },
              {
                functionCall: { name: "desktop", args: { view: "browser", description: "Open site" } },
                thoughtSignature: "sig-abc",
              },
            ],
          },
          finishReason: "STOP",
        },
      ],
      usageMetadata: {
        promptTokenCount: 100,
        cachedContentTokenCount: 40,
        candidatesTokenCount: 12,
        thoughtsTokenCount: 8,
      },
    }),
  )
  const client = googleModel({ baseUrl: "https://gateway.test/api/v1/providers/ipr_1///", maxOutputTokens: 2048, fetch })
  const step = await client.complete(
    request({
      model: "models/gemini-2.5-flash",
      tools: [tool, { name: "ping", description: "Ping", inputSchema: { type: "object", properties: {} } }],
    }),
  )
  assert.equal(calls[0]!.url, "https://gateway.test/api/v1/providers/ipr_1/models/models%2Fgemini-2.5-flash:generateContent")
  assert.equal(calls[0]!.headers.get("x-goog-api-key"), "gemini-key")
  assert.equal(calls[0]!.headers.get("authorization"), null)
  assert.deepEqual(calls[0]!.body.systemInstruction, { parts: [{ text: "You are helpful." }] })
  assert.deepEqual(calls[0]!.body.generationConfig, { maxOutputTokens: 2048 })
  const tools = calls[0]!.body.tools as Array<{ functionDeclarations: Array<Record<string, unknown>> }>
  assert.equal(tools[0]!.functionDeclarations.length, 2)
  assert.equal("parameters" in tools[0]!.functionDeclarations[0]!, true)
  assert.equal("parameters" in tools[0]!.functionDeclarations[1]!, false)
  assert.equal(step.model, "gemini-2.5-flash-001")
  assert.equal(step.text, "Opening now.")
  assert.equal(step.toolCalls.length, 1)
  assert.equal(step.toolCalls[0]!.name, "desktop")
  assert.deepEqual(step.toolCalls[0]!.input, { view: "browser", description: "Open site" })
  assert.deepEqual(step.usage, { inputTokens: 100, cachedInputTokens: 40, outputTokens: 20 })

  // Follow-up turn echoes remembered thoughtSignature back to Gemini.
  await client.complete(
    request({
      messages: [
        { role: "user", text: "Open example.com" },
        { role: "assistant", text: step.text, toolCalls: step.toolCalls },
        { role: "tool", callId: step.toolCalls[0]!.id, name: "desktop", output: "done", isError: false },
      ],
    }),
  )
  const followUpContents = calls[1]!.body.contents as Array<{ role: string; parts: Array<Record<string, unknown>> }>
  assert.equal(followUpContents[1]!.parts[1]!.thoughtSignature, "sig-abc")
})

test("googleModel streaming emits text and tool metadata, skips thought deltas, and marks MAX_TOKENS cutOff", async () => {
  const { calls, fetch } = recorder(() =>
    sse([
      {
        modelVersion: "gemini-2.5-pro-001",
        candidates: [{ content: { parts: [{ text: "secret thought", thought: true }, { text: "Hel" }] } }],
      },
      {
        candidates: [
          {
            content: {
              parts: [
                { text: "lo" },
                { functionCall: { id: "fc_1", name: "desktop", args: { view: "browser", description: "Opening page" } } },
              ],
            },
            finishReason: "MAX_TOKENS",
          },
        ],
        usageMetadata: { promptTokenCount: 20, cachedContentTokenCount: 5, candidatesTokenCount: 10, thoughtsTokenCount: 3 },
      },
    ]),
  )
  const deltas: string[] = []
  const seenTools: Array<[string, string | undefined, string | undefined]> = []
  const step = await googleModel({ baseUrl: "https://gateway.test/v1", maxOutputTokens: 100, fetch }).complete(
    request({
      onText: (delta) => deltas.push(delta),
      onTool: (name, description, view) => seenTools.push([name, description, view]),
    }),
  )
  assert.equal(calls[0]!.url, "https://gateway.test/v1/models/gemini-2.5-flash:streamGenerateContent?alt=sse")
  assert.deepEqual(deltas, ["Hel", "lo"])
  assert.deepEqual(seenTools, [["desktop", "Opening page", "browser"]])
  assert.equal(step.text, "Hello")
  assert.equal(step.model, "gemini-2.5-pro-001")
  assert.equal(step.cutOff, true)
  assert.deepEqual(step.toolCalls, [{ id: "fc_1", name: "desktop", input: { view: "browser", description: "Opening page" } }])
  assert.deepEqual(step.usage, { inputTokens: 20, cachedInputTokens: 5, outputTokens: 13 })
})

test("googleModel retries transient SSE errors and fails immediately on non-retryable SSE errors", async () => {
  const transient = recorder(() =>
    transient.calls.length === 1
      ? sse([
          { candidates: [{ content: { parts: [{ text: "Half" }] } }] },
          { error: { code: 503, status: "UNAVAILABLE", message: "Backend busy" } },
        ])
      : sse([
          { candidates: [{ content: { parts: [{ text: "Complete" }] }, finishReason: "STOP" }] },
        ]),
  )
  const written: string[] = []
  const step = await googleModel({ baseUrl: "https://gateway.test/v1", maxOutputTokens: 100, fetch: transient.fetch, sleep: async () => undefined }).complete(
    request({ onText: (delta) => written.push(delta), onReset: () => written.push("(reset)") }),
  )
  assert.equal(transient.calls.length, 2)
  assert.equal(step.text, "Complete")
  assert.deepEqual(written, ["Half", "(reset)", "Complete"])

  const fatal = recorder(() => sse([{ error: { code: 400, status: "INVALID_ARGUMENT", message: "Bad request" } }]))
  await assert.rejects(
    googleModel({ baseUrl: "https://gateway.test/v1", maxOutputTokens: 100, fetch: fatal.fetch, sleep: async () => undefined }).complete(
      request({ onText: () => undefined }),
    ),
    (error: unknown) => error instanceof ModelError && error.code === "model_failed" && !error.retryable && /Bad request/.test(error.message),
  )
  assert.equal(fatal.calls.length, 1)
})

function liveStream() {
  const encoder = new TextEncoder()
  let controller!: ReadableStreamDefaultController<Uint8Array>
  const fetch = (async (_url: string | URL | Request, init?: RequestInit) => {
    const body = new ReadableStream<Uint8Array>({ start: (opened) => void (controller = opened) })
    init?.signal?.addEventListener("abort", () => controller.error(init.signal?.reason), { once: true })
    return new Response(body, { headers: { "content-type": "text/event-stream" } })
  }) as typeof globalThis.fetch
  return {
    fetch,
    send: (event: unknown) => controller.enqueue(encoder.encode(`data: ${JSON.stringify(event)}\n\n`)),
    end: () => controller.close(),
  }
}

const settle = () => new Promise<void>((resolve) => setImmediate(resolve))

test("googleModel idle stream timeout aborts silent streams", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] })
  const silent = liveStream()
  const stalled = googleModel({ baseUrl: "https://gateway.test/v1", maxOutputTokens: 100, fetch: silent.fetch, sleep: async () => undefined }).complete(
    request({ onText: () => undefined }),
  )
  const failed = assert.rejects(stalled, (error: unknown) => error instanceof ModelError && error.code === "model_stream_interrupted")
  for (let attempt = 0; attempt < 3; attempt += 1) {
    await settle()
    t.mock.timers.tick(180_000)
    await settle()
  }
  await failed
})

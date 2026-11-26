import crypto from 'node:crypto';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import type { ToolSchema } from '@deepseek-ai/dsh-llm';
import type {
  McpToolCallResolution,
  McpToolResultContentItem,
  PendingMcpToolCall,
} from './types.js';

export const MCP_SERVER_NAME = 'dsh';
const TOKEN_HEADER = 'x-dsh-mcp-token';

/** Truncate UTF-8 text to at most `maxBytes` without splitting multi-byte code points. */
export function truncateToolOutputUtf8(text: string, maxBytes: number): string {
  if (maxBytes <= 0) return text;
  const buf = Buffer.from(text, 'utf8');
  if (buf.byteLength <= maxBytes) return text;

  const footer = `\n\n[Output truncated at ${maxBytes} bytes by dsh-agy-native; refine your query or read with offset/limit.]`;
  const footerBytes = Buffer.byteLength(footer, 'utf8');
  const target = Math.max(64, maxBytes - footerBytes);
  let end = Math.min(buf.byteLength, target);
  while (end > 0 && (buf[end]! & 0b1100_0000) === 0b1000_0000) {
    end--;
  }
  return buf.subarray(0, end).toString('utf8') + footer;
}

/** Encode arbitrary DSH tool names into safe MCP tool identifiers (`[a-zA-Z0-9_-]`). */
export function encodeMcpToolName(name: string, usedNames: Set<string>): string {
  const clean = /^[a-zA-Z0-9_-]{1,64}$/.test(name)
    ? name
    : name.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 54);
  const base = clean || 'tool';
  if (!usedNames.has(base)) {
    usedNames.add(base);
    return base;
  }
  const suffix = crypto.createHash('sha1').update(name).digest('hex').slice(0, 6);
  const stem = `${base.slice(0, 56)}_${suffix}`;
  let candidate = stem;
  for (let n = 2; usedNames.has(candidate); n++) {
    const tail = `_${n}`;
    candidate = stem.slice(0, 64 - tail.length) + tail;
  }
  usedNames.add(candidate);
  return candidate;
}

/**
 * Maximum serialized size of the session's tool declarations that `agy` will mount.
 *
 * Measured against `agy` 1.5.18 with `agy acp --stdio`: once the tool block (agy's own builtin
 * declarations plus the eager MCP declarations) passes this cap, `agy` silently drops the largest
 * declarations from `# <server> / Eager:` â€” the model then gets
 * `error (invalid_args) tool <name> is not enabled for server dsh`.
 */
export const AGY_DECLARATION_BUDGET_BYTES = 101_200;

/**
 * Bytes reserved for `agy`'s builtin declarations before the MCP ones.
 *
 * 17 builtins measured at 23,673 B; an environment with extra MCP servers also declares
 * `call_mcp_tool` (24,114 B). The reserve leaves headroom for future builtins.
 */
export const AGY_NATIVE_DECLARATION_RESERVE_BYTES = 28_000;

/** `agy` rewrites every MCP tool description with this prefix before declaring it. */
const AGY_DESCRIPTION_PREFIX = 'This is a tool from the dsh MCP server.\n';

/** `agy` injects a `toolSummary` property into every MCP tool schema (measured ~440 B). */
const AGY_INJECTED_TOOL_SUMMARY = {
  type: 'STRING',
  description:
    "Brief 2-5 word noun phrase describing the specific task. Capitalize like a sentence. Some examples: 'Directory analysis', 'Web search', 'Git status check', 'Test execution', 'Code search'.",
};

/** JSON-Schema keywords `agy`/Gemini ignore or reject when converting to a function declaration. */
const AGY_IGNORED_SCHEMA_KEYWORDS = new Set([
  '$schema',
  '$id',
  '$ref',
  'additionalProperties',
  'const',
  'default',
  'deprecated',
  'discriminator',
  'examples',
  'exclusiveMaximum',
  'exclusiveMinimum',
  'format',
  'maxItems',
  'maxLength',
  'maximum',
  'minItems',
  'minLength',
  'minimum',
  'multipleOf',
  'pattern',
  'title',
  'uniqueItems',
]);

/** Progressively tighter description caps applied only while the payload exceeds the budget. */
const DESCRIPTION_LIMITS = [2_000, 1_600, 1_200, 1_000, 800, 700, 600, 500, 450, 400, 350, 300, 250, 200, 160, 120, 100, 80, 60, 40];

/** Truncate a description to `limit` UTF-16 code units, never splitting a surrogate pair. */
export function truncateDescription(text: string, limit: number): string {
  if (!Number.isFinite(limit) || limit <= 0 || text.length <= limit) return text;
  const tail = '...';
  if (limit <= tail.length) return text.slice(0, limit);
  let cut = text.slice(0, limit - tail.length);
  // Never end on a lone high surrogate (would render as U+FFFD).
  while (cut.length > 0 && /[\uD800-\uDBFF]/.test(cut.slice(-1))) {
    cut = cut.slice(0, -1);
  }
  const space = cut.lastIndexOf(' ');
  if (space > cut.length * 0.6) cut = cut.slice(0, space);
  return `${cut.trimEnd()}${tail}`;
}

/**
 * Schema containers whose keys are user-defined identifiers, never JSON-Schema keywords.
 *
 * `glob` declares a `pattern` parameter and `mem_save` a `title` parameter: treating those map keys
 * as keywords deletes real tool arguments from the advertised schema.
 */
const SCHEMA_MAP_KEYWORDS = new Set([
  'properties',
  'patternProperties',
  '$defs',
  'definitions',
  'dependentSchemas',
]);

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value);
}

/**
 * Walk a JSON schema transforming only schema objects.
 *
 * Map-valued containers are traversed by value: their keys (tool parameter / definition names) are
 * copied verbatim and only each entry's schema is transformed.
 */
function transformSchema(
  node: unknown,
  transform: (schema: Record<string, unknown>) => Record<string, unknown>,
): unknown {
  if (Array.isArray(node)) return node.map((item) => transformSchema(item, transform));
  if (!isPlainObject(node)) return node;
  const out: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(node)) {
    if (SCHEMA_MAP_KEYWORDS.has(key) && isPlainObject(value)) {
      const mapped: Record<string, unknown> = {};
      for (const [name, schema] of Object.entries(value)) {
        mapped[name] = transformSchema(schema, transform);
      }
      out[key] = mapped;
      continue;
    }
    out[key] = transformSchema(value, transform);
  }
  return transform(out);
}

/** Deep-copy a JSON schema without the keywords `agy` ignores or rejects. */
export function stripAgyUnsupportedSchemaKeywords(parameters: unknown): Record<string, unknown> {
  const stripped = transformSchema(parameters ?? {}, (schema) => {
    const out: Record<string, unknown> = {};
    for (const [key, value] of Object.entries(schema)) {
      if (AGY_IGNORED_SCHEMA_KEYWORDS.has(key)) continue;
      out[key] = value;
    }
    if (Array.isArray(out.required) && out.required.length === 0) delete out.required;
    return out;
  });
  return isPlainObject(stripped) ? stripped : {};
}

/** Cap every property description inside a schema, keeping the argument contract intact. */
function capSchemaDescriptions(parameters: Record<string, unknown>, limit: number): Record<string, unknown> {
  const capped = transformSchema(parameters, (schema) => {
    if (typeof schema.description !== 'string') return schema;
    return { ...schema, description: truncateDescription(schema.description, limit) };
  });
  return isPlainObject(capped) ? capped : {};
}

function upperCaseSchemaTypes(node: unknown): unknown {
  return transformSchema(node, (schema) => {
    if (typeof schema.type !== 'string') return schema;
    return { ...schema, type: schema.type.toUpperCase() };
  });
}

/**
 * Estimate the declaration `agy` builds for one MCP tool: encoded name, prefixed description,
 * upper-cased schema types and the injected `toolSummary` property.
 */
export function estimateAgyDeclarationBytes(tool: ToolSchema): number {
  const parameters = upperCaseSchemaTypes(
    stripAgyUnsupportedSchemaKeywords(tool.parameters ?? { type: 'object', properties: {} }),
  ) as Record<string, unknown>;
  const properties = (parameters.properties ?? {}) as Record<string, unknown>;
  const required = Array.isArray(parameters.required) ? parameters.required : [];
  const description = `${AGY_DESCRIPTION_PREFIX}${tool.description ?? ''}`;
  const declaration = {
    name: `mcp_${MCP_SERVER_NAME}_${encodeMcpToolName(tool.name, new Set())}`,
    description,
    parameters: {
      ...parameters,
      properties: { ...properties, toolSummary: AGY_INJECTED_TOOL_SUMMARY },
      required: [...required, 'toolSummary'],
    },
  };
  return Buffer.byteLength(JSON.stringify(declaration), 'utf8');
}

export interface CompactToolSchemasOptions {
  /** Total declaration bytes available for the MCP tools (defaults to the budget minus the reserve). */
  totalBudgetBytes?: number;
}

/**
 * Shrink the tool schemas advertised over MCP so `agy` keeps every one of them mounted.
 *
 * The payload is returned untouched while it fits; otherwise JSON-Schema keywords `agy` ignores are
 * stripped and the longest descriptions are progressively truncated until the estimated
 * declaration payload fits. Only description strings change â€” names, properties and `required`
 * stay intact, so `tools/call` still maps back to the original `ToolSchema`.
 */
export function compactMcpToolSchemas(
  tools: readonly ToolSchema[],
  opts: CompactToolSchemasOptions = {},
): ToolSchema[] {
  const budget =
    opts.totalBudgetBytes ?? AGY_DECLARATION_BUDGET_BYTES - AGY_NATIVE_DECLARATION_RESERVE_BYTES;
  const total = (candidate: readonly ToolSchema[]) =>
    candidate.reduce((sum, tool) => sum + estimateAgyDeclarationBytes(tool), 0);

  // Nothing to do while agy can mount the payload as-is: keep every description intact.
  if (total(tools) <= budget) return tools.map((tool) => ({ ...tool }));

  const normalized: ToolSchema[] = tools.map((tool) => ({
    ...tool,
    parameters: stripAgyUnsupportedSchemaKeywords(tool.parameters ?? { type: 'object', properties: {} }),
  }));
  if (total(normalized) <= budget) return normalized;

  let best = normalized;
  for (const limit of DESCRIPTION_LIMITS) {
    const propertyLimit = Math.max(40, Math.min(240, Math.round(limit / 3)));
    const candidate = normalized.map((tool) => ({
      ...tool,
      description: truncateDescription(tool.description ?? '', limit),
      parameters: capSchemaDescriptions(
        tool.parameters as Record<string, unknown>,
        propertyLimit,
      ),
    }));
    best = candidate;
    if (total(candidate) <= budget) return candidate;
  }
  return best;
}

/** Compute a deterministic fingerprint over active tool schemas so we detect schema changes. */
export function computeToolsFingerprint(tools: readonly ToolSchema[] | undefined): string {
  if (!tools || tools.length === 0) return 'none';
  const hash = crypto.createHash('sha256');
  for (const tool of tools) {
    hash.update(tool.name);
    hash.update('\0');
    hash.update(tool.description ?? '');
    hash.update('\0');
    hash.update(JSON.stringify(tool.parameters ?? {}));
    hash.update('\n');
  }
  return hash.digest('hex').slice(0, 24);
}

/** Strip `agy`-injected `toolSummary` unless the DSH tool explicitly declared it. */
export function sanitizeMcpToolArguments(
  rawArgs: unknown,
  schema: ToolSchema | undefined,
): Record<string, unknown> {
  if (!rawArgs || typeof rawArgs !== 'object' || Array.isArray(rawArgs)) {
    return {};
  }
  const copy: Record<string, unknown> = { ...(rawArgs as Record<string, unknown>) };
  if ('toolSummary' in copy) {
    const props = schema?.parameters?.properties;
    const declaresToolSummary =
      props !== null &&
      typeof props === 'object' &&
      !Array.isArray(props) &&
      Object.prototype.hasOwnProperty.call(props, 'toolSummary');
    if (!declaresToolSummary) {
      delete copy.toolSummary;
    }
  }
  return copy;
}

interface JsonRpcRequest {
  jsonrpc?: string;
  id?: string | number | null;
  method?: string;
  params?: Record<string, unknown>;
}

/** Per-ACP-session tool registration handle on the shared loopback MCP server. */
export class McpSessionEndpoint {
  readonly token: string;
  readonly path = `/mcp/${crypto.randomUUID()}`;
  readonly #url: string;
  readonly #maxToolOutputBytes: number;
  readonly #batchWindowMs: number;
  readonly #onDispose: () => void;

  #tools: readonly ToolSchema[] = [];
  #mcpToDsh = new Map<string, ToolSchema>();
  #advertised = new Map<
    string,
    { name: string; description: string; inputSchema: Record<string, unknown> }
  >();
  #callSeq = 0;

  readonly #pendingById = new Map<string, PendingMcpToolCall>();
  readonly #dispatchedIds = new Set<string>();
  #stagingBatch: PendingMcpToolCall[] = [];
  #batchTimer?: NodeJS.Timeout;
  #batchListeners: Array<(batch: PendingMcpToolCall[]) => void> = [];

  constructor(opts: {
    token: string;
    url: string;
    maxToolOutputBytes: number;
    batchWindowMs: number;
    onDispose: () => void;
  }) {
    this.token = opts.token;
    this.#url = opts.url;
    this.#maxToolOutputBytes = opts.maxToolOutputBytes;
    this.#batchWindowMs = opts.batchWindowMs;
    this.#onDispose = opts.onDispose;
  }

  /** ACP `session/new` / `session/load` MCP server descriptor (loopback HTTP). */
  toAcpMcpServerConfig(): {
    type: 'http';
    name: string;
    url: string;
    headers: Array<{ name: string; value: string }>;
  } {
    return {
      type: 'http',
      name: MCP_SERVER_NAME,
      url: new URL(this.path, this.#url).href,
      headers: [{ name: TOKEN_HEADER, value: this.token }],
    };
  }

  setTools(tools: readonly ToolSchema[] | undefined): void {
    this.#tools = tools ?? [];
    this.#mcpToDsh.clear();
    this.#advertised.clear();

    const used = new Set<string>();
    for (const tool of this.#tools) {
      const mcpName = encodeMcpToolName(tool.name, used);
      this.#mcpToDsh.set(mcpName, tool);
    }

    // `agy` silently drops the largest declarations once its per-session tool budget is exceeded,
    // so advertise a payload it can mount in full. `tools/call` keeps resolving through `#mcpToDsh`,
    // preserving the round-trip to the original DSH schema.
    const compacted = compactMcpToolSchemas(this.#tools);
    compacted.forEach((schema, index) => {
      const mcpName = [...this.#mcpToDsh.keys()][index];
      if (!mcpName) return;
      this.#advertised.set(mcpName, {
        name: mcpName,
        description: schema.description ?? '',
        inputSchema: (schema.parameters ?? { type: 'object', properties: {} }) as Record<
          string,
          unknown
        >,
      });
    });
  }

  get hasTools(): boolean {
    return this.#tools.length > 0;
  }

  /** Encoded names as advertised by this endpoint in MCP tools/list. */
  get bridgeToolNames(): string[] {
    return [...this.#mcpToDsh.keys()];
  }

  get pendingCount(): number {
    return this.#pendingById.size;
  }

  getPendingCalls(): PendingMcpToolCall[] {
    return [...this.#pendingById.values()];
  }

  /** IDs of pending tool calls that have already been flushed to DSH (excludes staged stragglers). */
  getDispatchedCallIds(): Set<string> {
    return new Set(this.#dispatchedIds);
  }

  getPendingCall(toolCallId: string): PendingMcpToolCall | undefined {
    return this.#pendingById.get(toolCallId);
  }

  /** Check whether an ACP `session/request_permission` tool request belongs to our DSH bridge. */
  isAllowedPermissionRequest(toolName?: string, rawInput?: Record<string, unknown>): boolean {
    const prefix = `mcp_${MCP_SERVER_NAME}_`;
    if (toolName?.startsWith(prefix)) return this.#mcpToDsh.has(toolName.slice(prefix.length));
    // Only the ACP MCP dispatcher takes server/tool routing fields as input.
    if (toolName !== 'call_mcp_tool') return false;
    const serverName =
      (rawInput?.ServerName as string | undefined) ??
      (rawInput?.serverName as string | undefined) ??
      (rawInput?.server_name as string | undefined);
    const innerTool =
      (rawInput?.ToolName as string | undefined) ??
      (rawInput?.toolName as string | undefined) ??
      (rawInput?.tool_name as string | undefined);
    if (serverName === MCP_SERVER_NAME && innerTool && this.#mcpToDsh.has(innerTool)) {
      return true;
    }
    return false;
  }

  /** Wait for the next coalesced batch of MCP tool calls during an active prompt turn. */
  onNextBatch(listener: (batch: PendingMcpToolCall[]) => void): () => void {
    this.#batchListeners.push(listener);
    if (this.#stagingBatch.length > 0 && !this.#batchTimer) {
      queueMicrotask(() => this.#flushBatch());
    }
    return () => {
      const idx = this.#batchListeners.indexOf(listener);
      if (idx >= 0) this.#batchListeners.splice(idx, 1);
    };
  }

  /** Resolve one suspended MCP tool call with DSH's `ToolResultMessage` content (text and/or images). */
  resolveToolCall(toolCallId: string, result: McpToolCallResolution): boolean {
    const pending = this.#pendingById.get(toolCallId);
    if (!pending) return false;
    this.#pendingById.delete(toolCallId);
    this.#dispatchedIds.delete(toolCallId);
    const rawItems: readonly McpToolResultContentItem[] =
      result.content && result.content.length > 0
        ? result.content
        : [{ type: 'text', text: result.text ?? '' }];
    const content: McpToolResultContentItem[] = rawItems.map((item) =>
      item.type === 'text'
        ? { type: 'text', text: truncateToolOutputUtf8(item.text, this.#maxToolOutputBytes) }
        : item,
    );
    pending.resolve({
      content,
      isError: result.isError,
    });
    return true;
  }

  /** Cancel all suspended MCP tool calls (e.g. on user abort or session teardown). */
  cancelAllPending(reason = 'Cancelled'): void {
    if (this.#batchTimer) {
      clearTimeout(this.#batchTimer);
      this.#batchTimer = undefined;
    }
    this.#stagingBatch = [];
    this.#dispatchedIds.clear();
    for (const pending of this.#pendingById.values()) {
      pending.cancel(reason);
    }
    this.#pendingById.clear();
  }

  dispose(): void {
    this.cancelAllPending('MCP endpoint disposed');
    this.#batchListeners = [];
    this.#onDispose();
  }

  /** Handle one JSON-RPC message sent by `agy` over Streamable HTTP. */
  handleRpc(msg: JsonRpcRequest, res: http.ServerResponse): void {
    if (msg.id === undefined || msg.id === null) {
      res.writeHead(202).end();
      return;
    }

    const sendResult = (result: unknown) => {
      if (res.writableEnded) return;
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ jsonrpc: '2.0', id: msg.id, result }));
    };

    const sendError = (code: number, message: string) => {
      if (res.writableEnded) return;
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ jsonrpc: '2.0', id: msg.id, error: { code, message } }));
    };

    if (msg.method === 'initialize') {
      const requestedVersion =
        typeof msg.params?.protocolVersion === 'string'
          ? msg.params.protocolVersion
          : '2025-03-26';
      sendResult({
        protocolVersion: requestedVersion,
        capabilities: { tools: {} },
        serverInfo: { name: MCP_SERVER_NAME, version: '0.2.1' },
      });
      return;
    }

    if (msg.method === 'ping') {
      sendResult({});
      return;
    }

    if (msg.method === 'tools/list') {
      sendResult({ tools: [...this.#advertised.values()] });
      return;
    }

    if (msg.method === 'tools/call') {
      const mcpToolName = typeof msg.params?.name === 'string' ? msg.params.name : '';
      const schema = this.#mcpToDsh.get(mcpToolName);
      if (!schema) {
        sendResult({
          content: [{ type: 'text', text: `Unknown tool: ${mcpToolName}` }],
          isError: true,
        });
        return;
      }

      const sanitizedArgs = sanitizeMcpToolArguments(msg.params?.arguments, schema);
      const argumentsJson = JSON.stringify(sanitizedArgs);
      const toolCallId = `agy_call_${++this.#callSeq}_${crypto.randomBytes(4).toString('hex')}`;

      let settled = false;
      const pending: PendingMcpToolCall = {
        toolCallId,
        toolName: schema.name,
        argumentsJson,
        receivedAt: Date.now(),
        resolve: ({ content, text, isError }) => {
          if (settled) return;
          settled = true;
          this.#pendingById.delete(toolCallId);
          this.#dispatchedIds.delete(toolCallId);
          const items: readonly McpToolResultContentItem[] =
            content && content.length > 0 ? content : [{ type: 'text', text: text ?? '' }];
          sendResult({
            content: items,
            ...(isError ? { isError: true } : {}),
          });
        },
        cancel: (reason = 'Tool execution cancelled') => {
          if (settled) return;
          settled = true;
          this.#pendingById.delete(toolCallId);
          this.#dispatchedIds.delete(toolCallId);
          sendError(-32800, reason);
        },
      };

      res.on('close', () => {
        if (!settled) {
          settled = true;
          this.#pendingById.delete(toolCallId);
          this.#dispatchedIds.delete(toolCallId);
        }
      });

      this.#pendingById.set(toolCallId, pending);
      this.#enqueueForBatch(pending);
      return;
    }

    sendError(-32601, `Unsupported MCP method: ${String(msg.method)}`);
  }

  #enqueueForBatch(call: PendingMcpToolCall): void {
    this.#stagingBatch.push(call);
    if (this.#batchWindowMs <= 0) {
      this.#flushBatch();
      return;
    }
    if (!this.#batchTimer) {
      this.#batchTimer = setTimeout(() => {
        this.#batchTimer = undefined;
        this.#flushBatch();
      }, this.#batchWindowMs);
    }
  }

  #flushBatch(): void {
    if (this.#stagingBatch.length === 0 || this.#batchListeners.length === 0) return;
    const batch = this.#stagingBatch.filter((call) => this.#pendingById.has(call.toolCallId));
    this.#stagingBatch = [];
    if (batch.length === 0) return;
    for (const call of batch) {
      this.#dispatchedIds.add(call.toolCallId);
    }
    for (const listener of [...this.#batchListeners]) {
      listener(batch);
    }
  }
}

/**
 * Shared loopback Streamable-HTTP MCP bridge bound exclusively to `127.0.0.1:0`.
 */
export class LoopbackMcpBridge {
  #server?: http.Server;
  #url?: string;
  #listenPromise?: Promise<string>;
  readonly #endpoints = new Map<string, McpSessionEndpoint>();

  async ensureStarted(): Promise<string> {
    if (this.#url) return this.#url;
    if (this.#listenPromise) return this.#listenPromise;

    this.#listenPromise = new Promise<string>((resolve, reject) => {
      const server = http.createServer((req, res) => {
        this.#handleHttpRequest(req, res);
      });
      server.once('error', reject);
      server.listen(0, '127.0.0.1', () => {
        server.removeListener('error', reject);
        const addr = server.address() as AddressInfo;
        this.#server = server;
        this.#url = `http://127.0.0.1:${addr.port}/mcp`;
        server.unref();
        resolve(this.#url);
      });
    });

    return this.#listenPromise;
  }

  async createSessionEndpoint(opts: {
    maxToolOutputBytes: number;
    batchWindowMs: number;
  }): Promise<McpSessionEndpoint> {
    const url = await this.ensureStarted();
    const token = crypto.randomBytes(24).toString('hex');
    const endpoint = new McpSessionEndpoint({
      token,
      url,
      maxToolOutputBytes: opts.maxToolOutputBytes,
      batchWindowMs: opts.batchWindowMs,
      onDispose: () => {
        this.#endpoints.delete(token);
      },
    });
    this.#endpoints.set(token, endpoint);
    return endpoint;
  }

  async close(): Promise<void> {
    for (const endpoint of this.#endpoints.values()) {
      endpoint.dispose();
    }
    this.#endpoints.clear();
    const srv = this.#server;
    this.#server = undefined;
    this.#url = undefined;
    this.#listenPromise = undefined;
    if (srv) {
      await new Promise<void>((resolve) => srv.close(() => resolve()));
    }
  }

  #handleHttpRequest(req: http.IncomingMessage, res: http.ServerResponse): void {
    const rawToken = req.headers[TOKEN_HEADER];
    const token = Array.isArray(rawToken) ? rawToken[0] : rawToken;
    const endpoint = token ? this.#endpoints.get(token) : undefined;
    if (!endpoint || req.url !== endpoint.path) {
      res.writeHead(401, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ error: 'Unauthorized MCP session token' }));
      return;
    }

    if (req.method === 'DELETE') {
      res.writeHead(200).end();
      return;
    }

    if (req.method === 'GET') {
      res.writeHead(405, { allow: 'POST, DELETE' }).end();
      return;
    }

    if (req.method !== 'POST') {
      res.writeHead(405, { allow: 'POST, DELETE' }).end();
      return;
    }

    const chunks: Buffer[] = [];
    req.on('data', (chunk: Buffer) => chunks.push(chunk));
    req.on('end', () => {
      if (this.#endpoints.get(endpoint.token) !== endpoint) {
        res.writeHead(401).end();
        return;
      }
      try {
        const body = Buffer.concat(chunks).toString('utf8');
        const parsed = JSON.parse(body) as JsonRpcRequest | JsonRpcRequest[];
        if (Array.isArray(parsed)) {
          // Handle JSON-RPC batch (rare, usually notifications + single request)
          const firstWithId = parsed.find((item) => item.id !== undefined && item.id !== null);
          if (!firstWithId) {
            res.writeHead(202).end();
            return;
          }
          endpoint.handleRpc(firstWithId, res);
          return;
        }
        endpoint.handleRpc(parsed, res);
      } catch (err) {
        res.writeHead(400, { 'content-type': 'application/json' });
        res.end(
          JSON.stringify({
            jsonrpc: '2.0',
            id: null,
            error: { code: -32700, message: `Invalid JSON: ${String(err)}` },
          }),
        );
      }
    });
  }
}

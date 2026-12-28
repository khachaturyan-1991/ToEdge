import type {
  AnalyticsSnapshot,
  CalibrationPreview,
  EffectiveScriptPayload,
  ExportSnapshot,
  HistoryRow,
  PreflightSnapshot,
  RunDetail,
  SdkOverview,
  SdkStatus,
  VendorSummary,
  Workspace,
} from "@/lib/types"

const BASE = "/api/v1"

/** Every mutating request carries this header; the server rejects cross-site requests without it. */
const CLIENT_HEADERS = { "X-ToEdge-Client": "web" }

export class ApiError extends Error {
  readonly status: number

  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function parseError(res: Response): Promise<ApiError> {
  let message = `${res.status} ${res.statusText}`
  try {
    const body = await res.json()
    if (typeof body?.detail === "string") message = body.detail
  } catch {
    // non-JSON error body: keep the status text
  }
  return new ApiError(res.status, message)
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const method = (init.method ?? "GET").toUpperCase()
  const headers = new Headers(init.headers)
  if (method !== "GET") Object.entries(CLIENT_HEADERS).forEach(([k, v]) => headers.set(k, v))
  if (init.body && typeof init.body === "string") headers.set("Content-Type", "application/json")
  const res = await fetch(`${BASE}${path}`, { ...init, headers })
  if (!res.ok) throw await parseError(res)
  return (await res.json()) as T
}

export type UploadProgress = (fraction: number) => void

/** Upload with progress reporting (fetch cannot report upload progress, XHR can). */
function upload<T>(method: string, path: string, body: Blob | FormData, onProgress?: UploadProgress): Promise<T> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open(method, `${BASE}${path}`)
    Object.entries(CLIENT_HEADERS).forEach(([k, v]) => xhr.setRequestHeader(k, v))
    if (body instanceof Blob) xhr.setRequestHeader("Content-Type", "application/octet-stream")
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) onProgress?.(e.loaded / e.total)
    }
    xhr.onload = () => {
      let parsed: unknown = null
      try {
        parsed = JSON.parse(xhr.responseText)
      } catch {
        parsed = null
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(parsed as T)
      else {
        const detail = (parsed as { detail?: unknown })?.detail
        reject(new ApiError(xhr.status, typeof detail === "string" ? detail : `Upload failed (${xhr.status})`))
      }
    }
    xhr.onerror = () => reject(new ApiError(0, "Network error during upload."))
    xhr.send(body)
  })
}

const enc = encodeURIComponent

export const api = {
  vendors: () => request<VendorSummary[]>("/vendors"),
  workspace: (slug: string) => request<Workspace>(`/vendors/${enc(slug)}/workspace`),
  updateField: (slug: string, key: string, value: unknown) =>
    request<Workspace>(`/vendors/${enc(slug)}/config`, { method: "PATCH", body: JSON.stringify({ key, value }) }),
  uploadModel: (slug: string, file: File, simplify: boolean, onProgress?: UploadProgress) =>
    upload<{
      result: { model_path: string; model_error: string | null; applied_defaults: Record<string, unknown>; simplify_warning?: string | null }
      workspace: Workspace
    }>(
      "PUT",
      `/vendors/${enc(slug)}/model?filename=${enc(file.name)}&simplify=${simplify}`,
      file,
      onProgress,
    ),
  clearModel: (slug: string) =>
    request<Workspace>(`/vendors/${enc(slug)}/model`, { method: "DELETE" }),
  uploadCalibration: (slug: string, files: File[], onProgress?: UploadProgress) => {
    const form = new FormData()
    files.forEach((f) => form.append("files", f, f.name))
    return upload<{ processed: number; workspace: Workspace }>("POST", `/vendors/${enc(slug)}/calibration`, form, onProgress)
  },
  clearCalibration: (slug: string) =>
    request<Workspace>(`/vendors/${enc(slug)}/calibration`, { method: "DELETE" }),
  calibrationPreview: (slug: string, sampleIndex = 0) =>
    request<{ preview: CalibrationPreview | null }>(`/vendors/${enc(slug)}/calibration/preview?sample_index=${sampleIndex}`),

  effectiveScript: (slug: string) => request<EffectiveScriptPayload>(`/vendors/${enc(slug)}/effective-script`),
  effectiveScriptDownloadUrl: (slug: string) => `${BASE}/vendors/${enc(slug)}/effective-script/download`,
  recipeDownloadUrl: (slug: string) => `${BASE}/vendors/${enc(slug)}/recipe`,
  importRecipe: (slug: string, file: File) => {
    const form = new FormData()
    form.append("file", file, file.name)
    return upload<Workspace>("POST", `/vendors/${enc(slug)}/recipe`, form)
  },
  uploadScript: (slug: string, file: File, key = "optimize.model_script", onProgress?: UploadProgress) =>
    upload<{ script: EffectiveScriptPayload; workspace: Workspace }>(
      "PUT",
      `/vendors/${enc(slug)}/script?filename=${enc(file.name)}&key=${enc(key)}`,
      file,
      onProgress,
    ),
  scriptContent: (slug: string, key: string) =>
    request<{ key: string; filename: string | null; path: string; content: string; exists: boolean }>(
      `/vendors/${enc(slug)}/script/content?key=${enc(key)}`,
    ),
  clearScript: (slug: string, key: string) =>
    request<{ workspace: Workspace }>(`/vendors/${enc(slug)}/script?key=${enc(key)}`, { method: "DELETE" }),

  preflight: (slug: string, refresh = false) =>
    request<PreflightSnapshot>(`/vendors/${enc(slug)}/preflight?refresh=${refresh}`),

  analytics: (slug: string) => request<AnalyticsSnapshot>(`/vendors/${enc(slug)}/analytics`),
  startAnalytics: (slug: string) => request<AnalyticsSnapshot>(`/vendors/${enc(slug)}/analytics`, { method: "POST" }),
  cancelAnalytics: (slug: string) =>
    request<AnalyticsSnapshot>(`/vendors/${enc(slug)}/analytics/cancel`, { method: "POST" }),
  applyAnalyticsSuggestion: (slug: string, target_key: string, lines: string[]) =>
    request<{ workspace: Workspace; analytics: AnalyticsSnapshot }>(
      `/vendors/${enc(slug)}/analytics/apply-suggestion`,
      { method: "POST", body: JSON.stringify({ target_key, lines }) },
    ),

  exportStatus: (slug: string) => request<ExportSnapshot>(`/vendors/${enc(slug)}/export`),
  startExport: (slug: string) => request<ExportSnapshot>(`/vendors/${enc(slug)}/export`, { method: "POST" }),
  cancelExport: (slug: string) =>
    request<{ message: string; export: ExportSnapshot }>(`/vendors/${enc(slug)}/export/cancel`, { method: "POST" }),

  history: (vendor: string, q: string) => {
    const params = new URLSearchParams()
    if (vendor && vendor !== "all") params.set("vendor", vendor)
    if (q.trim()) params.set("q", q.trim())
    return request<HistoryRow[]>(`/history?${params}`)
  },
  historyRun: (runId: string) => request<RunDetail>(`/history/${enc(runId)}`),
  deleteHistory: (ids: string[], deleteFiles: boolean) =>
    request<{ deleted: number }>("/history/delete", {
      method: "POST",
      body: JSON.stringify({ ids, delete_files: deleteFiles }),
    }),
  historyRecipeUrl: (runId: string) => `${BASE}/history/${enc(runId)}/recipe`,
  downloadUrl: (runId: string, includeRecipe = false) =>
    `${BASE}/history/${enc(runId)}/download${includeRecipe ? "?include_recipe=true" : ""}`,

  sdks: () => request<SdkOverview>("/sdks"),
  uploadSdkPackage: (slug: string, file: File, onProgress?: UploadProgress) =>
    upload<{ sdk: SdkStatus }>("PUT", `/sdks/${enc(slug)}/package?filename=${enc(file.name)}`, file, onProgress),
  buildSdk: (slug: string, version?: string) =>
    request<SdkStatus>(`/sdks/${enc(slug)}/build`, {
      method: "POST",
      ...(version ? { body: JSON.stringify({ version }) } : {}),
    }),
  cancelSdkBuild: (slug: string) => request<SdkStatus>(`/sdks/${enc(slug)}/build/cancel`, { method: "POST" }),
  removeSdkVersion: (slug: string, version: string) =>
    request<{ removed: string[]; sdk: SdkStatus }>(`/sdks/${enc(slug)}/versions/${enc(version)}`, { method: "DELETE" }),
  setSdkToken: (slug: string, token: string) =>
    request<{ ok: boolean }>(`/sdks/${enc(slug)}/token`, { method: "POST", body: JSON.stringify({ token }) }),
}

export function errorMessage(err: unknown): string {
  if (err instanceof Error) return err.message
  return String(err)
}

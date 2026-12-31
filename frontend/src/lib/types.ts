// Shapes returned by the Python API (`app/api/v1.py`). Keep in sync with `workspace_payload`.

export type VendorSummary = {
  slug: string
  title: string
  name: string
  description: string
  icon: string
  enabled: boolean
  ready: boolean
  installed_versions: string[]
  busy: boolean
}

export type FieldType = "text" | "number" | "select" | "slider" | "checkbox" | "folder" | "file" | "analytics_panel"

export type FieldOption = { value: string | number | boolean; label: string }

export type ConfigField = {
  key: string
  label: string
  type: FieldType
  help: string
  section: string
  advanced: boolean
  required: boolean
  options: FieldOption[]
  min: number | null
  max: number | null
  step: number | null
  level_labels: Record<string, string>
  accept: string | null
  placeholder?: string | null
  checked_value?: unknown
  unchecked_value?: unknown
  value: unknown
  /** Template default for this field; `modified` is true when `value` differs from it. */
  default: unknown
  modified: boolean
  visible: boolean
  disabled?: boolean
  warning: string | null
}

export type TensorInput = {
  name: string
  shape: (number | string | null)[] | null
  dtype: string
  dynamic_batch?: boolean
}

export type ExportMetrics = {
  fps: number | null
  latency_ms: number | null
  source: string | null
  label: string
  fallback_warning: string | null
  scope_note: string | null
}

export type ExportStatus = "idle" | "running" | "completed" | "failed" | "cancelled" | "unknown"

export type ExportSnapshot = {
  status: ExportStatus
  run_id: string | null
  logs: string
  error: string | null
  orphaned: boolean
  calibration_source?: string | null
  is_synthetic?: boolean
  calibration_warning?: string | null
  metrics: ExportMetrics | null
  /** Unix seconds; null when unknown. */
  started_at: number | null
  finished_at: number | null
  model_name: string | null
}

export type Workspace = {
  vendor: {
    slug: string
    title: string
    name: string
    description: string
    icon: string
    supports_analytics: boolean
    supports_preflight: boolean
    uses_local_calibration: boolean
  }
  sdk: { version: string; options: string[]; installed: string[]; image: string; notice: string | null }
  load_warning: string | null
  model: { path: string | null; inputs: TensorInput[]; error: string | null }
  calibration: {
    source: string
    summary: string
    image_count: number
    stats?: { mean_rgb: number[]; std_rgb: number[] } | null
  }
  fields: ConfigField[]
  advanced_modified: number
  readiness: { ready: boolean; reason: string | null }
  busy: boolean
  export: ExportSnapshot
}

export type HistoryRow = {
  id: string
  created_at: string
  vendor_slug: string
  vendor_name: string
  original_model_name: string
  model_sha256?: string | null
  io_details: string
  settings_summary: string
  status: string
  artifact_name: string
  artifact_paths: string[]
  fps: number | null
  latency_ms: number | null
  metric_source: string | null
  metric_meta: Record<string, unknown> | null
  calibration_source: string | null
  is_synthetic?: boolean
  calibration_warning?: string | null
  has_recipe?: boolean
}

export type RunArtifact = { filename: string; size: number | null; sha256: string | null; available: boolean }

export type RunDetail = HistoryRow & {
  provenance: { label: string; fallback_warning: string | null; scope_note: string | null }
  artifacts: RunArtifact[]
}

export type BuildSnapshot = { tag: string; status: string; error: string | null; logs: string }

export type SdkStatus = {
  slug: string
  title: string
  subtitle: string
  icon: string
  repo: string
  ready: boolean
  installed_versions: string[]
  available_versions?: string[]
  default_version?: string | null
  package: { required: boolean; extension: string | null; detected: string | null }
  next_build_tag: string | null
  build: BuildSnapshot | null
  supports_token: boolean
}

export type SdkOverview = {
  environment: { docker_error: string | null; free_disk_gb: number | null }
  sdks: SdkStatus[]
}

export type CalibrationPreview = {
  original_data_uri: string
  preprocessed_data_uri: string
  original_meta: { filename: string; shape: string; dtype: string; value_range: string }
  preprocessed_meta: {
    shape: string
    dtype: string
    value_range: string
    tensor_dtype?: string
    tensor_min?: number
    tensor_max?: number
    tensor_value_range?: string
    normalization_preset?: string
    resize_strategy: string
    interpolation: string
    pad_value: number
    pad_position: string
    color_format: string
  }
  sample_index: number
  total_images: number
}

export type EffectiveScriptPayload = {
  uploaded_text: string
  effective_text: string
  compile_script: string
  changed: boolean
  filename: string
  error?: string
}

export type PreflightResult = {
  python_version?: string
  hailo_sdk_version?: string | null
  tensorflow_version?: string | null
  arch?: string
  ram_total_gb?: number
  ram_available_gb?: number
  tf_gpus?: string[]
  gpu_available?: boolean
  execution_mode?: string
  warnings?: string[]
}

export type EffectiveSettingsResult = {
  requested_optimization_level: number
  effective_optimization_level: number
  execution_mode: string
  dataset_size: number | null
  differs: boolean
  reasons: string[]
}

export type PreflightSnapshot = {
  preflight: PreflightResult | null
  effective_settings: EffectiveSettingsResult | null
}

export type AnalyticsSummary = {
  model_name?: string
  generated_at?: string
  data_count?: number
  requested_data_count?: number
  effective_data_count?: number
  available_samples?: number
  dataset_source?: string
  is_synthetic?: boolean
  is_limited_diagnostic?: boolean
  diagnostic_warnings?: string[]
  batch_size?: number
  report_file?: string
  low_snr_threshold_db?: number
  low_snr_layers?: { name: string; snr_db: number; worst_output?: string; layer_type?: string }[]
  analyzed_layers?: number
  total_layers?: number
  coverage_status?: "unavailable" | "partial" | "complete"
  note?: string
}

export type AnalyticsSnapshot = {
  supported: boolean
  is_running: boolean
  is_busy: boolean
  status: string
  error: string | null
  logs: string
  analytics_image_ready: boolean
  requirement_label: string
  report_exists: boolean
  report_url: string
  summary: AnalyticsSummary | null
  is_stale: boolean
  stale_reasons: string[]
  suggestion: { target_key?: string; lines?: string[]; note?: string | null }
}

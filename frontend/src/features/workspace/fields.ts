import type { ConfigField, Workspace } from "@/lib/types"

export type OnFieldChange = (key: string, value: unknown) => void

/** The chip selector of each vendor, promoted from the settings into the page header. */
const HEADER_TARGET_KEYS = new Set(["target.soc", "hardware.hw_arch", "target.npu", "target.device"])

export type WorkspaceFields = {
  /** Selects shown next to the page title: the chip and, where offered, its runtime profile. */
  header: ConfigField[]
  target: ConfigField[]
  preprocessing: ConfigField[]
  analytics: ConfigField[]
  output: ConfigField[]
  /** Everything without a dedicated place, including all advanced settings. */
  other: ConfigField[]
}

/** Assign every field to exactly one place on the page; the first matching rule wins. */
export function groupWorkspaceFields(ws: Workspace): WorkspaceFields {
  const isSelect = (f: ConfigField) => f.visible && f.type === "select"
  const header = [
    ws.fields.find((f) => isSelect(f) && HEADER_TARGET_KEYS.has(f.key)),
    ws.fields.find((f) => isSelect(f) && f.key === "target.runtime_profile"),
  ].filter((f) => f !== undefined)

  const groups: WorkspaceFields = { header, target: [], preprocessing: [], analytics: [], output: [], other: [] }
  for (const f of ws.fields) {
    if (header.includes(f)) continue
    const basic = f.visible && !f.advanced
    if (basic && f.type !== "folder" && f.section === "Target") groups.target.push(f)
    else if (
      basic &&
      f.type !== "folder" &&
      (f.section === "Image Preprocessing" || f.key.startsWith("calibration.preprocessing."))
    )
      groups.preprocessing.push(f)
    else if (ws.vendor.supports_analytics && (f.section === "Analytics" || f.key.startsWith("analytics.")))
      groups.analytics.push(f)
    else if (basic && f.section === "Output") groups.output.push(f)
    else groups.other.push(f)
  }
  return groups
}

export function groupBySection(fields: ConfigField[]): [string, ConfigField[]][] {
  const groups = new Map<string, ConfigField[]>()
  for (const f of fields) groups.set(f.section, [...(groups.get(f.section) ?? []), f])
  return [...groups]
}

/** Case-insensitive match on section, label, key or help text. */
export function matchesFilter(field: ConfigField, query: string): boolean {
  const q = query.trim().toLowerCase()
  return !q || [field.section, field.label, field.key, field.help ?? ""].some((text) => text.toLowerCase().includes(q))
}

export function fieldText(value: unknown): string {
  if (Array.isArray(value)) return value.length ? JSON.stringify(value) : ""
  if (value && typeof value === "object") return Object.keys(value).length ? JSON.stringify(value) : ""
  return value == null ? "" : String(value)
}

/** The default as the user would recognise it: the option label for selects, the level label for sliders. */
export function describeDefault(field: ConfigField): string {
  if (field.type === "select") {
    const opt = field.options.find((o) => o.value === field.default)
    if (opt) return opt.label
  }
  if (field.type === "slider") return field.level_labels[String(field.default)] ?? String(field.default)
  return fieldText(field.default) || "empty"
}

/** Uploaded calibration count, effective sample count used, and configured sample limit. */
export function calibrationCounts(ws: Workspace): { uploaded: number; used: number; limit: number } {
  const numSamplesField = ws.fields.find((f) => f.key === "calibration.num_samples")
  const defaultMax = ws.vendor.slug === "hailo" ? 1024 : 100
  const rawLimit = numSamplesField ? Number(numSamplesField.value ?? numSamplesField.default ?? defaultMax) : defaultMax
  const limit = Number.isFinite(rawLimit) && rawLimit > 0 ? Math.floor(rawLimit) : defaultMax
  const uploaded = ws.calibration.image_count
  return { uploaded, used: Math.min(uploaded, limit), limit }
}

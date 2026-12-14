import type { TensorInput } from "@/lib/types"

export function formatShape(input: TensorInput): string {
  const shape = JSON.stringify(input.shape ?? [])
  return input.dynamic_batch ? `${shape} (dynamic batch → 1)` : shape
}

export function formatFps(fps: number | null | undefined): string | null {
  return fps == null ? null : `${fps.toLocaleString(undefined, { maximumFractionDigits: 1 })} FPS`
}

export function formatLatency(ms: number | null | undefined): string | null {
  return ms == null ? null : `${ms.toLocaleString(undefined, { maximumFractionDigits: 2 })} ms`
}

export function formatDateTime(iso: string): string {
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return iso
  return date.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })
}

export function formatBytes(bytes: number): string {
  const units = ["B", "KB", "MB", "GB"]
  let value = bytes
  let unit = 0
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024
    unit += 1
  }
  return `${value.toFixed(unit === 0 ? 0 : 1)} ${units[unit]}`
}

export function metricSourceLabel(source: string | null | undefined): string | null {
  const s = (source ?? "").toLowerCase()
  if (s === "hardware_measured" || s === "measured") return "Hardware-measured"
  if (s === "compiler_estimate" || s === "estimated") return "Compiler estimate"
  if (s === "unavailable") return "Unavailable"
  return null
}

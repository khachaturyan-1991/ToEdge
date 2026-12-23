import type { TensorInput } from "@/lib/types"

export function formatShape(input: TensorInput): string {
  const shape = JSON.stringify(input.shape ?? [])
  return input.dynamic_batch ? `${shape} (dynamic batch → 1)` : shape
}

/** A measurement without its unit, for places that show the unit separately. */
export function formatNumber(value: number, digits = 1): string {
  return value.toLocaleString(undefined, { maximumFractionDigits: digits })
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
  const digits = unit === 0 ? 0 : 1
  return `${value.toLocaleString(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits })} ${units[unit]}`
}

export function metricSourceLabel(source: string | null | undefined): string | null {
  const s = (source ?? "").toLowerCase()
  if (s === "hardware_measured" || s === "measured") return "Hardware-measured"
  if (s === "compiler_estimate" || s === "estimated") return "Compiler estimate"
  if (s === "unavailable") return "Unavailable"
  return null
}

// Relative phrases follow the interface language (English); absolute dates keep the user's locale.
const RELATIVE = new Intl.RelativeTimeFormat("en", { numeric: "auto" })
const RELATIVE_STEPS: [Intl.RelativeTimeFormatUnit, number][] = [
  ["second", 60],
  ["minute", 60],
  ["hour", 24],
  ["day", 7],
  ["week", 4.35],
  ["month", 12],
  ["year", Infinity],
]

/** "3 minutes ago", "yesterday" — falls back to the raw string when unparseable. */
export function formatRelative(iso: string, now = Date.now()): string {
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return iso
  let value = (date.getTime() - now) / 1000
  for (const [unit, size] of RELATIVE_STEPS) {
    if (Math.abs(value) < size) return RELATIVE.format(Math.round(value), unit)
    value /= size
  }
  return formatDateTime(iso)
}

/** The last non-empty line of a log, used as a one-line progress summary. */
export function lastLine(text: string | null | undefined): string {
  return (text ?? "").trimEnd().split("\n").at(-1)?.trim() ?? ""
}

/** Elapsed seconds as m:ss or h:mm:ss. */
export function formatDuration(seconds: number): string {
  const total = Math.max(0, Math.floor(seconds))
  const h = Math.floor(total / 3600)
  const m = Math.floor((total % 3600) / 60)
  const s = String(total % 60).padStart(2, "0")
  return h ? `${h}:${String(m).padStart(2, "0")}:${s}` : `${m}:${s}`
}

/** True when the value is a hardware measurement rather than a compiler estimate. */
export function isMeasured(source: string | null | undefined): boolean {
  const s = (source ?? "").toLowerCase()
  return s === "hardware_measured" || s === "measured"
}

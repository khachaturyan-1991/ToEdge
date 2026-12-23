import { cn } from "@/lib/utils"

/** A label over a large light numeral with its unit. */
export function Metric({
  label,
  value,
  unit,
  className,
}: {
  label: string
  value: string | null
  unit?: string | null
  className?: string
}) {
  return (
    <div className={cn("space-y-1", className)}>
      <dt className="text-muted-foreground text-xs">{label}</dt>
      <dd className="font-heading flex items-baseline gap-1.5">
        <span className="text-3xl font-light tracking-tight tabular-nums">{value ?? "—"}</span>
        {value && unit && <span className="text-muted-foreground text-sm">{unit}</span>}
      </dd>
    </div>
  )
}

/** Throughput and latency of one run. */
export function PerformanceMetrics({ fps, latencyMs }: { fps: number | null; latencyMs: number | null }) {
  return (
    <dl className="bg-muted/50 grid grid-cols-2 gap-4 rounded-lg p-4">
      <Metric label="Throughput" value={fps?.toLocaleString(undefined, { maximumFractionDigits: 1 }) ?? null} unit="FPS" />
      <Metric label="Latency" value={latencyMs?.toLocaleString(undefined, { maximumFractionDigits: 2 }) ?? null} unit="ms" />
    </dl>
  )
}

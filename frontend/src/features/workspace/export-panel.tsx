import { Check, ChevronDown, Minus, Play, Square, X } from "lucide-react"
import { Link } from "react-router"

import { LogViewer } from "@/components/log-viewer"
import { Panel } from "@/components/section"
import { StatusIndicator } from "@/components/status-indicator"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Spinner } from "@/components/ui/spinner"
import { useCancelExport, useExportStatus, useStartExport } from "@/hooks/queries"
import { formatFps, formatLatency } from "@/lib/format"
import { runStatusLabel, runStatusTone } from "@/lib/status"
import type { ExportMetrics, Workspace } from "@/lib/types"
import { cn } from "@/lib/utils"

type CheckState = "ok" | "missing" | "warn"

/** What the export needs, derived from the workspace so the user sees every gap at once. */
function readinessChecks(ws: Workspace): { label: string; state: CheckState; detail: string }[] {
  const fileName = ws.model.path?.split("/").pop()
  const checks: { label: string; state: CheckState; detail: string }[] = [
    {
      label: "Model",
      state: fileName && !ws.model.error ? "ok" : "missing",
      detail: ws.model.error ? "Invalid" : (fileName ?? "Not uploaded"),
    },
  ]
  if (ws.vendor.uses_local_calibration) {
    const uploaded = ws.calibration.source === "uploaded"
    checks.push({
      label: "Calibration",
      state: uploaded ? "ok" : "warn",
      detail: uploaded ? `${ws.calibration.image_count} images` : "Synthetic",
    })
  }
  checks.push({
    label: "SDK image",
    state: ws.sdk.installed.includes(ws.sdk.version) ? "ok" : "missing",
    detail: ws.sdk.image,
  })
  return checks
}

const CHECK_ICON = {
  ok: <Check className="text-foreground size-3.5" aria-label="Ready" />,
  missing: <X className="text-destructive size-3.5" aria-label="Missing" />,
  warn: <Minus className="size-3.5 text-amber-600 dark:text-amber-500" aria-label="Optional" />,
}

export function ExportPanel({ ws }: { ws: Workspace }) {
  const slug = ws.vendor.slug
  const { data: run = ws.export } = useExportStatus(slug, ws.export)
  const start = useStartExport(slug)
  const cancel = useCancelExport(slug)
  const running = run.status === "running"
  const finished = ["completed", "failed", "cancelled", "unknown"].includes(run.status)
  const canStart = ws.readiness.ready && !ws.busy && !running

  return (
    <Panel>
      <div className="flex items-center justify-between gap-3 px-5 py-4">
        <h2 className="text-sm font-medium">Export</h2>
        <StatusIndicator tone={runStatusTone(run.status)}>{runStatusLabel(run.status)}</StatusIndicator>
      </div>

      <ul className="space-y-2 px-5 py-4 text-sm">
        {readinessChecks(ws).map((c) => (
          <li key={c.label} className="flex items-center gap-2.5">
            {CHECK_ICON[c.state]}
            <span className={cn(c.state === "missing" ? "text-foreground" : "text-muted-foreground")}>{c.label}</span>
            <span className="text-muted-foreground ml-auto max-w-[60%] truncate font-mono text-xs" title={c.detail}>
              {c.detail}
            </span>
          </li>
        ))}
      </ul>

      <div className="space-y-3 px-5 py-4">
        {run.orphaned && (
          <Alert>
            <AlertTitle>Run from a previous session</AlertTitle>
            <AlertDescription>
              Its worker was started before the app restarted. It is finalized when it exits, or you can cancel it.
            </AlertDescription>
          </Alert>
        )}

        {running || run.orphaned ? (
          <Button variant="outline" className="w-full" onClick={() => cancel.mutate()} disabled={cancel.isPending}>
            {cancel.isPending ? <Spinner /> : <Square />} Cancel export
          </Button>
        ) : (
          <Button className="w-full" disabled={!canStart || start.isPending} onClick={() => start.mutate()}>
            {start.isPending ? <Spinner /> : <Play />} Export
          </Button>
        )}

        {!running && !ws.readiness.ready && ws.readiness.reason && (
          <p className="text-muted-foreground text-xs">{ws.readiness.reason}</p>
        )}

        {run.status === "completed" && <RunResult metrics={run.metrics} />}

        {run.status !== "completed" && finished && run.error && (
          <Alert variant="destructive">
            <AlertTitle>{run.status === "cancelled" ? "Cancelled" : "Export failed"}</AlertTitle>
            <AlertDescription className="break-words">{run.error}</AlertDescription>
          </Alert>
        )}

        {run.calibration_source === "synthetic" && finished && (
          <p className="text-xs text-amber-700 dark:text-amber-400">
            Calibrated with synthetic data, so accuracy is not representative.
          </p>
        )}

        {finished && (
          <Link
            to={`/history?vendor=${slug}`}
            className="text-muted-foreground hover:text-foreground inline-block text-xs underline-offset-4 hover:underline"
          >
            View artifacts in History
          </Link>
        )}
      </div>

      {(running || run.logs) && (
        <Collapsible defaultOpen className="group/log">
          <CollapsibleTrigger className="hover:bg-muted/40 text-muted-foreground flex w-full items-center justify-between px-5 py-3 text-xs font-medium transition-colors outline-none">
            Worker log
            <ChevronDown className="size-3.5 transition-transform group-data-[state=open]/log:rotate-180" aria-hidden />
          </CollapsibleTrigger>
          <CollapsibleContent className="px-5 pb-5">
            <LogViewer text={run.logs} emptyText="Starting worker…" />
          </CollapsibleContent>
        </Collapsible>
      )}
    </Panel>
  )
}

function RunResult({ metrics: m }: { metrics: ExportMetrics | null }) {
  if (!m || (m.fps == null && m.latency_ms == null)) return null
  return (
    <div className="space-y-2">
      <dl className="bg-border grid grid-cols-2 gap-px overflow-hidden rounded-md border">
        <Metric label="Throughput" value={formatFps(m.fps)} />
        <Metric label="Latency" value={formatLatency(m.latency_ms)} />
      </dl>
      {m.label && <p className="text-muted-foreground text-xs">{m.label}</p>}
      {m.fallback_warning && <p className="text-xs text-amber-700 dark:text-amber-400">{m.fallback_warning}</p>}
      {m.scope_note && <p className="text-muted-foreground text-xs">{m.scope_note}</p>}
    </div>
  )
}

function Metric({ label, value }: { label: string; value: string | null }) {
  return (
    <div className="bg-card px-3 py-2.5">
      <dt className="text-muted-foreground text-xs">{label}</dt>
      <dd className="font-mono text-base font-medium tabular-nums">{value ?? "—"}</dd>
    </div>
  )
}

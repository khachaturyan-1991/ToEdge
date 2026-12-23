import { useQueryClient } from "@tanstack/react-query"
import { Check, ChevronDown, Download, Minus, Play, Square, X } from "lucide-react"
import { useCallback, useEffect, useRef, useState } from "react"
import { Link } from "react-router"

import { LogViewer } from "@/components/log-viewer"
import { Panel } from "@/components/section"
import { StatusIndicator } from "@/components/status-indicator"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import { Kbd, KbdGroup } from "@/components/ui/kbd"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Spinner } from "@/components/ui/spinner"
import { queryKeys, useCancelExport, useExportStatus, useStartExport } from "@/hooks/queries"
import { useNow } from "@/hooks/use-now"
import { useRunParam } from "@/hooks/use-run-param"
import { api } from "@/lib/api"
import { formatDuration, formatFps, formatLatency } from "@/lib/format"
import { MOD_KEY } from "@/lib/keyboard"
import { runStatusLabel, runStatusTone } from "@/lib/status"
import type { ExportMetrics, Workspace } from "@/lib/types"
import { cn } from "@/lib/utils"

import { calibrationCounts } from "./calibration-section"
import { usePendingSaves } from "./pending-saves"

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
    const { uploaded: count, used } = calibrationCounts(ws)
    checks.push({
      label: "Calibration",
      state: uploaded ? "ok" : "warn",
      detail: uploaded ? `${count} uploaded · ${used} used` : "Synthetic",
    })
  }
  return checks
}

const CHECK_ICON = {
  ok: <Check className="text-foreground size-3.5" aria-label="Ready" />,
  missing: <X className="text-destructive size-3.5" aria-label="Missing" />,
  warn: <Minus className="size-3.5 text-yellow-600 dark:text-yellow-500" aria-label="Optional" />,
}

export function ExportPanel({ ws }: { ws: Workspace }) {
  const slug = ws.vendor.slug
  const queryClient = useQueryClient()
  const { saveField, flushAndWait } = usePendingSaves()
  const { data: run = ws.export } = useExportStatus(slug, ws.export)
  const start = useStartExport(slug)
  const cancel = useCancelExport(slug)
  const [starting, setStarting] = useState(false)
  const startGuardRef = useRef(false)
  const running = run.status === "running"
  const finished = ["completed", "failed", "cancelled", "unknown"].includes(run.status)
  const hasDownload = run.status === "completed" && Boolean(run.run_id)
  const canStart = ws.readiness.ready && !ws.busy && !running
  const exportIsPrimary = canStart && !hasDownload && !run.orphaned
  const exportBusy = starting || start.isPending
  const { openRun } = useRunParam()
  const now = useNow(running)
  const elapsed = run.started_at ? (run.finished_at ?? (running ? now : null)) : null
  const duration = run.started_at && elapsed ? formatDuration(elapsed - run.started_at) : null
  const stage = running ? lastLogLine(run.logs) : ""
  const runtimeProfileField = ws.fields.find((f) => f.visible && f.key === "target.runtime_profile")
  const activeSdkVersion = runtimeProfileField
    ? String(runtimeProfileField.value ?? runtimeProfileField.default ?? ws.sdk.version)
    : ws.sdk.version
  const sdkInstalled = ws.sdk.installed.includes(activeSdkVersion)
  const showSdkSelector = ws.sdk.installed.length > 1 && !runtimeProfileField
  const sdkRepo = ws.sdk.image.includes(":") ? ws.sdk.image.slice(0, ws.sdk.image.lastIndexOf(":")) : ws.sdk.image
  const sdkDetail = runtimeProfileField ? `${sdkRepo}:${activeSdkVersion}` : ws.sdk.image

  const handleStartExport = useCallback(async () => {
    if (startGuardRef.current || !canStart || start.isPending) return
    startGuardRef.current = true
    setStarting(true)
    try {
      const saved = await flushAndWait()
      if (!saved) return
      const latest = queryClient.getQueryData<Workspace>(queryKeys.workspace(slug))
      if (latest && (!latest.readiness.ready || latest.busy)) return
      start.mutate()
    } finally {
      startGuardRef.current = false
      setStarting(false)
    }
  }, [canStart, flushAndWait, queryClient, slug, start])

  // Cmd/Ctrl+Enter starts the export from anywhere in the workspace after flushing pending saves.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && canStart && !exportBusy) {
        e.preventDefault()
        void handleStartExport()
      }
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [canStart, exportBusy, handleStartExport])

  return (
    <Panel>
      <div className="flex items-center justify-between gap-3 px-5 py-4">
        <h2 className="text-sm font-medium">Export</h2>
        {run.status !== "idle" && (
          <StatusIndicator tone={runStatusTone(run.status)}>
            {runStatusLabel(run.status)}
            {duration && <span className="text-foreground font-mono tabular-nums">{running ? duration : `in ${duration}`}</span>}
          </StatusIndicator>
        )}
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
        <li className="flex items-center gap-2.5">
          {CHECK_ICON[sdkInstalled ? "ok" : "missing"]}
          <span className={cn(!sdkInstalled ? "text-foreground" : "text-muted-foreground")}>SDK used for this export</span>
          {showSdkSelector ? (
            <Select
              value={ws.sdk.version}
              onValueChange={(v) => saveField("docker_version", v)}
              disabled={ws.busy || running || exportBusy}
            >
              <SelectTrigger aria-label="SDK used for this export" className="ml-auto h-7 w-auto min-w-28 font-mono text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {ws.sdk.installed.map((ver) => (
                  <SelectItem key={ver} value={ver} className="font-mono text-xs">
                    {ver}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          ) : (
            <span className="text-muted-foreground ml-auto max-w-[60%] truncate font-mono text-xs" title={sdkDetail}>
              {sdkDetail}
            </span>
          )}
        </li>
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

        {hasDownload && run.run_id && (
          <Button asChild className="w-full">
            <a href={api.downloadUrl(run.run_id)} download>
              <Download /> Download model
            </a>
          </Button>
        )}

        {running || run.orphaned ? (
          <Button variant="outline" className="w-full" onClick={() => cancel.mutate()} disabled={cancel.isPending}>
            {cancel.isPending ? <Spinner /> : <Square />} Cancel export
          </Button>
        ) : (
          <Button
            variant={exportIsPrimary ? "default" : "outline"}
            className="w-full"
            disabled={!canStart || exportBusy}
            onClick={() => void handleStartExport()}
          >
            {exportBusy ? <Spinner /> : <Play />} Export
            {canStart && (
              <KbdGroup className="ml-auto opacity-70">
                <Kbd
                  className={
                    exportIsPrimary ? "bg-primary-foreground/15 text-primary-foreground" : "bg-muted text-muted-foreground"
                  }
                >
                  {MOD_KEY}
                </Kbd>
                <Kbd
                  className={
                    exportIsPrimary ? "bg-primary-foreground/15 text-primary-foreground" : "bg-muted text-muted-foreground"
                  }
                >
                  ↵
                </Kbd>
              </KbdGroup>
            )}
          </Button>
        )}

        {running && (
          <div className="space-y-2">
            <div className="bg-muted relative h-1 overflow-hidden rounded-full" role="progressbar" aria-label="Export running">
              <div className="bg-foreground/70 animate-indeterminate absolute inset-y-0 w-1/3 rounded-full" />
            </div>
            {stage && (
              <p className="text-muted-foreground truncate font-mono text-xs" title={stage}>
                {stage}
              </p>
            )}
          </div>
        )}

        {!running && !ws.readiness.ready && ws.readiness.reason && ws.model.path && !ws.model.error && (
          <p className="text-muted-foreground text-xs">{ws.readiness.reason}</p>
        )}

        {run.status === "completed" && <RunResult metrics={run.metrics} />}

        {run.status !== "completed" && finished && run.error && (
          <Alert variant="destructive">
            <AlertTitle>{run.status === "cancelled" ? "Cancelled" : "Export failed"}</AlertTitle>
            <AlertDescription className="break-words">{run.error}</AlertDescription>
          </Alert>
        )}

        {(run.is_synthetic || run.calibration_source === "synthetic") && finished && (
          <StatusIndicator tone="warning">
            Synthetic calibration — accuracy unvalidated
          </StatusIndicator>
        )}

        {finished && (
          <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs">
            {run.run_id && run.status === "completed" && (
              <>
                <a
                  href={api.historyRecipeUrl(run.run_id)}
                  download
                  className="text-foreground font-medium underline-offset-4 hover:underline"
                >
                  Download recipe
                </a>
                <button
                  type="button"
                  onClick={() => openRun(run.run_id ?? "")}
                  className="text-muted-foreground hover:text-foreground underline-offset-4 hover:underline"
                >
                  Run details & artifacts
                </button>
              </>
            )}
            <Link to={`/history?vendor=${slug}`} className="text-muted-foreground hover:text-foreground underline-offset-4 hover:underline">
              All runs for this target
            </Link>
          </div>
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

function lastLogLine(text: string | null | undefined): string {
  const lines = (text ?? "").split("\n").map((l) => l.trim()).filter(Boolean)
  return lines.at(-1) ?? ""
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
      {m.fallback_warning && <p className="text-xs text-yellow-700 dark:text-yellow-400">{m.fallback_warning}</p>}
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

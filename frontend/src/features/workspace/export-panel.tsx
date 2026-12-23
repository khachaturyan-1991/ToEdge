import { useQueryClient } from "@tanstack/react-query"
import { Check, ChevronDown, Download, Minus, Play, Square, X } from "lucide-react"
import { useCallback, useEffect, useRef, useState } from "react"
import { Link } from "react-router"

import { LogViewer } from "@/components/log-viewer"
import { Metric, PerformanceMetrics } from "@/components/metric"
import { SectionCard } from "@/components/section-card"
import { StatusIndicator } from "@/components/status-indicator"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Kbd, KbdGroup } from "@/components/ui/kbd"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Item, ItemActions, ItemGroup, ItemMedia, ItemTitle } from "@/components/ui/item"
import { Progress } from "@/components/ui/progress"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Spinner } from "@/components/ui/spinner"
import { queryKeys, useCancelExport, useExportStatus, useStartExport } from "@/hooks/queries"
import { useNow } from "@/hooks/use-now"
import { useRunParam } from "@/hooks/use-run-param"
import { api } from "@/lib/api"
import { formatDuration, lastLine } from "@/lib/format"
import { MOD_KEY } from "@/lib/keyboard"
import { runStatusLabel, runStatusTone } from "@/lib/status"
import type { ConfigField, ExportMetrics, Workspace } from "@/lib/types"

import { FieldGrid } from "./field-controls"
import { calibrationCounts } from "./fields"
import { usePendingSaves } from "./pending-saves"

type Check = { label: string; state: "ok" | "missing" | "warn"; detail: string }

/** What the export needs, derived from the workspace so the user sees every gap at once. */
function readinessChecks(ws: Workspace): Check[] {
  const fileName = ws.model.path?.split("/").pop()
  const checks: Check[] = [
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
  ok: <Check className="text-success" aria-label="Ready" />,
  missing: <X className="text-destructive" aria-label="Missing" />,
  warn: <Minus className="text-warning" aria-label="Optional" />,
}

/** Readiness, the export action and the state of the current or latest run. */
export function ExportPanel({
  ws,
  outputFields,
  className,
}: {
  ws: Workspace
  /** Settings of the exported file, edited right where the export starts. */
  outputFields: ConfigField[]
  className?: string
}) {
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
  const exportBusy = starting || start.isPending
  const { openRun } = useRunParam()
  const now = useNow(running)
  const elapsed = run.started_at ? (run.finished_at ?? (running ? now : null)) : null
  const duration = run.started_at && elapsed ? formatDuration(elapsed - run.started_at) : null
  const stage = running ? lastLine(run.logs) : ""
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
    <SectionCard
      title="Export"
      className={className}
      action={
        run.status !== "idle" && (
          <StatusIndicator tone={runStatusTone(run.status)}>{runStatusLabel(run.status)}</StatusIndicator>
        )
      }
    >
      <ItemGroup className="has-data-[size=xs]:gap-1">
        {readinessChecks(ws).map((c) => (
          <CheckRow key={c.label} {...c} />
        ))}
        <CheckRow label="SDK" state={sdkInstalled ? "ok" : "missing"} detail={sdkDetail}>
          {showSdkSelector && (
            <Select
              value={ws.sdk.version}
              onValueChange={(v) => saveField("docker_version", v)}
              disabled={ws.busy || running || exportBusy}
            >
              <SelectTrigger size="sm" aria-label="SDK version used for this export">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {ws.sdk.installed.map((version) => (
                  <SelectItem key={version} value={version}>
                    {version}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          )}
        </CheckRow>
      </ItemGroup>

      {outputFields.length > 0 && (
        <FieldGrid slug={slug} fields={outputFields} disabled={ws.busy} onChange={saveField} />
      )}

      {run.orphaned && (
        <Alert>
          <AlertTitle>Run from a previous session</AlertTitle>
          <AlertDescription>
            Its worker was started before the app restarted. It is finalized when it exits, or you can cancel it.
          </AlertDescription>
        </Alert>
      )}

      {running && (
        <div className="bg-muted/50 space-y-3 rounded-lg p-4">
          <dl>
            <Metric label="Elapsed" value={duration} />
          </dl>
          <Progress aria-label="Export running" />
          {stage && (
            <p className="text-muted-foreground truncate font-mono text-xs" title={stage}>
              {stage}
            </p>
          )}
        </div>
      )}

      {run.status === "completed" && <RunResult metrics={run.metrics} />}

      {run.status !== "completed" && finished && run.error && (
        <Alert variant="destructive">
          <AlertTitle>{run.status === "cancelled" ? "Cancelled" : "Export failed"}</AlertTitle>
          <AlertDescription className="break-words">{run.error}</AlertDescription>
        </Alert>
      )}

      {(run.is_synthetic || run.calibration_source === "synthetic") && finished && (
        <Badge variant="warning">Synthetic calibration — accuracy unvalidated</Badge>
      )}

      <div className="space-y-2">
        {hasDownload && run.run_id && (
          <Button asChild size="lg" className="w-full">
            <a href={api.downloadUrl(run.run_id)} download>
              <Download /> Download model
            </a>
          </Button>
        )}
        {running || run.orphaned ? (
          <Button
            variant="outline"
            size="lg"
            className="w-full"
            onClick={() => cancel.mutate()}
            disabled={cancel.isPending}
          >
            {cancel.isPending ? <Spinner /> : <Square />} Cancel export
          </Button>
        ) : (
          <Button
            variant={hasDownload ? "outline" : "default"}
            size="lg"
            className="w-full"
            disabled={!canStart || exportBusy}
            onClick={() => void handleStartExport()}
          >
            {exportBusy ? <Spinner /> : <Play />} {hasDownload ? "Export again" : "Export"}
            {canStart && (
              <KbdGroup>
                <Kbd className="bg-current/15 text-current">{MOD_KEY}</Kbd>
                <Kbd className="bg-current/15 text-current">↵</Kbd>
              </KbdGroup>
            )}
          </Button>
        )}
        {!running && !ws.readiness.ready && ws.readiness.reason && (
          <p className="text-muted-foreground text-center text-xs">{ws.readiness.reason}</p>
        )}
      </div>

      {finished && (
        <div className="flex flex-wrap gap-1">
          {run.run_id && run.status === "completed" && (
            <>
              <Button variant="ghost" size="sm" onClick={() => openRun(run.run_id ?? "")}>
                Run details
              </Button>
              <Button asChild variant="ghost" size="sm">
                <a href={api.historyRecipeUrl(run.run_id)} download>
                  Recipe
                </a>
              </Button>
            </>
          )}
          <Button asChild variant="ghost" size="sm">
            <Link to={`/history?vendor=${slug}`}>All runs</Link>
          </Button>
        </div>
      )}

      {(running || run.logs) && (
        <Collapsible defaultOpen>
          <CollapsibleTrigger asChild>
            <Button variant="ghost" size="sm" className="group/log text-muted-foreground w-full justify-between">
              Worker log
              <ChevronDown className="transition-transform group-data-[state=open]/log:rotate-180" />
            </Button>
          </CollapsibleTrigger>
          <CollapsibleContent className="pt-2">
            <LogViewer text={run.logs} emptyText="Starting worker…" />
          </CollapsibleContent>
        </Collapsible>
      )}
    </SectionCard>
  )
}

/** One thing the export needs, with its state; `children` replace the detail text. */
function CheckRow({ label, state, detail, children }: Check & { children?: React.ReactNode }) {
  return (
    <Item role="listitem" size="xs" className="min-h-9 flex-nowrap px-0 py-1">
      <ItemMedia variant="icon">{CHECK_ICON[state]}</ItemMedia>
      <ItemTitle className="flex-1">{label}</ItemTitle>
      <ItemActions className="min-w-0">
        {children || (
          <span className="text-muted-foreground truncate text-xs" title={detail}>
            {detail}
          </span>
        )}
      </ItemActions>
    </Item>
  )
}

function RunResult({ metrics: m }: { metrics: ExportMetrics | null }) {
  if (!m || (m.fps == null && m.latency_ms == null)) return null
  return (
    <div className="space-y-2">
      <PerformanceMetrics fps={m.fps} latencyMs={m.latency_ms} />
      {m.label && <p className="text-muted-foreground text-xs">{m.label}</p>}
      {m.fallback_warning && <p className="text-warning text-xs">{m.fallback_warning}</p>}
      {m.scope_note && <p className="text-muted-foreground text-xs">{m.scope_note}</p>}
    </div>
  )
}

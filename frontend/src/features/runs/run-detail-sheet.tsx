import { Copy, Download } from "lucide-react"
import { Link, useNavigate } from "react-router"

import { StatusIndicator } from "@/components/status-indicator"
import { Button } from "@/components/ui/button"
import { Sheet, SheetContent, SheetDescription, SheetFooter, SheetHeader, SheetTitle } from "@/components/ui/sheet"
import { Skeleton } from "@/components/ui/skeleton"
import { useHistory, useRunDetail } from "@/hooks/queries"
import { useRunParam } from "@/hooks/use-run-param"
import { api, errorMessage } from "@/lib/api"
import { copyText } from "@/lib/clipboard"
import { formatBytes, formatDateTime, formatFps, formatLatency, isMeasured } from "@/lib/format"
import { runStatusLabel, runStatusTone } from "@/lib/status"
import type { RunDetail } from "@/lib/types"

/** Global run details, opened by `?run=<id>` from History, the overview, the command menu or a notification. */
export function RunDetailSheet() {
  const { runId, closeRun } = useRunParam()
  const { data: run, isPending, error } = useRunDetail(runId)

  return (
    <Sheet open={Boolean(runId)} onOpenChange={(open) => !open && closeRun()}>
      <SheetContent side="right" className="w-full gap-0 p-0 data-[side=right]:sm:max-w-lg">
        {run ? (
          <RunDetailBody run={run} />
        ) : (
          <SheetHeader className="border-b p-5">
            <SheetTitle>{isPending ? "Loading run…" : "Run not found"}</SheetTitle>
            <SheetDescription>{error ? errorMessage(error) : " "}</SheetDescription>
            {isPending && <Skeleton className="mt-4 h-40" />}
          </SheetHeader>
        )}
      </SheetContent>
    </Sheet>
  )
}

function RunDetailBody({ run }: { run: RunDetail }) {
  const navigate = useNavigate()
  const { data: all } = useHistory("all", "")
  const sameModel = (all ?? []).filter(
    (r) => r.original_model_name === run.original_model_name && r.status === "completed" && (r.fps != null || r.latency_ms != null),
  )
  const downloadable = run.status === "completed" && run.artifacts.some((a) => a.available)
  const hasMetrics = run.fps != null || run.latency_ms != null

  return (
    <>
      <SheetHeader className="gap-2 border-b p-5 pr-12">
        <p className="text-muted-foreground text-xs">
          {run.vendor_name} · {formatDateTime(run.created_at)}
        </p>
        <SheetTitle className="font-mono text-base break-all">{run.original_model_name}</SheetTitle>
        <SheetDescription asChild>
          <div>
            <StatusIndicator tone={runStatusTone(run.status)}>{runStatusLabel(run.status)}</StatusIndicator>
          </div>
        </SheetDescription>
      </SheetHeader>

      <div className="flex-1 divide-y overflow-y-auto">
        <Block title="Performance">
          {hasMetrics ? (
            <div className="space-y-3">
              <dl className="bg-border grid grid-cols-2 gap-px overflow-hidden rounded-md border">
                <Metric label="Throughput" value={formatFps(run.fps)} />
                <Metric label="Latency" value={formatLatency(run.latency_ms)} />
              </dl>
              {run.provenance.label && (
                <StatusIndicator tone={isMeasured(run.metric_source) ? "success" : "neutral"}>
                  {run.provenance.label}
                </StatusIndicator>
              )}
              {run.provenance.fallback_warning && (
                <p className="text-xs text-yellow-700 dark:text-yellow-400">{run.provenance.fallback_warning}</p>
              )}
              {run.provenance.scope_note && <p className="text-muted-foreground text-xs">{run.provenance.scope_note}</p>}
            </div>
          ) : (
            <p className="text-muted-foreground text-sm">No performance data was recorded for this run.</p>
          )}
        </Block>

        <Block title="Model">
          <p className="font-mono text-xs leading-relaxed break-all">{run.io_details || "—"}</p>
        </Block>

        <Block title="Settings">
          <p className="font-mono text-xs leading-relaxed">{run.settings_summary || "—"}</p>
          <div className="mt-3">
            {run.is_synthetic || run.calibration_source === "synthetic" ? (
              <StatusIndicator tone="warning">Synthetic calibration — accuracy unvalidated</StatusIndicator>
            ) : run.calibration_source ? (
              <StatusIndicator tone="success">Calibrated with uploaded images</StatusIndicator>
            ) : null}
          </div>
        </Block>

        <Block title={`Artifacts${run.artifacts.length ? ` (${run.artifacts.length})` : ""}`}>
          {run.artifacts.length ? (
            <ul className="divide-y rounded-md border">
              {run.artifacts.map((a) => (
                <li key={a.filename} className="flex items-center gap-3 px-3 py-2.5">
                  <div className="min-w-0 flex-1">
                    <p className="truncate font-mono text-xs">{a.filename}</p>
                    <p className="text-muted-foreground font-mono text-[11px]">
                      {a.size != null ? formatBytes(a.size) : "size unknown"}
                      {a.sha256 && <> · sha256 {a.sha256.slice(0, 12)}…</>}
                      {!a.available && " · not on disk"}
                    </p>
                  </div>
                  {a.sha256 && (
                    <Button
                      variant="ghost"
                      size="icon-sm"
                      aria-label={`Copy SHA-256 of ${a.filename}`}
                      onClick={() => copyText(a.sha256 ?? "", "SHA-256 copied")}
                    >
                      <Copy />
                    </Button>
                  )}
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-muted-foreground text-sm">This run produced no artifacts.</p>
          )}
        </Block>

        <Block title="Run ID">
          <button
            type="button"
            onClick={() => copyText(run.id, "Run ID copied")}
            className="text-muted-foreground hover:text-foreground inline-flex items-center gap-2 font-mono text-xs"
          >
            {run.id} <Copy className="size-3" aria-hidden />
          </button>
        </Block>
      </div>

      <SheetFooter className="flex-row flex-wrap gap-2 border-t p-4">
        {sameModel.length >= 2 && (
          <Button
            variant="outline"
            size="sm"
            onClick={() => navigate(`/compare?ids=${sameModel.map((r) => r.id).join(",")}`)}
          >
            Compare {sameModel.length} runs of this model
          </Button>
        )}
        <Button variant="outline" size="sm" asChild>
          <Link to={`/vendors/${run.vendor_slug}`}>Open workspace</Link>
        </Button>
        {run.has_recipe && (
          <Button variant="outline" size="sm" asChild>
            <a href={api.historyRecipeUrl(run.id)} download>
              <Download /> Download recipe
            </a>
          </Button>
        )}
        {downloadable && (
          <Button size="sm" className="ml-auto" asChild>
            <a href={api.downloadUrl(run.id)} download>
              <Download /> Download
            </a>
          </Button>
        )}
      </SheetFooter>
    </>
  )
}

function Block({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="space-y-3 p-5">
      <h3 className="text-muted-foreground text-xs font-medium">{title}</h3>
      {children}
    </section>
  )
}

function Metric({ label, value }: { label: string; value: string | null }) {
  return (
    <div className="bg-card px-3 py-2.5">
      <dt className="text-muted-foreground text-xs">{label}</dt>
      <dd className="font-mono text-lg font-medium tabular-nums">{value ?? "—"}</dd>
    </div>
  )
}

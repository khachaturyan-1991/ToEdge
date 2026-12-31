import { useMutation, useQueryClient } from "@tanstack/react-query"
import { ExternalLink, Play, Sparkles, Square, Terminal } from "lucide-react"
import { Link } from "react-router"
import { toast } from "sonner"

import { LogViewer } from "@/components/log-viewer"
import { Alert, AlertDescription } from "@/components/ui/alert"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { FieldError } from "@/components/ui/field"
import { Skeleton } from "@/components/ui/skeleton"
import { queryKeys, useAnalytics } from "@/hooks/queries"
import { api, errorMessage } from "@/lib/api"
import type { AnalyticsSnapshot, AnalyticsSummary, ConfigField, Workspace } from "@/lib/types"

import { FieldGrid } from "./field-controls"
import type { OnFieldChange } from "./fields"
import { usePendingSaves } from "./pending-saves"

function formatSampleStatus(summary: AnalyticsSummary | null): string {
  if (!summary) return "No analysis report generated yet."
  const parts: string[] = []
  if (summary.data_count && summary.data_count > 0) {
    const req = summary.requested_data_count
    if (req && req !== summary.data_count) {
      parts.push(`Effective: ${summary.data_count} / ${req} requested`)
    } else {
      parts.push(`Effective: ${summary.data_count} sample${summary.data_count === 1 ? "" : "s"}`)
    }
  }
  if (summary.total_layers) parts.push(`${summary.total_layers} layers`)
  return parts.join(" · ") || "Analysis summary available."
}

export function AnalyticsSection({
  ws,
  fields,
  disabled,
  onChange,
}: {
  ws: Workspace
  fields: ConfigField[]
  disabled: boolean
  onChange: OnFieldChange
}) {
  const slug = ws.vendor.slug
  const queryClient = useQueryClient()

  const query = useAnalytics(ws)
  const { flushAndWait } = usePendingSaves()

  const start = useMutation({
    mutationFn: async () => {
      if (!(await flushAndWait())) throw new Error("Save settings before running analysis.")
      return api.startAnalytics(slug)
    },
    onSuccess: (snap) => {
      queryClient.setQueryData(queryKeys.analytics(slug), snap)
      queryClient.invalidateQueries({ queryKey: queryKeys.workspace(slug) })
    },
    onError: (err) => toast.error("Could not start analysis", { description: errorMessage(err) }),
  })

  const cancel = useMutation({
    mutationFn: () => api.cancelAnalytics(slug),
    onSuccess: (snap) => queryClient.setQueryData(queryKeys.analytics(slug), snap),
    onError: (err) => toast.error("Cancel failed", { description: errorMessage(err) }),
  })

  const applySuggestion = useMutation({
    mutationFn: ({ target_key, lines }: { target_key: string; lines: string[] }) =>
      api.applyAnalyticsSuggestion(slug, target_key, lines),
    onSuccess: ({ workspace, analytics }) => {
      queryClient.setQueryData(queryKeys.workspace(slug), workspace)
      queryClient.setQueryData(queryKeys.analytics(slug), analytics)
      toast.success("Suggested overrides applied")
    },
    onError: (err) => toast.error("Cannot apply overrides", { description: errorMessage(err) }),
  })

  const snap = query.data
  if (!snap) return <Skeleton className="h-32" />

  const summary = snap.summary
  const isSynthetic = Boolean(
    summary?.is_synthetic ||
      summary?.dataset_source === "synthetic_random" ||
      summary?.dataset_source === "synthetic",
  )
  const sugLines = snap.suggestion?.lines ?? []
  const sugTarget = snap.suggestion?.target_key ?? ""
  const sugNote = snap.suggestion?.note ?? null
  const analyticsFields = fields.filter((f) => f.visible && f.type !== "analytics_panel")

  return (
    <div className="space-y-5">
      <div className="space-y-2">
        <StatusBadge snap={snap} />
        <p className="text-muted-foreground text-sm">
          Measures quantization noise per layer, to find the ones that hurt accuracy. {formatSampleStatus(summary)}
        </p>
      </div>
      {analyticsFields.length > 0 && (
        <FieldGrid slug={slug} fields={analyticsFields} disabled={disabled || snap.is_running} onChange={onChange} />
      )}
      {!snap.analytics_image_ready && (
        <Alert>
          <AlertDescription>
            <p>
              Requires {snap.requirement_label}. <Link to="/sdks">Manage SDKs</Link>
            </p>
          </AlertDescription>
        </Alert>
      )}

      <div className="flex flex-wrap items-center gap-2">
        {snap.is_running ? (
          <Button type="button" variant="destructive" onClick={() => cancel.mutate()}>
            <Square /> Cancel analysis
          </Button>
        ) : (
          <Button
            type="button"
            variant="soft"
            disabled={!snap.analytics_image_ready || disabled || snap.is_busy || start.isPending}
            onClick={() => start.mutate()}
          >
            <Play /> Run analysis
          </Button>
        )}
        {snap.report_exists && (
          <Button asChild variant="outline">
            <a href={snap.report_url} target="_blank" rel="noreferrer">
              <ExternalLink /> {snap.is_stale ? "Open stale report" : "Open report"}
            </a>
          </Button>
        )}
      </div>

      {snap.error && <FieldError>{snap.error}</FieldError>}

      {summary && <SummaryBadges snap={snap} summary={summary} isSynthetic={isSynthetic} />}

      {sugLines.length > 0 && sugTarget && (
        <div className="bg-muted/50 space-y-2 rounded-lg p-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-medium">
              Suggested overrides ({sugLines.length})
              {isSynthetic ? " — blocked for synthetic data" : snap.is_stale ? " — stale" : ""}
            </h3>
            <Button
              type="button"
              size="sm"
              variant="outline"
              disabled={snap.is_stale || isSynthetic || disabled || applySuggestion.isPending}
              onClick={() => applySuggestion.mutate({ target_key: sugTarget, lines: sugLines })}
            >
              <Sparkles /> Apply suggested overrides
            </Button>
          </div>
          <pre className="text-muted-foreground overflow-x-auto font-mono text-xs leading-relaxed">
            {sugLines.slice(0, 5).join("\n")}
            {sugLines.length > 5 ? "\n…" : ""}
          </pre>
        </div>
      )}
      {sugLines.length === 0 && sugNote && <p className="text-warning text-xs">{sugNote}</p>}

      {snap.logs && (
        <Collapsible>
          <CollapsibleTrigger asChild>
            <Button variant="ghost" size="sm" className="text-muted-foreground">
              <Terminal /> Analysis log
            </Button>
          </CollapsibleTrigger>
          <CollapsibleContent className="pt-2">
            <LogViewer text={snap.logs} className="max-h-56" />
          </CollapsibleContent>
        </Collapsible>
      )}
    </div>
  )
}

function StatusBadge({ snap }: { snap: AnalyticsSnapshot }) {
  if (snap.is_running) return <Badge variant="accent">Analyzing</Badge>
  if (snap.is_stale) return <Badge variant="warning">Stale, rerun recommended</Badge>
  if (snap.report_exists) return <Badge variant="success">Report ready</Badge>
  return <Badge variant="secondary">Not run</Badge>
}

/** What the report was computed from and how far its numbers can be trusted. */
function SummaryBadges({
  snap,
  summary,
  isSynthetic,
}: {
  snap: AnalyticsSnapshot
  summary: AnalyticsSummary
  isSynthetic: boolean
}) {
  const lowLayers = summary.low_snr_layers ?? []
  return (
    <div className="flex flex-wrap gap-1.5">
      {snap.is_stale && <Badge variant="warning">Stale: {snap.stale_reasons.join("; ") || "inputs changed"}</Badge>}
      {isSynthetic && <Badge variant="warning">Synthetic calibration — accuracy unvalidated</Badge>}
      {!isSynthetic && summary.dataset_source === "separate" && <Badge variant="secondary">Separate analysis set</Badge>}
      {!isSynthetic && summary.dataset_source === "reused_calibration" && (
        <Badge variant="secondary">Reused calibration set</Badge>
      )}
      {summary.is_limited_diagnostic && <Badge variant="warning">Limited diagnostic (&lt; 64 samples)</Badge>}
      {!snap.is_stale && (
        <>
          {summary.coverage_status === "unavailable" && (
            <Badge variant="outline">SNR summary unavailable — open HTML report</Badge>
          )}
          {summary.coverage_status === "partial" && (
            <Badge variant="warning">
              Partial SNR coverage ({summary.analyzed_layers ?? 0}/{summary.total_layers ?? 0} layers)
            </Badge>
          )}
          {summary.coverage_status === "complete" && lowLayers.length === 0 && (
            <Badge variant="success">All analyzed layers ≥ {summary.low_snr_threshold_db ?? 10} dB</Badge>
          )}
          {lowLayers.slice(0, 6).map((l) => (
            <Badge key={l.name} variant="warning">
              {l.name}: {l.snr_db.toFixed(1)} dB{l.worst_output ? ` (${l.worst_output})` : ""}
            </Badge>
          ))}
        </>
      )}
    </div>
  )
}

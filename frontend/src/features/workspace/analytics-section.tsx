import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { ChevronDown, ExternalLink, Sparkles, Square, Terminal } from "lucide-react"
import { Link } from "react-router"
import { toast } from "sonner"

import { LogViewer } from "@/components/log-viewer"
import { StatusIndicator } from "@/components/status-indicator"
import { Alert, AlertDescription } from "@/components/ui/alert"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { queryKeys } from "@/hooks/queries"
import { api, errorMessage } from "@/lib/api"
import type { AnalyticsSummary, ConfigField, Workspace } from "@/lib/types"

import { FieldGrid } from "./config-sections"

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
  onChange: (key: string, value: unknown) => void
}) {
  const slug = ws.vendor.slug
  const queryClient = useQueryClient()

  const query = useQuery({
    queryKey: ["analytics", slug],
    queryFn: () => api.analytics(slug),
    enabled: ws.vendor.supports_analytics,
    refetchInterval: (q) => (q.state.data?.is_running ? 1500 : false),
  })

  const start = useMutation({
    mutationFn: () => api.startAnalytics(slug),
    onSuccess: (snap) => {
      queryClient.setQueryData(["analytics", slug], snap)
      queryClient.invalidateQueries({ queryKey: queryKeys.workspace(slug) })
    },
    onError: (err) => toast.error("Could not start analysis", { description: errorMessage(err) }),
  })

  const cancel = useMutation({
    mutationFn: () => api.cancelAnalytics(slug),
    onSuccess: (snap) => queryClient.setQueryData(["analytics", slug], snap),
    onError: (err) => toast.error("Cancel failed", { description: errorMessage(err) }),
  })

  const applySuggestion = useMutation({
    mutationFn: ({ target_key, lines }: { target_key: string; lines: string[] }) =>
      api.applyAnalyticsSuggestion(slug, target_key, lines),
    onSuccess: ({ workspace, analytics }) => {
      queryClient.setQueryData(queryKeys.workspace(slug), workspace)
      queryClient.setQueryData(["analytics", slug], analytics)
      toast.success("Suggested overrides applied")
    },
    onError: (err) => toast.error("Cannot apply overrides", { description: errorMessage(err) }),
  })

  if (!ws.vendor.supports_analytics) return null
  const snap = query.data
  if (!snap) return null

  const summary = snap.summary
  const isSynthetic = Boolean(
    summary?.is_synthetic ||
      summary?.dataset_source === "synthetic_random" ||
      summary?.dataset_source === "synthetic",
  )
  const isLimited = Boolean(summary?.is_limited_diagnostic)
  const lowLayers = summary?.low_snr_layers ?? []
  const sugLines = snap.suggestion?.lines ?? []
  const sugTarget = snap.suggestion?.target_key ?? ""
  const sugNote = snap.suggestion?.note ?? null
  const analyticsFields = fields.filter((f) => f.visible && f.type !== "analytics_panel")

  return (
    <Collapsible defaultOpen={snap.is_running} className="group/analytics">
      <CollapsibleTrigger className="hover:bg-muted/40 focus-visible:bg-muted/40 flex w-full items-center gap-3 px-5 py-4 text-left transition-colors outline-none">
        <span className="flex-1 text-sm font-medium">Layer noise & sensitivity analysis</span>
        {snap.is_running ? (
          <StatusIndicator tone="info">Analyzing</StatusIndicator>
        ) : snap.is_stale ? (
          <StatusIndicator tone="warning">Stale</StatusIndicator>
        ) : snap.report_exists ? (
          <StatusIndicator tone="success">Report ready</StatusIndicator>
        ) : (
          <StatusIndicator tone="neutral">Not run</StatusIndicator>
        )}
        <ChevronDown
          className="text-muted-foreground size-4 transition-transform group-data-[state=open]/analytics:rotate-180"
          aria-hidden
        />
      </CollapsibleTrigger>
      <CollapsibleContent className="space-y-4 px-5 pb-5">
        <p className="text-muted-foreground text-xs">{formatSampleStatus(summary)}</p>
        {analyticsFields.length > 0 && (
          <FieldGrid
            slug={slug}
            fields={analyticsFields}
            disabled={disabled || snap.is_running}
            onChange={onChange}
            scriptRefreshKey=""
          />
        )}
        <div className="space-y-3">
        {!snap.analytics_image_ready && (
          <Alert>
            <AlertDescription className="text-xs">
              Requires {snap.requirement_label} —{" "}
              <Link to="/sdks" className="text-foreground underline underline-offset-4">
                Manage SDKs
              </Link>
              .
            </AlertDescription>
          </Alert>
        )}

        <div className="flex flex-wrap items-center gap-2">
          {snap.is_running ? (
            <Button type="button" size="sm" variant="destructive" onClick={() => cancel.mutate()}>
              <Square className="size-3.5" aria-hidden /> Cancel analysis
            </Button>
          ) : (
            <Button
              type="button"
              size="sm"
              disabled={!snap.analytics_image_ready || disabled || snap.is_busy || start.isPending}
              onClick={() => start.mutate()}
            >
              Run analysis
            </Button>
          )}
          {snap.report_exists && (
            <Button asChild size="sm" variant="outline">
              <a href={snap.report_url} target="_blank" rel="noreferrer">
                <ExternalLink className="size-3.5" aria-hidden />
                {snap.is_stale ? "Open stale report" : "Open report"}
              </a>
            </Button>
          )}
        </div>

        {snap.error && (
          <p className="text-destructive text-xs">{snap.error}</p>
        )}

        {summary && (
          <div className="flex flex-wrap gap-1.5">
            {snap.is_stale && (
              <Badge variant="outline" className="border-yellow-500/50 text-yellow-700 dark:text-yellow-400">
                Stale: {snap.stale_reasons.join("; ") || "inputs changed"}
              </Badge>
            )}
            {isSynthetic && (
              <Badge variant="outline" className="border-yellow-500/50 text-yellow-700 dark:text-yellow-400">
                Synthetic calibration — accuracy unvalidated
              </Badge>
            )}
            {!isSynthetic && summary.dataset_source === "separate" && (
              <Badge variant="secondary">Separate analysis set</Badge>
            )}
            {!isSynthetic && summary.dataset_source === "reused_calibration" && (
              <Badge variant="secondary">Reused calibration set</Badge>
            )}
            {isLimited && (
              <Badge variant="outline" className="border-yellow-500/50 text-yellow-700 dark:text-yellow-400">
                Limited diagnostic (&lt; 64 samples)
              </Badge>
            )}
            {!snap.is_stale && summary.coverage_status === "unavailable" && (
              <Badge variant="outline">SNR summary unavailable — open HTML report</Badge>
            )}
            {!snap.is_stale && summary.coverage_status === "partial" && (
              <Badge variant="outline" className="border-yellow-500/50 text-yellow-700 dark:text-yellow-400">
                Partial SNR coverage ({summary.analyzed_layers ?? 0}/{summary.total_layers ?? 0} layers)
              </Badge>
            )}
            {!snap.is_stale &&
              summary.coverage_status === "complete" &&
              lowLayers.length === 0 && (
                <Badge variant="secondary">
                  All analyzed layers ≥ {summary.low_snr_threshold_db ?? 10} dB
                </Badge>
              )}
            {!snap.is_stale &&
              lowLayers.slice(0, 6).map((l) => (
                <Badge key={l.name} variant="outline" className="border-yellow-500/50 text-yellow-700 dark:text-yellow-400">
                  {l.name}: {l.snr_db.toFixed(1)} dB{l.worst_output ? ` (${l.worst_output})` : ""}
                </Badge>
              ))}
          </div>
        )}

        {sugLines.length > 0 && sugTarget && (
          <div className="bg-muted/20 space-y-2 rounded-lg border p-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-medium">
                Suggested overrides ({sugLines.length})
                {isSynthetic ? " — blocked for synthetic data" : snap.is_stale ? " — stale" : ""}
              </span>
              <Button
                type="button"
                size="sm"
                variant="outline"
                disabled={snap.is_stale || isSynthetic || disabled || applySuggestion.isPending}
                onClick={() => applySuggestion.mutate({ target_key: sugTarget, lines: sugLines })}
              >
                <Sparkles className="size-3.5" aria-hidden /> Apply suggested overrides
              </Button>
            </div>
            <pre className="text-muted-foreground overflow-x-auto font-mono text-[11px] leading-relaxed">
              {sugLines.slice(0, 5).join("\n")}
              {sugLines.length > 5 ? "\n…" : ""}
            </pre>
          </div>
        )}
        {sugLines.length === 0 && sugNote && (
          <p className="text-xs text-yellow-700 dark:text-yellow-400">{sugNote}</p>
        )}

        {snap.logs && (
          <Collapsible>
            <CollapsibleTrigger className="text-muted-foreground hover:text-foreground inline-flex items-center gap-1.5 text-xs">
              <Terminal className="size-3.5" aria-hidden /> Analysis log
            </CollapsibleTrigger>
            <CollapsibleContent className="pt-2">
              <LogViewer text={snap.logs} className="max-h-56" />
            </CollapsibleContent>
          </Collapsible>
        )}
        </div>
      </CollapsibleContent>
    </Collapsible>
  )
}

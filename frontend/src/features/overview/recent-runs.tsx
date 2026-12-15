import { StatusIndicator } from "@/components/status-indicator"
import { useRunParam } from "@/hooks/use-run-param"
import { formatFps, formatLatency, formatRelative, isMeasured } from "@/lib/format"
import { runStatusLabel, runStatusTone } from "@/lib/status"
import type { HistoryRow } from "@/lib/types"

/** Compact rows of the latest exports; each opens the run details. */
export function RecentRuns({ runs }: { runs: HistoryRow[] }) {
  const { openRun } = useRunParam()
  if (!runs.length) {
    return <p className="text-muted-foreground px-5 py-8 text-center text-sm">No exports yet. Open a target to convert your first model.</p>
  }
  return (
    <ul className="divide-y">
      {runs.map((run) => {
        const metrics = [formatFps(run.fps), formatLatency(run.latency_ms)].filter(Boolean).join(" · ")
        return (
          <li key={run.id}>
            <button
              type="button"
              onClick={() => openRun(run.id)}
              className="hover:bg-muted/50 focus-visible:bg-muted/50 grid w-full grid-cols-[minmax(0,1fr)_auto] items-center gap-x-4 gap-y-1 px-5 py-3 text-left transition-colors outline-none sm:grid-cols-[minmax(0,1fr)_9rem_minmax(0,12rem)_6rem]"
            >
              <span className="min-w-0">
                <span className="block truncate font-mono text-[13px]">{run.original_model_name}</span>
                <span className="text-muted-foreground block truncate text-xs">{run.vendor_name}</span>
              </span>
              <span className="justify-self-end sm:justify-self-start">
                <StatusIndicator tone={runStatusTone(run.status)}>{runStatusLabel(run.status)}</StatusIndicator>
              </span>
              <span className="text-muted-foreground col-span-2 truncate font-mono text-xs tabular-nums sm:col-span-1">
                {metrics || "—"}
                {metrics && !isMeasured(run.metric_source) && run.metric_source && <span className="ml-1.5">(est.)</span>}
              </span>
              <span className="text-muted-foreground hidden text-right text-xs sm:block">{formatRelative(run.created_at)}</span>
            </button>
          </li>
        )
      })}
    </ul>
  )
}

import { StatusIndicator } from "@/components/status-indicator"
import { TargetIcon } from "@/components/target-icon"
import { Empty, EmptyDescription, EmptyHeader, EmptyTitle } from "@/components/ui/empty"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { useRunParam } from "@/hooks/use-run-param"
import { formatFps, formatLatency, formatRelative, isMeasured } from "@/lib/format"
import { runStatusLabel, runStatusTone } from "@/lib/status"
import type { HistoryRow } from "@/lib/types"

/** The latest exports; each opens the run details. */
export function RecentRuns({ runs }: { runs: HistoryRow[] }) {
  const { openRun } = useRunParam()
  if (!runs.length) {
    return (
      <Empty className="py-8">
        <EmptyHeader>
          <EmptyTitle>No exports yet</EmptyTitle>
          <EmptyDescription>Open a target to convert your first model.</EmptyDescription>
        </EmptyHeader>
      </Empty>
    )
  }
  return (
    <Table>
      <TableHeader>
        <TableRow className="hover:bg-transparent">
          <TableHead>Model</TableHead>
          <TableHead className="hidden md:table-cell">Status</TableHead>
          <TableHead className="hidden pr-8 text-right xl:table-cell">Latency</TableHead>
          <TableHead className="text-right">Throughput</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {runs.map((run) => (
          <TableRow key={run.id} className="relative cursor-pointer" onClick={() => openRun(run.id)}>
            <TableCell className="w-full max-w-0">
              <div className="flex items-center gap-3">
                <TargetIcon slug={run.vendor_slug} className="text-muted-foreground size-4 shrink-0" />
                <div className="min-w-0">
                  <button
                    type="button"
                    className="focus-visible:ring-ring block max-w-full cursor-pointer truncate rounded-sm font-medium outline-none focus-visible:ring-2"
                    onClick={(e) => {
                      e.stopPropagation()
                      openRun(run.id)
                    }}
                  >
                    {run.original_model_name}
                  </button>
                  <p className="text-muted-foreground truncate text-xs">
                    {run.vendor_name} · {formatRelative(run.created_at)}
                  </p>
                </div>
              </div>
            </TableCell>
            <TableCell className="hidden pr-8 md:table-cell">
              <StatusIndicator tone={runStatusTone(run.status)}>{runStatusLabel(run.status)}</StatusIndicator>
            </TableCell>
            <TableCell className="text-muted-foreground hidden pr-8 text-right tabular-nums xl:table-cell">
              {formatLatency(run.latency_ms) ?? "—"}
            </TableCell>
            <TableCell className="text-right tabular-nums">
              {run.fps == null ? "—" : `${isMeasured(run.metric_source) ? "" : "≈ "}${formatFps(run.fps)}`}
            </TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  )
}

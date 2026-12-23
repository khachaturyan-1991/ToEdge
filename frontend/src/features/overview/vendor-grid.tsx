import { ArrowRight, Plus } from "lucide-react"
import { Link } from "react-router"

import { Metric } from "@/components/metric"
import { StatusIndicator } from "@/components/status-indicator"
import { TargetIcon } from "@/components/target-icon"
import { Card, CardAction, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Skeleton } from "@/components/ui/skeleton"
import { formatNumber, formatRelative, isMeasured } from "@/lib/format"
import { runStatusLabel } from "@/lib/status"
import { targetMeta } from "@/lib/targets"
import type { HistoryRow, VendorSummary } from "@/lib/types"

/** Every target as a card: what it compiles to, its last result and a way in. */
export function VendorGrid({
  vendors,
  lastRuns,
  loading,
}: {
  vendors: VendorSummary[]
  lastRuns: Map<string, HistoryRow>
  loading: boolean
}) {
  return (
    <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-3">
      {loading
        ? Array.from({ length: 6 }, (_, i) => <Skeleton key={i} className="h-36 rounded-xl" />)
        : vendors.map((v) => <VendorCard key={v.slug} vendor={v} lastRun={lastRuns.get(v.slug)} />)}
    </div>
  )
}

function VendorCard({ vendor, lastRun }: { vendor: VendorSummary; lastRun?: HistoryRow }) {
  const meta = targetMeta(vendor.slug)
  const title = meta?.title ?? vendor.title
  const sdk = vendor.installed_versions.at(0)

  return (
    <Card className="group/target has-[a:focus-visible]:ring-ring hover:ring-foreground/25 relative transition-shadow [--card-spacing:--spacing(5)] has-[a:focus-visible]:ring-2">
      <CardHeader className="grid-cols-[auto_1fr] gap-x-3 has-data-[slot=card-action]:grid-cols-[auto_1fr_auto]">
        <div className="bg-muted row-span-2 flex size-10 items-center justify-center rounded-full">
          <TargetIcon slug={vendor.slug} className="size-4" />
        </div>
        <CardTitle className="leading-tight">
          <h2>
            {/* The link stretches over the whole card. */}
            <Link
              to={vendor.ready ? `/vendors/${vendor.slug}` : `/sdks#${vendor.slug}`}
              aria-label={`${vendor.ready ? "Open" : "Set up"} ${title}`}
              className="outline-none after:absolute after:inset-0"
            >
              {title}
            </Link>
          </h2>
        </CardTitle>
        <CardDescription className="col-start-2 truncate text-xs">
          {[meta?.chipFamily ?? vendor.description, meta?.outputFormat].filter(Boolean).join(" · ")}
        </CardDescription>
        <CardAction className="col-start-3">
          <VendorState vendor={vendor} />
        </CardAction>
      </CardHeader>
      <CardContent className="mt-auto flex items-end justify-between gap-3">
        <LastExport vendor={vendor} run={lastRun} />
        <div className="flex shrink-0 items-center gap-3">
          {sdk && <span className="text-muted-foreground text-xs">SDK {sdk}</span>}
          <span
            className="bg-muted group-hover/target:bg-primary group-hover/target:text-primary-foreground flex size-9 items-center justify-center rounded-full transition-colors [&_svg]:size-4"
            aria-hidden
          >
            {vendor.ready ? <ArrowRight /> : <Plus />}
          </span>
        </div>
      </CardContent>
    </Card>
  )
}

/** The headline of the target's latest export: its throughput, or how it ended. */
function LastExport({ vendor, run }: { vendor: VendorSummary; run?: HistoryRow }) {
  if (!run)
    return (
      <p className="text-muted-foreground text-sm">{vendor.ready ? "No exports yet" : "Install the SDK to get started"}</p>
    )
  return (
    <dl className="min-w-0">
      <Metric
        label={`${run.original_model_name} · ${formatRelative(run.created_at)}`}
        value={run.fps != null ? formatNumber(run.fps) : runStatusLabel(run.status)}
        unit={run.fps == null ? null : isMeasured(run.metric_source) ? "FPS" : "FPS estimated"}
        className="[&_dt]:truncate"
      />
    </dl>
  )
}

function VendorState({ vendor }: { vendor: VendorSummary }) {
  if (vendor.busy) return <StatusIndicator tone="info">Running</StatusIndicator>
  if (vendor.ready) return <StatusIndicator tone="success">Ready</StatusIndicator>
  return <StatusIndicator tone="neutral">Not installed</StatusIndicator>
}

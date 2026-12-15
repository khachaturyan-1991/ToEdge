import { ChevronRight } from "lucide-react"
import { Link } from "react-router"

import { Panel } from "@/components/section"
import { StatusIndicator } from "@/components/status-indicator"
import { Skeleton } from "@/components/ui/skeleton"
import { formatRelative } from "@/lib/format"
import { runStatusTone } from "@/lib/status"
import type { HistoryRow, VendorSummary } from "@/lib/types"

const COLUMNS = "sm:grid-cols-[minmax(0,1fr)_7rem_9rem_7rem_1rem]"

/** Every target with its installed SDK, its most recent export and whether it can be used now. */
export function VendorList({
  vendors,
  lastRuns,
  loading,
}: {
  vendors: VendorSummary[]
  lastRuns: Map<string, HistoryRow>
  loading: boolean
}) {
  return (
    <Panel>
      <div className={`text-muted-foreground hidden gap-4 px-5 py-2.5 text-xs font-medium sm:grid ${COLUMNS}`}>
        <span>Target</span>
        <span>SDK</span>
        <span>Last export</span>
        <span>Status</span>
        <span />
      </div>
      {loading
        ? Array.from({ length: 5 }, (_, i) => (
            <div key={i} className="px-5 py-4">
              <Skeleton className="h-10" />
            </div>
          ))
        : vendors.map((v) => <VendorRow key={v.slug} vendor={v} lastRun={lastRuns.get(v.slug)} />)}
    </Panel>
  )
}

function VendorRow({ vendor, lastRun }: { vendor: VendorSummary; lastRun?: HistoryRow }) {
  const target = vendor.ready ? `/vendors/${vendor.slug}` : `/sdks#${vendor.slug}`
  return (
    <Link
      to={target}
      aria-label={`${vendor.ready ? "Open" : "Install"} ${vendor.title}`}
      className={`group hover:bg-muted/50 focus-visible:bg-muted/50 grid grid-cols-[minmax(0,1fr)_1rem] items-center gap-4 px-5 py-3.5 transition-colors outline-none ${COLUMNS}`}
    >
      <div className="min-w-0">
        <p className="text-sm font-medium">{vendor.title}</p>
        <p className="text-muted-foreground truncate text-sm">{vendor.description}</p>
        {/* Narrow screens hide the status columns, so state and last export ride under the name. */}
        <p className="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1 sm:hidden">
          <VendorState vendor={vendor} />
          {lastRun && <span className="text-muted-foreground text-xs">Last export {formatRelative(lastRun.created_at)}</span>}
        </p>
      </div>
      <span className="text-muted-foreground hidden truncate font-mono text-xs sm:block">
        {vendor.installed_versions.at(-1) ?? "—"}
      </span>
      <span className="hidden min-w-0 sm:block">
        {lastRun ? (
          <span className="flex min-w-0 flex-col">
            <span className="truncate font-mono text-xs">{lastRun.original_model_name}</span>
            <span className="text-muted-foreground text-xs">
              <StatusIndicator tone={runStatusTone(lastRun.status)} className="font-normal">
                {formatRelative(lastRun.created_at)}
              </StatusIndicator>
            </span>
          </span>
        ) : (
          <span className="text-muted-foreground text-xs">Never</span>
        )}
      </span>
      <span className="hidden sm:block">
        <VendorState vendor={vendor} />
      </span>
      <ChevronRight className="text-muted-foreground size-4 transition-transform group-hover:translate-x-0.5" aria-hidden />
    </Link>
  )
}

function VendorState({ vendor }: { vendor: VendorSummary }) {
  if (vendor.busy) return <StatusIndicator tone="info">Running</StatusIndicator>
  if (vendor.ready) return <StatusIndicator tone="success">Ready</StatusIndicator>
  return <StatusIndicator tone="neutral">Not installed</StatusIndicator>
}

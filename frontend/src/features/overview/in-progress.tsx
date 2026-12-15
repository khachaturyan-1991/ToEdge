import { ChevronRight } from "lucide-react"
import { Link } from "react-router"

import { Panel } from "@/components/section"
import { StatusIndicator } from "@/components/status-indicator"
import { useExportStatuses } from "@/hooks/queries"
import { useNow } from "@/hooks/use-now"
import { formatDuration } from "@/lib/format"
import type { ExportSnapshot, SdkStatus, VendorSummary } from "@/lib/types"

function lastLine(text: string | null | undefined): string {
  const lines = (text ?? "").split("\n").map((l) => l.trim()).filter(Boolean)
  return lines.at(-1) ?? ""
}

/** Exports and SDK builds running right now, with elapsed time and their latest log line. Hidden when idle. */
export function InProgress({ vendors, sdks }: { vendors: VendorSummary[]; sdks: SdkStatus[] }) {
  const busy = vendors.filter((v) => v.busy)
  const statuses = useExportStatuses(busy.map((v) => v.slug))
  const builds = sdks.filter((s) => s.build && (s.build.status === "running" || s.build.status === "pending"))
  const now = useNow(busy.length + builds.length > 0)

  if (!busy.length && !builds.length) return null

  return (
    <section className="space-y-3">
      <h2 className="text-sm font-medium">In progress</h2>
      <Panel>
        {busy.map((vendor, i) => (
          <ExportRow key={vendor.slug} vendor={vendor} snapshot={statuses[i]?.data} now={now} />
        ))}
        {builds.map((sdk) => (
          <Link
            key={sdk.slug}
            to={`/sdks#${sdk.slug}`}
            className="group hover:bg-muted/50 grid grid-cols-[minmax(0,1fr)_1rem] items-center gap-4 px-5 py-3.5 transition-colors"
          >
            <div className="min-w-0 space-y-1">
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                <StatusIndicator tone="info">Building SDK</StatusIndicator>
                <span className="text-sm font-medium">{sdk.title}</span>
                <span className="text-muted-foreground font-mono text-xs">{sdk.build?.tag}</span>
              </div>
              <p className="text-muted-foreground truncate font-mono text-xs">{lastLine(sdk.build?.logs) || "Starting…"}</p>
            </div>
            <ChevronRight className="text-muted-foreground size-4" aria-hidden />
          </Link>
        ))}
      </Panel>
    </section>
  )
}

function ExportRow({ vendor, snapshot, now }: { vendor: VendorSummary; snapshot?: ExportSnapshot; now: number }) {
  const started = snapshot?.started_at
  return (
    <Link
      to={`/vendors/${vendor.slug}`}
      className="group hover:bg-muted/50 grid grid-cols-[minmax(0,1fr)_auto_1rem] items-center gap-4 px-5 py-3.5 transition-colors"
    >
      <div className="min-w-0 space-y-1">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <StatusIndicator tone="info">Exporting</StatusIndicator>
          <span className="text-sm font-medium">{vendor.title}</span>
          {snapshot?.model_name && <span className="text-muted-foreground font-mono text-xs">{snapshot.model_name}</span>}
        </div>
        <p className="text-muted-foreground truncate font-mono text-xs">
          {snapshot?.orphaned ? "Reconnecting to a run started before the app restarted…" : lastLine(snapshot?.logs) || "Starting…"}
        </p>
      </div>
      <span className="font-mono text-sm tabular-nums">{started ? formatDuration(now - started) : ""}</span>
      <ChevronRight className="text-muted-foreground size-4" aria-hidden />
    </Link>
  )
}

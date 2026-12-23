import { ChevronRight } from "lucide-react"
import { Link } from "react-router"

import { Panel } from "@/components/section"
import { StatusIndicator } from "@/components/status-indicator"
import { buttonVariants } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { formatRelative } from "@/lib/format"
import { runStatusTone } from "@/lib/status"
import { cn } from "@/lib/utils"
import type { HistoryRow, VendorSummary } from "@/lib/types"

const COLUMNS = "sm:grid-cols-[minmax(0,1fr)_7rem_7.5rem_7rem_5.5rem]"

type TargetMeta = {
  title: string
  chipFamily: string
  outputFormat: string
  execution: "Local" | "Cloud"
}

const TARGET_META: Record<string, TargetMeta> = {
  qualcomm: {
    title: "Qualcomm QAIRT",
    chipFamily: "Snapdragon / Hexagon",
    outputFormat: ".bin / .cpp",
    execution: "Local",
  },
  qaihub: {
    title: "Qualcomm AI Hub",
    chipFamily: "Snapdragon",
    outputFormat: "QNN, TFLite, ONNX",
    execution: "Cloud",
  },
  hailo: {
    title: "Hailo",
    chipFamily: "Hailo-8 / 10 / 15",
    outputFormat: ".hef",
    execution: "Local",
  },
  nxp: {
    title: "NXP",
    chipFamily: "i.MX 8MP / i.MX 95",
    outputFormat: ".tflite",
    execution: "Local",
  },
  deepx: {
    title: "DEEPX",
    chipFamily: "DX-M1",
    outputFormat: ".dxnn",
    execution: "Local",
  },
  axelera: {
    title: "Axelera",
    chipFamily: "Metis AIPU",
    outputFormat: ".axm",
    execution: "Local",
  },
}

function describeTarget(vendor: VendorSummary): { title: string; subtitle: string } {
  const meta = TARGET_META[vendor.slug]
  if (meta) {
    return {
      title: meta.title,
      subtitle: `${meta.chipFamily} · ${meta.outputFormat} · ${meta.execution}`,
    }
  }
  return {
    title: vendor.title,
    subtitle: vendor.description ? `${vendor.description} · Local` : "Local",
  }
}

/** Every target with its installed SDK, its most recent run timing and an Open / Set up action. */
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
        <span className="text-right">Action</span>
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
  const actionLabel = vendor.ready ? "Open" : "Set up"
  const { title, subtitle } = describeTarget(vendor)
  return (
    <Link
      to={target}
      aria-label={`${actionLabel} ${title}`}
      className={`group hover:bg-muted/50 focus-visible:bg-muted/50 grid grid-cols-[minmax(0,1fr)_auto] items-center gap-4 px-5 py-3.5 transition-colors outline-none ${COLUMNS}`}
    >
      <div className="min-w-0">
        <p className="text-sm font-medium">{title}</p>
        <p className="text-muted-foreground truncate text-sm">{subtitle}</p>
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
          <StatusIndicator tone={runStatusTone(lastRun.status)} className="text-muted-foreground text-xs font-normal">
            {formatRelative(lastRun.created_at)}
          </StatusIndicator>
        ) : (
          <span className="text-muted-foreground text-xs">Never</span>
        )}
      </span>
      <span className="hidden sm:block">
        <VendorState vendor={vendor} />
      </span>
      <span className="flex justify-end">
        <span
          className={cn(
            buttonVariants({ variant: vendor.ready ? "outline" : "secondary", size: "xs" }),
            "pointer-events-none gap-1",
          )}
        >
          {actionLabel}
          <ChevronRight className="size-3 transition-transform group-hover:translate-x-0.5" aria-hidden />
        </span>
      </span>
    </Link>
  )
}

function VendorState({ vendor }: { vendor: VendorSummary }) {
  if (vendor.busy) return <StatusIndicator tone="info">Running</StatusIndicator>
  if (vendor.ready) return <StatusIndicator tone="success">Ready</StatusIndicator>
  return <StatusIndicator tone="neutral">Not installed</StatusIndicator>
}

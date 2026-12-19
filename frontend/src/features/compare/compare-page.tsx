import { X } from "lucide-react"
import { Link, useSearchParams } from "react-router"

import { PageHeader } from "@/components/page-header"
import { Panel, Section } from "@/components/section"
import { StatusIndicator } from "@/components/status-indicator"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import { Empty, EmptyContent, EmptyDescription, EmptyHeader, EmptyTitle } from "@/components/ui/empty"
import { Skeleton } from "@/components/ui/skeleton"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { useHistory } from "@/hooks/queries"
import { useRunParam } from "@/hooks/use-run-param"
import { formatDateTime, isMeasured, metricSourceLabel } from "@/lib/format"
import type { HistoryRow } from "@/lib/types"

import { CompareChart, type CompareDatum } from "./compare-chart"
import { MAX_COMPARE, provenanceConfig } from "./constants"

const fps = (n: number) => n.toLocaleString(undefined, { maximumFractionDigits: 1 })
const ms = (n: number) => `${n.toLocaleString(undefined, { maximumFractionDigits: 2 })} ms`

/** Short, unique row labels: vendor, plus model when models differ, plus time when still ambiguous. */
function runLabels(runs: HistoryRow[]): Map<string, string> {
  const manyModels = new Set(runs.map((r) => r.original_model_name)).size > 1
  const base = runs.map((r) => (manyModels ? `${r.vendor_name} · ${r.original_model_name}` : r.vendor_name))
  const counts = new Map<string, number>()
  base.forEach((b) => counts.set(b, (counts.get(b) ?? 0) + 1))
  return new Map(
    runs.map((r, i) => {
      const time = new Date(r.created_at).toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" })
      return [r.id, (counts.get(base[i]) ?? 0) > 1 ? `${base[i]} · ${time}` : base[i]]
    }),
  )
}

export function ComparePage() {
  const [params, setParams] = useSearchParams()
  const { openRun } = useRunParam()
  const ids = (params.get("ids") ?? "").split(",").filter(Boolean).slice(0, MAX_COMPARE)
  const { data: all, isPending } = useHistory("all", "")

  const byId = new Map((all ?? []).map((r) => [r.id, r]))
  const runs = ids.map((id) => byId.get(id)).filter((r): r is HistoryRow => Boolean(r))
  // One row order for both charts (highest throughput first), so a run sits on the same line in each.
  runs.sort((a, b) => (b.fps ?? -1) - (a.fps ?? -1))
  const labels = runLabels(runs)

  const remove = (id: string) =>
    setParams((prev) => {
      const next = new URLSearchParams(prev)
      next.set("ids", ids.filter((x) => x !== id).join(","))
      return next
    })

  if (isPending) return <Skeleton className="h-96" />

  if (runs.length < 2) {
    return (
      <Empty className="py-24">
        <EmptyHeader>
          <EmptyTitle>Pick runs to compare</EmptyTitle>
          <EmptyDescription>Select two to {MAX_COMPARE} exports in History, then choose Compare.</EmptyDescription>
        </EmptyHeader>
        <EmptyContent>
          <Button asChild>
            <Link to="/history">Open History</Link>
          </Button>
        </EmptyContent>
      </Empty>
    )
  }

  const toDatum = (r: HistoryRow, value: number | null): CompareDatum => ({
    id: r.id,
    label: labels.get(r.id) ?? r.vendor_name,
    model: r.original_model_name,
    value: value ?? 0,
    missing: value == null,
    measured: isMeasured(r.metric_source),
  })
  const measuredCount = runs.filter((r) => isMeasured(r.metric_source)).length
  const mixed = measuredCount > 0 && measuredCount < runs.length
  const models = [...new Set(runs.map((r) => r.original_model_name))]

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow={
          <Link to="/history" className="text-muted-foreground hover:text-foreground text-xs">
            ← History
          </Link>
        }
        title="Compare runs"
        description={`${runs.length} runs · ${models.length === 1 ? models[0] : `${models.length} models`}`}
      />

      {mixed && (
        <Alert>
          <AlertTitle>Measured and estimated values are mixed</AlertTitle>
          <AlertDescription>
            {measuredCount} of {runs.length} runs were measured on hardware; the rest are compiler estimates, which can
            differ a lot from real throughput. Compare measured with measured where you can.
          </AlertDescription>
        </Alert>
      )}
      {models.length > 1 && (
        <Alert>
          <AlertTitle>Different models</AlertTitle>
          <AlertDescription>These runs convert {models.length} different models, so part of any difference comes from the model, not the target.</AlertDescription>
        </Alert>
      )}

      <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-xs">
        {Object.entries(provenanceConfig).map(([key, item]) => (
          <span key={key} className="text-muted-foreground inline-flex items-center gap-2">
            <span
              className="size-2.5 rounded-[2px]"
              style={{ background: item.color }}
              aria-hidden
            />
            {item.label}
          </span>
        ))}
        <span className="text-muted-foreground">≈ marks an estimate</span>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <Panel>
          <Section title="Throughput" description="Frames per second · higher is better">
            <CompareChart data={runs.map((r) => toDatum(r, r.fps))} format={fps} />
          </Section>
        </Panel>
        <Panel>
          <Section title="Latency" description="Milliseconds per inference · lower is better">
            <CompareChart data={runs.map((r) => toDatum(r, r.latency_ms))} format={ms} />
          </Section>
        </Panel>
      </div>

      <Panel className="overflow-hidden">
        <Table>
          <TableHeader>
            <TableRow>
              {["Run", "Model", "Throughput", "Latency", "Source", "Calibration", ""].map((h) => (
                <TableHead key={h} className="text-muted-foreground h-9 text-xs">
                  {h}
                </TableHead>
              ))}
            </TableRow>
          </TableHeader>
          <TableBody>
            {runs.map((r) => (
              <TableRow key={r.id} className="cursor-pointer" onClick={() => openRun(r.id)}>
                <TableCell>
                  <div className="text-sm font-medium">{r.vendor_name}</div>
                  <div className="text-muted-foreground font-mono text-xs">{formatDateTime(r.created_at)}</div>
                </TableCell>
                <TableCell className="font-mono text-xs">{r.original_model_name}</TableCell>
                <TableCell className="font-mono text-xs tabular-nums">{r.fps != null ? `${fps(r.fps)} FPS` : "—"}</TableCell>
                <TableCell className="font-mono text-xs tabular-nums">{r.latency_ms != null ? ms(r.latency_ms) : "—"}</TableCell>
                <TableCell className="text-xs">{metricSourceLabel(r.metric_source) ?? "—"}</TableCell>
                <TableCell>
                  {r.is_synthetic || r.calibration_source === "synthetic" ? (
                    <StatusIndicator tone="warning" className="font-normal">
                      Synthetic calibration — accuracy unvalidated
                    </StatusIndicator>
                  ) : (
                    <span className="text-muted-foreground text-xs">{r.calibration_source ? "Uploaded images" : "—"}</span>
                  )}
                </TableCell>
                <TableCell className="w-10">
                  <Button
                    variant="ghost"
                    size="icon-sm"
                    aria-label={`Remove ${labels.get(r.id)} from comparison`}
                    onClick={(e) => {
                      e.stopPropagation()
                      remove(r.id)
                    }}
                  >
                    <X />
                  </Button>
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </Panel>
    </div>
  )
}

import { useState } from "react"

import type { HistoryRow, VendorSummary } from "@/lib/types"

const DAY_MS = 86_400_000

/** Four headline numbers, each computed from data the app already has. */
export function StatTiles({ vendors, runs }: { vendors: VendorSummary[]; runs: HistoryRow[] }) {
  const [now] = useState(() => Date.now())
  const within = (days: number) => runs.filter((r) => now - new Date(r.created_at).getTime() < days * DAY_MS)
  const week = within(7)
  const month = within(30).filter((r) => r.status !== "running")
  const succeeded = month.filter((r) => r.status === "completed").length
  const models = new Set(runs.map((r) => r.original_model_name)).size

  const tiles = [
    { label: "Targets ready", value: `${vendors.filter((v) => v.ready).length}`, unit: `of ${vendors.length}` },
    { label: "Exports, last 7 days", value: `${week.length}`, unit: null },
    {
      label: "Success rate, last 30 days",
      value: month.length ? `${Math.round((succeeded / month.length) * 100)}%` : "—",
      unit: month.length ? `${succeeded} of ${month.length}` : null,
    },
    { label: "Models converted", value: `${models}`, unit: null },
  ]

  return (
    <dl className="bg-border grid grid-cols-2 gap-px overflow-hidden rounded-lg border lg:grid-cols-4">
      {tiles.map((t) => (
        <div key={t.label} className="bg-card space-y-1 px-5 py-4">
          <dt className="text-muted-foreground text-xs">{t.label}</dt>
          <dd className="flex items-baseline gap-1.5">
            <span className="font-mono text-2xl font-medium tracking-tight tabular-nums">{t.value}</span>
            {t.unit && <span className="text-muted-foreground text-xs">{t.unit}</span>}
          </dd>
        </div>
      ))}
    </dl>
  )
}

import { useState } from "react"

import type { HistoryRow, VendorSummary } from "@/lib/types"

const DAY_MS = 86_400_000

/** Headline summary numbers computed from verified workspace and history data. */
export function StatTiles({ vendors, runs }: { vendors: VendorSummary[]; runs: HistoryRow[] }) {
  const [now] = useState(() => Date.now())
  const within = (days: number) => runs.filter((r) => now - new Date(r.created_at).getTime() < days * DAY_MS)
  const week = within(7)
  const month = within(30).filter((r) => r.status !== "running")
  const succeeded = month.filter((r) => r.status === "completed").length
  const identifiableModels = runs
    .filter((r) => r.status === "completed" && typeof r.model_sha256 === "string" && r.model_sha256.trim().length > 0)
    .map((r) => r.model_sha256!.trim())

  const tiles: { label: string; value: string; unit: string | null }[] = [
    { label: "Targets ready", value: `${vendors.filter((v) => v.ready).length}`, unit: `of ${vendors.length}` },
    { label: "Exports, last 7 days", value: `${week.length}`, unit: null },
    {
      label: "Success rate, last 30 days",
      value: month.length ? `${Math.round((succeeded / month.length) * 100)}%` : "—",
      unit: month.length ? `${succeeded} of ${month.length}` : null,
    },
  ]
  if (identifiableModels.length > 0) {
    tiles.push({ label: "Models converted", value: `${new Set(identifiableModels).size}`, unit: null })
  }

  return (
    <dl
      className={`bg-border grid grid-cols-1 gap-px overflow-hidden rounded-lg border sm:grid-cols-3 ${
        tiles.length === 4 ? "lg:grid-cols-4" : ""
      }`}
    >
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

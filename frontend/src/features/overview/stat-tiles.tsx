import { useState } from "react"

import { Metric } from "@/components/metric"
import { Card } from "@/components/ui/card"
import type { HistoryRow } from "@/lib/types"

const DAY_MS = 86_400_000

/** Headline summary numbers computed from the export history. */
export function StatTiles({ runs }: { runs: HistoryRow[] }) {
  const [now] = useState(() => Date.now())
  const within = (days: number) => runs.filter((r) => now - new Date(r.created_at).getTime() < days * DAY_MS)
  const week = within(7)
  const month = within(30).filter((r) => r.status !== "running")
  const succeeded = month.filter((r) => r.status === "completed").length
  const identifiableModels = runs
    .filter((r) => r.status === "completed" && typeof r.model_sha256 === "string" && r.model_sha256.trim().length > 0)
    .map((r) => r.model_sha256!.trim())

  const tiles: { label: string; value: string; unit: string | null }[] = [
    { label: "All exports", value: `${runs.length}`, unit: null },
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
    <Card className="py-0">
      <dl className="divide-border grid grid-cols-2 lg:auto-cols-fr lg:grid-flow-col lg:grid-cols-none lg:divide-x">
        {tiles.map((t) => (
          <Metric key={t.label} {...t} className="p-5" />
        ))}
      </dl>
    </Card>
  )
}

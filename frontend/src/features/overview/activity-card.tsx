import { lazy, Suspense, useState } from "react"

import { Metric } from "@/components/metric"
import { SectionCard } from "@/components/section-card"
import { Skeleton } from "@/components/ui/skeleton"
import type { HistoryRow } from "@/lib/types"

import type { ActivityDay } from "./activity-chart"

// Recharts is large, so it loads after the first paint.
const ActivityChart = lazy(() => import("./activity-chart"))

const DAYS = 7

/** Exports for each of the last seven calendar days, oldest first. */
function exportsPerDay(runs: HistoryRow[], today: Date): ActivityDay[] {
  const counts = new Map<string, number>()
  for (const run of runs) {
    const key = new Date(run.created_at).toDateString()
    counts.set(key, (counts.get(key) ?? 0) + 1)
  }
  return Array.from({ length: DAYS }, (_, i) => {
    const date = new Date(today.getFullYear(), today.getMonth(), today.getDate() - (DAYS - 1 - i))
    return {
      day: date.toLocaleDateString("en", { weekday: "narrow" }),
      date: date.toLocaleDateString("en", { weekday: "long", month: "short", day: "numeric" }),
      exports: counts.get(date.toDateString()) ?? 0,
    }
  })
}

export function ActivityCard({ runs }: { runs: HistoryRow[] }) {
  const [today] = useState(() => new Date())
  const days = exportsPerDay(runs, today)
  const total = days.reduce((sum, d) => sum + d.exports, 0)

  return (
    <SectionCard title="Your exports" description="Last 7 days" contentClassName="flex flex-1 flex-col gap-6">
      <dl>
        <Metric label="Total" value={String(total)} unit={total === 1 ? "run" : "runs"} className="[&_dd>span:first-child]:text-6xl" />
      </dl>
      <Suspense fallback={<Skeleton className="min-h-32 flex-1" />}>
        <ActivityChart days={days} />
      </Suspense>
    </SectionCard>
  )
}

import { Bar, BarChart, Cell, XAxis } from "recharts"

import { type ChartConfig, ChartContainer, ChartTooltip, ChartTooltipContent } from "@/components/ui/chart"

export type ActivityDay = { day: string; date: string; exports: number }

const config = { exports: { label: "Exports" } } satisfies ChartConfig

/** Exports per day; today carries the accent. */
export default function ActivityChart({ days }: { days: ActivityDay[] }) {
  return (
    <ChartContainer config={config} className="mt-auto aspect-auto h-36 w-full" initialDimension={{ width: 180, height: 144 }}>
      <BarChart data={days} margin={{ top: 0, right: 0, bottom: 0, left: 0 }}>
        <XAxis dataKey="day" tickLine={false} axisLine={false} interval={0} height={20} />
        <ChartTooltip
          cursor={false}
          content={<ChartTooltipContent hideIndicator labelFormatter={(_, items) => items[0]?.payload.date} />}
        />
        <Bar dataKey="exports" radius={6} minPointSize={4} isAnimationActive={false}>
          {days.map((d, i) => (
            <Cell key={d.date} fill={i === days.length - 1 ? "var(--chart-1)" : "var(--chart-5)"} />
          ))}
        </Bar>
      </BarChart>
    </ChartContainer>
  )
}

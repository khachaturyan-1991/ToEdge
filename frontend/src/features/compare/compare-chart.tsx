import { Bar, BarChart, Cell, LabelList, XAxis, YAxis } from "recharts"

import { ChartContainer, ChartTooltip } from "@/components/ui/chart"

import { useIsMobile } from "@/hooks/use-mobile"

import { provenanceConfig } from "./constants"

export type CompareDatum = {
  id: string
  label: string
  model: string
  value: number
  missing: boolean
  measured: boolean
}

const ROW_HEIGHT = 40
const BAR_SIZE = 20

/** One measure across runs as horizontal bars from a shared zero baseline, value at each tip. */
export function CompareChart({ data, format }: { data: CompareDatum[]; format: (n: number) => string }) {
  // Labels wrap onto a second line, so they may be longer than one line fits.
  const [labelWidth, maxChars] = useIsMobile() ? [120, 26] : [190, 44]
  return (
    <ChartContainer
      config={provenanceConfig}
      className="aspect-auto w-full"
      style={{ height: data.length * ROW_HEIGHT + 8 }}
      initialDimension={{ width: 480, height: data.length * ROW_HEIGHT + 8 }}
    >
      <BarChart data={data} layout="vertical" margin={{ top: 4, right: 72, bottom: 4, left: 0 }} barSize={BAR_SIZE}>
        <YAxis
          type="category"
          dataKey="label"
          width={labelWidth}
          tickLine={false}
          axisLine={false}
          tickFormatter={(v: string) => (v.length > maxChars ? `${v.slice(0, maxChars - 1)}…` : v)}
        />
        <XAxis type="number" hide domain={[0, "dataMax"]} />
        <ChartTooltip cursor={{ fill: "var(--muted)", opacity: 0.5 }} content={<CompareTooltip format={format} />} />
        <Bar dataKey="value" radius={[0, 4, 4, 0]} isAnimationActive={false}>
          {data.map((d) => (
            <Cell key={d.id} fill={d.measured ? "var(--color-measured)" : "var(--color-estimated)"} />
          ))}
          <LabelList
            dataKey="value"
            content={(props) => {
              const { x, y, width, height, index } = props as { x: number; y: number; width: number; height: number; index: number }
              const d = data[index]
              if (!d) return null
              return (
                <text
                  x={Number(x) + Number(width) + 8}
                  y={Number(y) + Number(height) / 2}
                  dominantBaseline="central"
                  className={d.missing ? "fill-muted-foreground" : "fill-foreground"}
                  style={{ fontFamily: "var(--font-mono)", fontSize: 12 }}
                >
                  {d.missing ? "no data" : `${d.measured ? "" : "≈ "}${format(d.value)}`}
                </text>
              )
            }}
          />
        </Bar>
      </BarChart>
    </ChartContainer>
  )
}

function CompareTooltip({
  active,
  payload,
  format,
}: {
  active?: boolean
  payload?: { payload: CompareDatum }[]
  format: (n: number) => string
}) {
  const d = payload?.[0]?.payload
  if (!active || !d) return null
  return (
    <div className="bg-popover text-popover-foreground ring-foreground/10 grid min-w-40 gap-1 rounded-lg px-2.5 py-1.5 text-xs shadow-xl ring-1">
      <p className="font-medium">{d.label}</p>
      <p className="text-muted-foreground font-mono">{d.model}</p>
      <p className="flex items-center gap-2">
        <span
          className="size-2.5 shrink-0 rounded-[2px]"
          style={{ background: d.measured ? "var(--color-measured)" : "var(--color-estimated)" }}
          aria-hidden
        />
        <span className="font-mono tabular-nums">{d.missing ? "no data" : format(d.value)}</span>
        <span className="text-muted-foreground">{d.measured ? "measured" : "estimate"}</span>
      </p>
    </div>
  )
}

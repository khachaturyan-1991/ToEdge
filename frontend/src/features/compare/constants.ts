import type { ChartConfig } from "@/components/ui/chart"

export const MAX_COMPARE = 6

/** Darker step = hardware-measured, lighter = compiler estimate (tokens in index.css). */
export const provenanceConfig = {
  measured: { label: "Hardware-measured", color: "var(--chart-measured)" },
  estimated: { label: "Compiler estimate", color: "var(--chart-estimated)" },
} satisfies ChartConfig

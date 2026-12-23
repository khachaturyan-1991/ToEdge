import { ChevronDown } from "lucide-react"

import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { cn } from "@/lib/utils"

type PillTone = "neutral" | "warning" | "highlight" | "success" | "info"

const PILL_CLASSES: Record<PillTone, string> = {
  neutral: "border-border bg-muted/40 text-muted-foreground",
  warning: "border-yellow-500/40 bg-yellow-500/10 text-yellow-700 dark:text-yellow-400",
  highlight: "border-primary/40 bg-primary/10 text-primary",
  success: "border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-400",
  info: "border-sky-500/40 bg-sky-500/10 text-sky-700 dark:text-sky-400",
}

const DOT_CLASSES: Record<Exclude<PillTone, "neutral">, string> = {
  warning: "bg-yellow-500",
  highlight: "bg-primary",
  success: "bg-emerald-500",
  info: "bg-sky-500",
}

export function CollapsiblePill({ tone = "neutral", children }: { tone?: PillTone; children: React.ReactNode }) {
  return (
    <span className={cn("inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs", PILL_CLASSES[tone])}>
      {tone !== "neutral" && <span className={cn("size-1.5 rounded-full", DOT_CLASSES[tone])} aria-hidden />}
      {children}
    </span>
  )
}

export function CollapsibleCard({
  icon,
  title,
  subtitle,
  badges,
  accent = "default",
  defaultOpen = false,
  className,
  contentClassName,
  children,
}: {
  icon: React.ReactNode
  title: React.ReactNode
  subtitle?: React.ReactNode
  badges?: React.ReactNode
  accent?: "default" | "warning"
  defaultOpen?: boolean
  className?: string
  contentClassName?: string
  children: React.ReactNode
}) {
  return (
    <Collapsible
      defaultOpen={defaultOpen}
      className={cn(
        "group/card bg-card/70 overflow-hidden rounded-lg border border-l-2 transition-colors",
        accent === "warning" ? "border-l-yellow-500/80" : "border-l-primary/50",
        className,
      )}
    >
      <CollapsibleTrigger
        className={cn(
          "focus-visible:ring-ring/60 flex w-full items-center gap-3 px-4 py-3.5 text-left transition-colors outline-none focus-visible:ring-2 focus-visible:ring-inset",
          accent === "warning"
            ? "hover:bg-yellow-500/5 group-data-[state=open]/card:bg-yellow-500/5"
            : "hover:bg-muted/40 group-data-[state=open]/card:bg-muted/30",
        )}
      >
        <div className="bg-muted/40 text-muted-foreground flex size-9 shrink-0 items-center justify-center rounded-md border">
          {icon}
        </div>
        <div className="min-w-0 flex-1 space-y-0.5">
          <div className="text-foreground truncate text-sm font-medium">{title}</div>
          {subtitle && <p className="text-muted-foreground truncate text-xs">{subtitle}</p>}
        </div>
        {badges && <div className="flex shrink-0 items-center gap-2">{badges}</div>}
        <span className="bg-muted/40 text-muted-foreground flex size-8 shrink-0 items-center justify-center rounded-md border">
          <ChevronDown
            className="size-4 transition-transform group-data-[state=open]/card:rotate-180"
            aria-hidden
          />
        </span>
      </CollapsibleTrigger>
      <CollapsibleContent className={cn("space-y-4 border-t p-5", contentClassName)}>
        {children}
      </CollapsibleContent>
    </Collapsible>
  )
}

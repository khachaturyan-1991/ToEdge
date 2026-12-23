import type { Tone } from "@/lib/status"
import { cn } from "@/lib/utils"

const DOT: Record<Tone, string> = {
  success: "bg-success",
  warning: "bg-warning",
  danger: "bg-destructive",
  info: "bg-primary",
  neutral: "bg-muted-foreground/40",
}

/** A coloured dot and a label. Colour is reserved for state; the text stays neutral. */
export function StatusIndicator({ tone, children, className }: { tone: Tone; children: React.ReactNode; className?: string }) {
  return (
    <span className={cn("text-muted-foreground inline-flex items-center gap-2 text-xs font-medium whitespace-nowrap", className)}>
      <span className="relative flex size-1.5 shrink-0" aria-hidden>
        {tone === "info" && (
          <span className={cn("absolute inline-flex size-full animate-ping rounded-full opacity-60 motion-reduce:animate-none", DOT.info)} />
        )}
        <span className={cn("relative inline-flex size-1.5 rounded-full", DOT[tone])} />
      </span>
      {children}
    </span>
  )
}

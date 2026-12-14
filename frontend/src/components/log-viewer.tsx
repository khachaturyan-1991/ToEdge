import { useEffect, useRef } from "react"

import { cn } from "@/lib/utils"

/**
 * Monospace log output that follows new lines while the reader is at the bottom,
 * and stops following when they scroll up to read.
 */
export function LogViewer({ text, className, emptyText = "No output yet." }: { text: string; className?: string; emptyText?: string }) {
  const ref = useRef<HTMLPreElement>(null)
  const stick = useRef(true)

  useEffect(() => {
    const el = ref.current
    if (el && stick.current) el.scrollTop = el.scrollHeight
  }, [text])

  return (
    <pre
      ref={ref}
      onScroll={(e) => {
        const el = e.currentTarget
        stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24
      }}
      className={cn(
        "bg-muted/50 text-muted-foreground max-h-80 min-h-24 overflow-auto rounded-lg border p-3 font-mono text-xs leading-relaxed whitespace-pre-wrap",
        className,
      )}
      aria-live="polite"
      tabIndex={0}
    >
      {text || emptyText}
    </pre>
  )
}

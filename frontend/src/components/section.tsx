import { cn } from "@/lib/utils"

/** One titled block inside a panel; panels stack sections with hairline dividers. */
export function Section({
  title,
  description,
  meta,
  children,
  className,
}: {
  title: React.ReactNode
  description?: React.ReactNode
  meta?: React.ReactNode
  children?: React.ReactNode
  className?: string
}) {
  return (
    <section className={cn("space-y-4 p-5", className)}>
      <header className="flex items-start justify-between gap-4 lg:min-h-11">
        <div className="min-w-0 space-y-1">
          <h2 className="text-sm font-medium">{title}</h2>
          {description && <p className="text-muted-foreground text-sm">{description}</p>}
        </div>
        {meta && <div className="flex shrink-0 items-center gap-2">{meta}</div>}
      </header>
      {children}
    </section>
  )
}

/** A bordered surface whose children are separated by dividers. */
export function Panel({ children, className }: { children: React.ReactNode; className?: string }) {
  return <div className={cn("bg-card text-card-foreground divide-y rounded-lg border", className)}>{children}</div>
}

/** Page title row: heading, one-line description and right-aligned actions. */
export function PageHeader({
  icon,
  title,
  titleAddon,
  description,
  actions,
}: {
  icon?: React.ReactNode
  title: React.ReactNode
  titleAddon?: React.ReactNode
  description?: React.ReactNode
  actions?: React.ReactNode
}) {
  return (
    <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
      <div className="flex min-w-0 items-center gap-4">
        {icon && (
          <div className="bg-primary/15 text-primary-text dark:bg-primary dark:text-primary-foreground flex size-12 shrink-0 items-center justify-center rounded-full [&_svg]:size-5">
            {icon}
          </div>
        )}
        <div className="min-w-0 space-y-1">
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="font-heading text-2xl font-medium tracking-tight">{title}</h1>
            {titleAddon}
          </div>
          {description && <p className="text-muted-foreground max-w-2xl text-sm">{description}</p>}
        </div>
      </div>
      {actions && <div className="flex shrink-0 flex-wrap items-center gap-2">{actions}</div>}
    </div>
  )
}

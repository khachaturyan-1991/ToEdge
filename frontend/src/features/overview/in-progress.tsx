import { ChevronRight } from "lucide-react"
import { Link } from "react-router"

import { TargetIcon } from "@/components/target-icon"
import { Card } from "@/components/ui/card"
import { Item, ItemActions, ItemContent, ItemDescription, ItemFooter, ItemMedia, ItemTitle } from "@/components/ui/item"
import { Progress } from "@/components/ui/progress"
import { useExportStatuses } from "@/hooks/queries"
import { useNow } from "@/hooks/use-now"
import { formatDuration, lastLine } from "@/lib/format"
import type { SdkStatus, VendorSummary } from "@/lib/types"

/** Exports and SDK builds running right now, with elapsed time and their latest log line. Hidden when idle. */
export function InProgress({ vendors, sdks }: { vendors: VendorSummary[]; sdks: SdkStatus[] }) {
  const busy = vendors.filter((v) => v.busy)
  const statuses = useExportStatuses(busy.map((v) => v.slug))
  const builds = sdks.filter((s) => s.build && (s.build.status === "running" || s.build.status === "pending"))
  const now = useNow(busy.length + builds.length > 0)

  if (!busy.length && !builds.length) return null

  return (
    <section aria-label="In progress" className="space-y-3">
      {busy.map((vendor, i) => {
        const snapshot = statuses[i]?.data
        return (
          <JobCard
            key={vendor.slug}
            to={`/vendors/${vendor.slug}`}
            slug={vendor.slug}
            title={`Exporting ${snapshot?.model_name ?? "model"} for ${vendor.title}`}
            detail={
              snapshot?.orphaned
                ? "Reconnecting to a run started before the app restarted…"
                : lastLine(snapshot?.logs) || "Starting…"
            }
            elapsed={snapshot?.started_at ? formatDuration(now - snapshot.started_at) : undefined}
          />
        )
      })}
      {builds.map((sdk) => (
        <JobCard
          key={sdk.slug}
          to={`/sdks#${sdk.slug}`}
          slug={sdk.slug}
          title={`Building SDK ${sdk.build?.tag ?? sdk.title}`}
          detail={lastLine(sdk.build?.logs) || "Starting…"}
        />
      ))}
    </section>
  )
}

function JobCard({
  to,
  slug,
  title,
  detail,
  elapsed,
}: {
  to: string
  slug: string
  title: string
  detail: string
  elapsed?: string
}) {
  return (
    <Card className="py-0">
      <Item asChild className="rounded-xl px-5 py-4">
        <Link to={to}>
          <ItemMedia variant="tile" className="bg-primary/10 text-primary-text">
            <TargetIcon slug={slug} />
          </ItemMedia>
          <ItemContent className="min-w-0">
            <ItemTitle>{title}</ItemTitle>
            <ItemDescription className="line-clamp-1 font-mono text-xs">{detail}</ItemDescription>
          </ItemContent>
          <ItemActions>
            {elapsed && <span className="font-heading text-xl font-light tabular-nums">{elapsed}</span>}
            <ChevronRight className="text-muted-foreground size-4" aria-hidden />
          </ItemActions>
          <ItemFooter>
            <Progress aria-label={title} />
          </ItemFooter>
        </Link>
      </Item>
    </Card>
  )
}

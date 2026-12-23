import { ArrowRight } from "lucide-react"
import { Link } from "react-router"

import { PageHeader } from "@/components/page-header"
import { Panel } from "@/components/section"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { useHistory, useSdks, useVendors } from "@/hooks/queries"
import { errorMessage } from "@/lib/api"
import type { HistoryRow } from "@/lib/types"

import { InProgress } from "./in-progress"
import { RecentRuns } from "./recent-runs"
import { VendorList } from "./vendor-list"

export function OverviewPage() {
  const vendorsQuery = useVendors()
  const { data: runs } = useHistory("all", "")
  const { data: sdkOverview } = useSdks()
  const vendors = (vendorsQuery.data ?? []).filter((v) => v.enabled)
  const readyCount = vendors.filter((v) => v.ready).length

  // History is newest-first, so the first row per vendor is its latest export.
  const lastRuns = new Map<string, HistoryRow>()
  for (const run of runs ?? []) if (!lastRuns.has(run.vendor_slug)) lastRuns.set(run.vendor_slug, run)

  return (
    <div className="space-y-10">
      <PageHeader
        title="Choose a target"
        titleAddon={
          !vendorsQuery.isPending && vendors.length > 0 ? (
            <Badge variant="secondary" className="font-mono text-xs font-normal tabular-nums">
              {readyCount} of {vendors.length} ready
            </Badge>
          ) : undefined
        }
        description="Compile ONNX models for edge accelerators. Every toolchain runs locally in its own container."
        actions={
          <Button variant="outline" size="sm" asChild>
            <Link to="/sdks">Manage SDKs</Link>
          </Button>
        }
      />

      {vendorsQuery.error && (
        <Alert variant="destructive">
          <AlertTitle>Could not load targets</AlertTitle>
          <AlertDescription>{errorMessage(vendorsQuery.error)}</AlertDescription>
        </Alert>
      )}

      {!vendorsQuery.isPending && vendors.length > 0 && readyCount === 0 && (
        <Alert>
          <AlertTitle>No SDK installed</AlertTitle>
          <AlertDescription>
            <p>
              Build at least one vendor SDK image before converting.{" "}
              <Link to="/sdks" className="text-foreground font-medium underline underline-offset-4">
                Manage SDKs
              </Link>
            </p>
          </AlertDescription>
        </Alert>
      )}

      <InProgress vendors={vendors} sdks={sdkOverview?.sdks ?? []} />

      <section className="space-y-3">
        <h2 className="text-sm font-medium">Targets</h2>
        <VendorList vendors={vendors} lastRuns={lastRuns} loading={vendorsQuery.isPending} />
      </section>

      <section className="space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-medium">Recent exports</h2>
          <Button variant="ghost" size="sm" asChild className="text-muted-foreground -mr-2">
            <Link to="/history">
              All history <ArrowRight />
            </Link>
          </Button>
        </div>
        <Panel>
          <RecentRuns runs={(runs ?? []).slice(0, 6)} />
        </Panel>
      </section>
    </div>
  )
}

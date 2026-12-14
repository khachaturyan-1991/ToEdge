import { ChevronRight } from "lucide-react"
import { Link } from "react-router"

import { PageHeader } from "@/components/page-header"
import { Panel } from "@/components/section"
import { StatusIndicator } from "@/components/status-indicator"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { useVendors } from "@/hooks/queries"
import { errorMessage } from "@/lib/api"
import type { VendorSummary } from "@/lib/types"

export function VendorsPage() {
  const { data, isPending, error } = useVendors()
  const vendors = (data ?? []).filter((v) => v.enabled)
  const readyCount = vendors.filter((v) => v.ready).length

  return (
    <div className="space-y-8">
      <PageHeader
        title="Vendors"
        description="Choose the target you want to compile an ONNX model for. Every toolchain runs locally in its own container."
        actions={
          <Button variant="outline" size="sm" asChild>
            <Link to="/sdks">Manage SDKs</Link>
          </Button>
        }
      />

      {error && (
        <Alert variant="destructive">
          <AlertTitle>Could not load vendors</AlertTitle>
          <AlertDescription>{errorMessage(error)}</AlertDescription>
        </Alert>
      )}

      {!isPending && vendors.length > 0 && readyCount === 0 && (
        <Alert>
          <AlertTitle>No SDK installed</AlertTitle>
          <AlertDescription>
            <p>
              Build at least one vendor SDK image before converting.{" "}
              <Link to="/sdks" className="text-foreground font-medium underline underline-offset-4">
                Open SDKs
              </Link>
            </p>
          </AlertDescription>
        </Alert>
      )}

      <Panel>
        <div className="text-muted-foreground hidden grid-cols-[minmax(0,1fr)_10rem_8rem_1rem] gap-4 px-5 py-2.5 text-xs font-medium sm:grid">
          <span>Target</span>
          <span>Installed SDK</span>
          <span>Status</span>
          <span />
        </div>
        {isPending
          ? Array.from({ length: 5 }, (_, i) => (
              <div key={i} className="px-5 py-4">
                <Skeleton className="h-10" />
              </div>
            ))
          : vendors.map((v) => <VendorRow key={v.slug} vendor={v} />)}
      </Panel>
    </div>
  )
}

function VendorRow({ vendor }: { vendor: VendorSummary }) {
  const target = vendor.ready ? `/vendors/${vendor.slug}` : `/sdks#${vendor.slug}`
  return (
    <Link
      to={target}
      aria-label={`${vendor.ready ? "Open" : "Install"} ${vendor.title}`}
      className="group hover:bg-muted/50 focus-visible:bg-muted/50 grid grid-cols-[minmax(0,1fr)_1rem] items-center gap-4 px-5 py-4 transition-colors outline-none sm:grid-cols-[minmax(0,1fr)_10rem_8rem_1rem]"
    >
      <div className="min-w-0">
        <p className="text-sm font-medium">{vendor.title}</p>
        <p className="text-muted-foreground truncate text-sm">{vendor.description}</p>
      </div>
      <span className="text-muted-foreground hidden truncate font-mono text-xs sm:block">
        {vendor.installed_versions.length ? vendor.installed_versions.join(", ") : "—"}
      </span>
      <span className="hidden sm:block">
        {vendor.busy ? (
          <StatusIndicator tone="info">Running</StatusIndicator>
        ) : vendor.ready ? (
          <StatusIndicator tone="success">Ready</StatusIndicator>
        ) : (
          <StatusIndicator tone="neutral">Not installed</StatusIndicator>
        )}
      </span>
      <ChevronRight
        className="text-muted-foreground size-4 transition-transform group-hover:translate-x-0.5"
        aria-hidden
      />
    </Link>
  )
}

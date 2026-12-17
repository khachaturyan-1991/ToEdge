import { ArrowLeft } from "lucide-react"
import { Link, useParams } from "react-router"

import { PageHeader } from "@/components/page-header"
import { Panel } from "@/components/section"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import { Spinner } from "@/components/ui/spinner"
import { useUpdateField, useWorkspace } from "@/hooks/queries"
import { errorMessage } from "@/lib/api"
import type { Workspace } from "@/lib/types"

import { AnalyticsSection } from "./analytics-section"
import { CalibrationSection } from "./calibration-section"
import { ConfigSections } from "./config-sections"
import { ExportPanel } from "./export-panel"
import { ModelSection } from "./model-section"
import { PreflightSection } from "./preflight-section"

export function WorkspacePage() {
  const { slug = "" } = useParams()
  const { data: ws, isPending, error } = useWorkspace(slug)

  if (isPending) return <WorkspaceSkeleton />
  if (error || !ws)
    return (
      <Alert variant="destructive">
        <AlertTitle>Workspace unavailable</AlertTitle>
        <AlertDescription>
          <p>
            {errorMessage(error)}{" "}
            <Link to="/" className="underline underline-offset-4">
              Back to vendors
            </Link>
          </p>
        </AlertDescription>
      </Alert>
    )
  return <WorkspaceView ws={ws} />
}

function WorkspaceView({ ws }: { ws: Workspace }) {
  const update = useUpdateField(ws.vendor.slug)
  const locked = ws.busy

  return (
    <div className="space-y-8">
      <PageHeader
        eyebrow={
          <Link
            to="/"
            className="text-muted-foreground hover:text-foreground inline-flex items-center gap-1 text-xs transition-colors"
          >
            <ArrowLeft className="size-3" aria-hidden /> Main
          </Link>
        }
        title={ws.vendor.title}
        titleAddon={
          <Select
            value={ws.sdk.version}
            onValueChange={(v) => update.mutate({ key: "docker_version", value: v })}
            disabled={locked || ws.sdk.options.length < 2}
          >
            <SelectTrigger aria-label="SDK version" title={ws.sdk.image} className="h-8 w-auto min-w-28 font-mono text-xs">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {ws.sdk.options.map((v) => (
                <SelectItem key={v} value={v}>
                  {v}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        }
        description={ws.vendor.description}
        actions={
          <span className="text-muted-foreground flex items-center gap-2 text-xs" aria-live="polite">
            {update.isPending ? (
              <>
                <Spinner className="size-3" /> Saving
              </>
            ) : (
              "Saved automatically"
            )}
          </span>
        }
      />

      {ws.sdk.notice && (
        <Alert>
          <AlertDescription>
            {ws.sdk.notice}{" "}
            <Link to={`/sdks#${ws.vendor.slug}`} className="text-foreground underline underline-offset-4">
              Open SDKs
            </Link>
          </AlertDescription>
        </Alert>
      )}
      {ws.load_warning && (
        <Alert>
          <AlertDescription>{ws.load_warning}</AlertDescription>
        </Alert>
      )}
      {locked && (
        <Alert>
          <AlertTitle>Settings are locked</AlertTitle>
          <AlertDescription>An export or analysis is running for {ws.vendor.name}. Settings unlock when it finishes.</AlertDescription>
        </Alert>
      )}

      <div className="grid grid-cols-1 items-start gap-6 xl:grid-cols-[minmax(0,1fr)_22rem]">
        <Panel>
          {ws.vendor.uses_local_calibration ? (
            <div className="grid grid-cols-1 divide-y lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)] lg:divide-x lg:divide-y-0">
              <ModelSection ws={ws} disabled={locked} />
              <CalibrationSection ws={ws} disabled={locked} />
            </div>
          ) : (
            <ModelSection ws={ws} disabled={locked} />
          )}
          <PreflightSection ws={ws} />
          <AnalyticsSection ws={ws} disabled={locked} />
          <ConfigSections
            ws={ws}
            slug={ws.vendor.slug}
            fields={ws.fields}
            advancedModified={ws.advanced_modified}
            disabled={locked}
            onChange={(key, value) => update.mutate({ key, value })}
          />
        </Panel>

        <div className="contents xl:sticky xl:top-18 xl:block xl:space-y-4">
          <div className="order-first xl:order-none">
            <ExportPanel ws={ws} />
          </div>
          <div className="order-last xl:order-none">
            <p className="text-muted-foreground px-1 text-xs leading-relaxed">
              Need the legacy layout? Open the{" "}
              <a href={ws.classic_url} className="text-foreground underline underline-offset-4">
                classic workspace
              </a>
              .
            </p>
          </div>
        </div>
      </div>
    </div>
  )
}

function WorkspaceSkeleton() {
  return (
    <div className="space-y-8">
      <Skeleton className="h-14 w-72" />
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-[minmax(0,1fr)_22rem]">
        <Skeleton className="h-[32rem]" />
        <Skeleton className="h-72" />
      </div>
    </div>
  )
}

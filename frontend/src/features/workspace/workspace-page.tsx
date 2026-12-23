import { useCallback } from "react"
import { Link, useParams } from "react-router"

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Skeleton } from "@/components/ui/skeleton"
import { useUpdateField, useWorkspace } from "@/hooks/queries"
import { errorMessage } from "@/lib/api"
import type { Workspace } from "@/lib/types"
import { cn } from "@/lib/utils"

import { CalibrationSection } from "./calibration-section"
import { ExportPanel } from "./export-panel"
import { groupWorkspaceFields } from "./fields"
import { ModelSection } from "./model-section"
import { PendingSavesProvider, usePendingSaves } from "./pending-saves"
import { SettingsCard } from "./settings-card"
import { WorkspaceHeader } from "./workspace-header"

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
              Back to targets
            </Link>
          </p>
        </AlertDescription>
      </Alert>
    )
  return <WorkspaceView ws={ws} />
}

function WorkspaceView({ ws }: { ws: Workspace }) {
  const update = useUpdateField(ws.vendor.slug)
  const mutateField = useCallback(
    (key: string, value: unknown) => update.mutateAsync({ key, value }),
    [update],
  )
  return (
    <PendingSavesProvider mutateField={mutateField}>
      <WorkspaceContent ws={ws} />
    </PendingSavesProvider>
  )
}

function WorkspaceContent({ ws }: { ws: Workspace }) {
  const { saveField } = usePendingSaves()
  const fields = groupWorkspaceFields(ws)

  return (
    <div className="space-y-5">
      <WorkspaceHeader ws={ws} fields={fields.header} />
      <WorkspaceAlerts ws={ws} />

      <div className="grid grid-cols-1 items-start gap-4 xl:grid-cols-[minmax(0,1fr)_24rem]">
        <div className="min-w-0 space-y-4">
          <div className={cn("grid grid-cols-1 gap-4", ws.vendor.uses_local_calibration && "lg:grid-cols-2")}>
            <ModelSection ws={ws} disabled={ws.busy} />
            {ws.vendor.uses_local_calibration && <CalibrationSection ws={ws} disabled={ws.busy} />}
          </div>
          <SettingsCard ws={ws} fields={fields} disabled={ws.busy} onChange={saveField} />
        </div>
        <ExportPanel ws={ws} outputFields={fields.output} className="xl:sticky xl:top-18" />
      </div>
    </div>
  )
}

function WorkspaceAlerts({ ws }: { ws: Workspace }) {
  return (
    <>
      {ws.sdk.notice && (
        <Alert>
          <AlertDescription>
            <p>
              {ws.sdk.notice} <Link to={`/sdks#${ws.vendor.slug}`}>Manage SDKs</Link>
            </p>
          </AlertDescription>
        </Alert>
      )}
      {ws.load_warning && (
        <Alert>
          <AlertDescription>{ws.load_warning}</AlertDescription>
        </Alert>
      )}
    </>
  )
}

function WorkspaceSkeleton() {
  return (
    <div className="space-y-5">
      <Skeleton className="h-14 w-72" />
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1fr)_24rem]">
        <Skeleton className="h-[32rem]" />
        <Skeleton className="h-72" />
      </div>
    </div>
  )
}

import { ArrowLeft } from "lucide-react"
import { Link, useParams } from "react-router"

import { PageHeader } from "@/components/page-header"
import { Panel, Section } from "@/components/section"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Field, FieldDescription, FieldLabel } from "@/components/ui/field"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import { Spinner } from "@/components/ui/spinner"
import { useUpdateField, useWorkspace } from "@/hooks/queries"
import { errorMessage } from "@/lib/api"
import type { Workspace } from "@/lib/types"

import { CalibrationSection } from "./calibration-section"
import { ConfigSections } from "./config-sections"
import { ExportPanel } from "./export-panel"
import { ModelSection } from "./model-section"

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
            <ArrowLeft className="size-3" aria-hidden /> Overview
          </Link>
        }
        title={ws.vendor.title}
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
          <ModelSection ws={ws} disabled={locked} />
          {ws.vendor.uses_local_calibration && <CalibrationSection ws={ws} disabled={locked} />}
          <SdkSection ws={ws} disabled={locked} onChange={(v) => update.mutate({ key: "docker_version", value: v })} />
          <ConfigSections
            fields={ws.fields}
            advancedModified={ws.advanced_modified}
            disabled={locked}
            onChange={(key, value) => update.mutate({ key, value })}
          />
        </Panel>

        {/* Wide screens: a sticky side column. Narrow screens: the column dissolves so Export
            leads the page and the classic-tools note trails it. */}
        <div className="contents xl:sticky xl:top-18 xl:block xl:space-y-4">
          <div className="order-first xl:order-none">
            <ExportPanel ws={ws} />
          </div>
          <div className="order-last xl:order-none">
            <ClassicToolsNote ws={ws} />
          </div>
        </div>
      </div>
    </div>
  )
}

function SdkSection({ ws, disabled, onChange }: { ws: Workspace; disabled: boolean; onChange: (version: string) => void }) {
  return (
    <Section title="SDK">
      <Field>
        <FieldLabel htmlFor="sdk-version">Version</FieldLabel>
        <Select value={ws.sdk.version} onValueChange={onChange} disabled={disabled || ws.sdk.options.length < 2}>
          <SelectTrigger id="sdk-version" className="w-full sm:w-56">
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
        <FieldDescription>
          Runs in <span className="text-foreground font-mono text-xs">{ws.sdk.image}</span>
        </FieldDescription>
        {ws.sdk.notice && (
          <p className="text-xs text-amber-700 dark:text-amber-400">
            {ws.sdk.notice}{" "}
            <Link to={`/sdks#${ws.vendor.slug}`} className="text-foreground underline underline-offset-4">
              Open SDKs
            </Link>
          </p>
        )}
      </Field>
    </Section>
  )
}

/** Tools not yet ported to this interface stay one click away in the classic workspace. */
function ClassicToolsNote({ ws }: { ws: Workspace }) {
  const tools = [
    ws.vendor.supports_analytics && "Layer-noise analysis",
    ws.vendor.supports_preflight && "environment preflight",
    ws.fields.some((f) => f.type === "file") && "model-script upload",
    "calibration preview",
  ].filter(Boolean) as string[]
  const list = tools.length > 1 ? `${tools.slice(0, -1).join(", ")} and ${tools.at(-1)}` : tools[0]
  const sentence = list.charAt(0).toUpperCase() + list.slice(1)

  return (
    <p className="text-muted-foreground px-1 text-xs leading-relaxed">
      {sentence} {tools.length > 1 ? "are" : "is"} in the{" "}
      <a href={ws.classic_url} className="text-foreground underline underline-offset-4">
        classic workspace
      </a>
      .
    </p>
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

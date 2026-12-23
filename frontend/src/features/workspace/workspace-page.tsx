import { useMutation, useQueryClient } from "@tanstack/react-query"
import { ArrowLeft, Download, Image as ImageIcon, Upload } from "lucide-react"
import { useCallback, useRef } from "react"
import { Link, useParams } from "react-router"
import { toast } from "sonner"

import { CollapsibleCard, CollapsiblePill } from "@/components/collapsible-card"
import { PageHeader } from "@/components/page-header"
import { Panel, Section } from "@/components/section"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import { Spinner } from "@/components/ui/spinner"
import { queryKeys, useUpdateField, useWorkspace } from "@/hooks/queries"
import { api, errorMessage } from "@/lib/api"
import type { Workspace } from "@/lib/types"

import { AnalyticsSection } from "./analytics-section"
import { CalibrationSection, PreprocessingPreview } from "./calibration-section"
import { ConfigSections, FieldGrid, ModifiedCount } from "./config-sections"
import { ExportPanel } from "./export-panel"
import { ModelSection } from "./model-section"
import { PendingSavesProvider, usePendingSaves } from "./pending-saves"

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

const HEADER_TARGET_KEYS = new Set(["target.soc", "hardware.hw_arch", "target.npu", "target.device"])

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
  const { saving, saveField: onFieldChange } = usePendingSaves()
  const queryClient = useQueryClient()
  const recipeInputRef = useRef<HTMLInputElement>(null)
  const locked = ws.busy

  const importRecipe = useMutation({
    mutationFn: (file: File) => api.importRecipe(ws.vendor.slug, file),
    onSuccess: (updated) => {
      queryClient.setQueryData(queryKeys.workspace(ws.vendor.slug), updated)
      queryClient.invalidateQueries({ queryKey: ["calibration-preview", ws.vendor.slug] })
      queryClient.invalidateQueries({ queryKey: ["analytics", ws.vendor.slug] })
      toast.success("Recipe imported")
    },
    onError: (err) => toast.error("Recipe import failed", { description: errorMessage(err) }),
  })
  const targetField = ws.fields.find((f) => f.visible && f.type === "select" && HEADER_TARGET_KEYS.has(f.key))
  const runtimeProfileField = ws.fields.find(
    (f) => f.visible && f.type === "select" && f.key === "target.runtime_profile",
  )
  const remainingFields = ws.fields.filter(
    (f) => f.key !== targetField?.key && f.key !== runtimeProfileField?.key,
  )
  const isTargetField = (f: (typeof remainingFields)[number]) =>
    f.visible && !f.advanced && f.type !== "folder" && f.section === "Target"
  const isPreprocessingField = (f: (typeof remainingFields)[number]) =>
    f.visible && !f.advanced && f.type !== "folder" && (f.section === "Image Preprocessing" || f.key.startsWith("calibration.preprocessing."))
  const isAnalyticsField = (f: (typeof remainingFields)[number]) =>
    ws.vendor.supports_analytics && (f.section === "Analytics" || f.key.startsWith("analytics."))
  const isOutputField = (f: (typeof remainingFields)[number]) =>
    f.visible && !f.advanced && f.section === "Output"

  const targetFields = remainingFields.filter(isTargetField)
  const preprocessingFields = remainingFields.filter((f) => !isTargetField(f) && isPreprocessingField(f))
  const analyticsFields = remainingFields.filter((f) => !isTargetField(f) && !isPreprocessingField(f) && isAnalyticsField(f))
  const outputFields = remainingFields.filter((f) => !isTargetField(f) && !isPreprocessingField(f) && !isAnalyticsField(f) && isOutputField(f))
  const configFields = remainingFields.filter(
    (f) => !isTargetField(f) && !isPreprocessingField(f) && !isAnalyticsField(f) && !isOutputField(f),
  )

  return (
    <div className="space-y-8">
      <PageHeader
        eyebrow={
          <Link
            to="/"
            className="text-muted-foreground hover:text-foreground inline-flex items-center gap-1 text-xs transition-colors"
          >
            <ArrowLeft className="size-3" aria-hidden /> Targets
          </Link>
        }
        title={ws.vendor.title}
        titleAddon={
          targetField || runtimeProfileField ? (
            <div className="flex flex-wrap items-center gap-2">
              {targetField && (
                <Select
                  value={String(targetField.value ?? targetField.default ?? "")}
                  onValueChange={(v) => onFieldChange(targetField.key, v)}
                  disabled={locked || (targetField.options?.length ?? 0) < 2}
                >
                  <SelectTrigger
                    aria-label={targetField.label}
                    title={targetField.help ?? targetField.label}
                    className="h-8 w-auto min-w-28 font-mono text-xs"
                  >
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {targetField.options.map((opt) => {
                      const val = String(opt.value)
                      return (
                        <SelectItem key={val} value={val}>
                          {opt.label}
                        </SelectItem>
                      )
                    })}
                  </SelectContent>
                </Select>
              )}
              {runtimeProfileField && (
                <Select
                  value={String(runtimeProfileField.value ?? runtimeProfileField.default ?? "")}
                  onValueChange={(v) => onFieldChange(runtimeProfileField.key, v)}
                  disabled={locked || (runtimeProfileField.options?.length ?? 0) < 2}
                >
                  <SelectTrigger
                    aria-label={runtimeProfileField.label}
                    title={runtimeProfileField.help ?? runtimeProfileField.label}
                    className="h-8 w-auto min-w-48 text-xs"
                  >
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {runtimeProfileField.options.map((opt) => {
                      const val = String(opt.value)
                      return (
                        <SelectItem key={val} value={val}>
                          {opt.label}
                        </SelectItem>
                      )
                    })}
                  </SelectContent>
                </Select>
              )}
            </div>
          ) : undefined
        }
        description={ws.vendor.description}
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-muted-foreground mr-1 flex items-center gap-2 text-xs" aria-live="polite">
              {saving ? (
                <>
                  <Spinner className="size-3" /> Saving
                </>
              ) : (
                "Saved automatically"
              )}
            </span>
            <Button asChild size="sm" variant="outline">
              <a href={api.recipeDownloadUrl(ws.vendor.slug)} download={`${ws.vendor.slug}-recipe.yaml`}>
                <Download className="size-3.5" aria-hidden /> Export recipe
              </a>
            </Button>
            <Button
              type="button"
              size="sm"
              variant="outline"
              disabled={locked || importRecipe.isPending}
              onClick={() => recipeInputRef.current?.click()}
            >
              {importRecipe.isPending ? <Spinner /> : <Upload className="size-3.5" aria-hidden />}
              Import recipe
            </Button>
            <input
              ref={recipeInputRef}
              type="file"
              accept=".yaml,.yml,.json"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0]
                e.currentTarget.value = ""
                if (file) importRecipe.mutate(file)
              }}
            />
          </div>
        }
      />

      {ws.sdk.notice && (
        <Alert>
          <AlertDescription>
            {ws.sdk.notice}{" "}
            <Link to={`/sdks#${ws.vendor.slug}`} className="text-foreground underline underline-offset-4">
              Manage SDKs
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
        <div className="space-y-4">
          <Panel>
            {ws.vendor.uses_local_calibration ? (
              <div className="grid grid-cols-1 divide-y lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)] lg:divide-x lg:divide-y-0">
                <ModelSection ws={ws} disabled={locked} />
                <CalibrationSection ws={ws} disabled={locked} />
              </div>
            ) : (
              <ModelSection ws={ws} disabled={locked} />
            )}
            {targetFields.length > 0 && (
              <Section title="Target" meta={<ModifiedCount fields={targetFields} />}>
                <FieldGrid
                  slug={ws.vendor.slug}
                  fields={targetFields}
                  disabled={locked}
                  onChange={onFieldChange}
                  scriptRefreshKey=""
                />
              </Section>
            )}
            {outputFields.length > 0 && (
              <Section title="Output" meta={<ModifiedCount fields={outputFields} />}>
                <FieldGrid
                  slug={ws.vendor.slug}
                  fields={outputFields}
                  disabled={locked}
                  onChange={onFieldChange}
                  scriptRefreshKey=""
                />
              </Section>
            )}
          </Panel>
          {preprocessingFields.length > 0 && (
            <CollapsibleCard
              icon={<ImageIcon className="size-4" aria-hidden />}
              title="Image Preprocessing"
              subtitle={
                [
                  preprocessingFields.find((f) => f.key.endsWith("resize_strategy"))?.value,
                  preprocessingFields.find((f) => f.key.endsWith("color_format"))?.value,
                  ws.fields.find((f) => f.key === "calibration.normalization.preset")?.value,
                ]
                  .filter(Boolean)
                  .join(" · ") || "Resize, color format, and normalization settings"
              }
              badges={
                (() => {
                  const modCount = preprocessingFields.filter((f) => f.modified).length
                  return modCount > 0 ? (
                    <CollapsiblePill tone="highlight">{modCount} changed from default</CollapsiblePill>
                  ) : (
                    <CollapsiblePill tone="neutral">Defaults</CollapsiblePill>
                  )
                })()
              }
            >
              <FieldGrid
                slug={ws.vendor.slug}
                fields={preprocessingFields}
                disabled={locked}
                onChange={onFieldChange}
                scriptRefreshKey=""
              />
              {ws.vendor.uses_local_calibration && <PreprocessingPreview ws={ws} />}
            </CollapsibleCard>
          )}
          <AnalyticsSection
            ws={ws}
            fields={analyticsFields}
            disabled={locked}
            onChange={onFieldChange}
          />
          <ConfigSections
            ws={ws}
            slug={ws.vendor.slug}
            fields={configFields}
            advancedModified={ws.advanced_modified}
            disabled={locked}
            onChange={onFieldChange}
          />
        </div>

        <div className="contents xl:sticky xl:top-18 xl:block xl:space-y-4">
          <div className="order-first xl:order-none">
            <ExportPanel ws={ws} />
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

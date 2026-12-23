import { useMutation, useQueryClient } from "@tanstack/react-query"
import { ChevronDown, Hammer, KeyRound, Square, X } from "lucide-react"
import { useEffect, useState } from "react"
import { Link, useLocation } from "react-router"
import { toast } from "sonner"

import { FileDrop } from "@/components/file-drop"
import { LogViewer } from "@/components/log-viewer"
import { PageHeader } from "@/components/page-header"
import { StatusIndicator } from "@/components/status-indicator"
import { runStatusTone } from "@/lib/status"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from "@/components/ui/alert-dialog"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardAction, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from "@/components/ui/card"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Field, FieldDescription, FieldLabel } from "@/components/ui/field"
import { InputGroup, InputGroupAddon, InputGroupButton, InputGroupInput } from "@/components/ui/input-group"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import { Spinner } from "@/components/ui/spinner"
import { queryKeys, useSdks, useVendors } from "@/hooks/queries"
import { api, errorMessage } from "@/lib/api"
import type { SdkStatus } from "@/lib/types"
import { cn } from "@/lib/utils"

export function SdksPage() {
  const { data, isPending, error } = useSdks()
  const { data: vendors } = useVendors()
  const vendorSlugs = new Set((vendors ?? []).filter((v) => v.enabled).map((v) => v.slug))
  const { hash } = useLocation()
  const focus = hash.replace("#", "")

  useEffect(() => {
    if (focus && data) document.getElementById(`sdk-${focus}`)?.scrollIntoView({ behavior: "smooth", block: "center" })
  }, [focus, data])

  return (
    <div className="space-y-6">
      <PageHeader
        title="Manage SDKs"
        description="Each vendor toolchain is a local Docker image. Licensed packages you upload stay on this machine."
        actions={
          data?.environment.free_disk_gb != null && (
            <span className="text-muted-foreground font-mono text-xs tabular-nums">
              {data.environment.free_disk_gb} GB free
            </span>
          )
        }
      />

      {error && (
        <Alert variant="destructive">
          <AlertTitle>Could not load SDK status</AlertTitle>
          <AlertDescription>{errorMessage(error)}</AlertDescription>
        </Alert>
      )}
      {data?.environment.docker_error && (
        <Alert variant="destructive">
          <AlertTitle>Docker is not reachable</AlertTitle>
          <AlertDescription>{data.environment.docker_error}</AlertDescription>
        </Alert>
      )}

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        {isPending
          ? Array.from({ length: 4 }, (_, i) => <Skeleton key={i} className="h-64 rounded-xl" />)
          : data?.sdks.map((sdk) => (
              <SdkCard
                key={sdk.slug}
                sdk={sdk}
                highlighted={sdk.slug === focus}
                hasWorkspace={vendorSlugs.has(sdk.slug)}
              />
            ))}
      </div>
    </div>
  )
}

function useSdkMutation<T>(fn: (arg: T) => Promise<unknown>, success?: (arg: T) => string) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: fn,
    onSuccess: (_res, arg) => {
      void queryClient.invalidateQueries({ queryKey: queryKeys.sdks })
      void queryClient.invalidateQueries({ queryKey: queryKeys.vendors })
      if (success) toast.success(success(arg))
    },
    onError: (err) => toast.error(errorMessage(err)),
  })
}

function SdkCard({
  sdk,
  highlighted,
  hasWorkspace,
}: {
  sdk: SdkStatus
  highlighted: boolean
  hasWorkspace: boolean
}) {
  const [progress, setProgress] = useState<number | null>(null)
  const versions = sdk.available_versions ?? []
  const [selectedVersion, setSelectedVersion] = useState<string>(sdk.default_version ?? versions[0] ?? "")
  const building = sdk.build?.status === "running" || sdk.build?.status === "pending"

  const uploadPackage = useSdkMutation(
    (file: File) => api.uploadSdkPackage(sdk.slug, file, setProgress).finally(() => setProgress(null)),
    (file) => `${file.name} uploaded and validated`,
  )
  const build = useSdkMutation((version?: string) => api.buildSdk(sdk.slug, version))
  const cancel = useSdkMutation(() => api.cancelSdkBuild(sdk.slug), () => "Build cancelled")
  const remove = useSdkMutation((version: string) => api.removeSdkVersion(sdk.slug, version), (v) => `Removed ${v === "all" ? "all versions" : v}`)
  const targetBuildTag = versions.length > 0 && selectedVersion ? `${sdk.repo}:${selectedVersion}` : sdk.next_build_tag

  return (
    <Card id={`sdk-${sdk.slug}`} className={cn("scroll-mt-24 gap-5", highlighted && "ring-foreground/40")}>
      <CardHeader>
        <CardTitle>{sdk.title}</CardTitle>
        <CardDescription>{sdk.subtitle}</CardDescription>
        <CardAction>
          {building ? (
            <StatusIndicator tone="info">Building</StatusIndicator>
          ) : sdk.ready ? (
            <StatusIndicator tone="success">Installed</StatusIndicator>
          ) : (
            <StatusIndicator tone="neutral">Not installed</StatusIndicator>
          )}
        </CardAction>
      </CardHeader>

      <CardContent className="space-y-4">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-muted-foreground text-xs">Installed</span>
          {sdk.installed_versions.length ? (
            sdk.installed_versions.map((v) => (
              <RemoveVersionBadge key={v} repo={sdk.repo} version={v} disabled={building} onRemove={() => remove.mutate(v)} />
            ))
          ) : (
            <span className="text-muted-foreground text-xs">none</span>
          )}
        </div>

        {versions.length > 0 && (
          <Field>
            <FieldLabel htmlFor={`sdk-ver-${sdk.slug}`}>SDK version</FieldLabel>
            <Select value={selectedVersion} onValueChange={setSelectedVersion} disabled={building}>
              <SelectTrigger id={`sdk-ver-${sdk.slug}`} className="w-full font-mono text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {versions.map((v) => (
                  <SelectItem key={v} value={v} className="font-mono text-xs">
                    {v}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </Field>
        )}

        {sdk.package.required && (
          <Field>
            <FieldLabel>Package (.{sdk.package.extension})</FieldLabel>
            <FileDrop
              accept={`.${sdk.package.extension}`}
              disabled={building}
              progress={progress}
              title={sdk.package.detected ?? `Drop the ${sdk.title} .${sdk.package.extension} here`}
              hint="The image version is read from the file name."
              action={sdk.package.detected ? "Replace" : "Choose file"}
              onFiles={([file]) => uploadPackage.mutate(file)}
            />
          </Field>
        )}

        {sdk.supports_token && <TokenField slug={sdk.slug} disabled={!sdk.ready || building} />}

        {sdk.build && (
          <Collapsible defaultOpen={building || sdk.build.status === "failed"}>
            <div className="flex items-center gap-2">
              <CollapsibleTrigger asChild>
                <Button variant="ghost" size="sm" className="text-muted-foreground group -ml-2 text-xs">
                  Build log <ChevronDown className="transition-transform group-data-[state=open]:rotate-180" />
                </Button>
              </CollapsibleTrigger>
              <StatusIndicator tone={runStatusTone(sdk.build.status)}>
                <span className="font-mono">{sdk.build.tag}</span> {sdk.build.status}
              </StatusIndicator>
            </div>
            <CollapsibleContent className="space-y-2 pt-2">
              {sdk.build.error && <p className="text-destructive text-xs">{sdk.build.error}</p>}
              <LogViewer text={sdk.build.logs} emptyText="Waiting for Docker…" />
            </CollapsibleContent>
          </Collapsible>
        )}
      </CardContent>

      <CardFooter className="mt-auto flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          {building ? (
            <Button variant="outline" size="sm" onClick={() => cancel.mutate(undefined)} disabled={cancel.isPending}>
              <Square /> Cancel build
            </Button>
          ) : sdk.ready ? (
            <>
              {hasWorkspace && (
                <Button size="sm" asChild>
                  <Link to={`/vendors/${sdk.slug}`}>Open {sdk.title} workspace</Link>
                </Button>
              )}
              <Button
                variant="outline"
                size="sm"
                onClick={() => build.mutate(versions.length > 0 ? selectedVersion : undefined)}
                disabled={!targetBuildTag || build.isPending}
              >
                {build.isPending ? <Spinner /> : <Hammer />}
                {targetBuildTag ? `Rebuild ${targetBuildTag}` : "Rebuild"}
              </Button>
            </>
          ) : (
            <Button
              size="sm"
              onClick={() => build.mutate(versions.length > 0 ? selectedVersion : undefined)}
              disabled={!targetBuildTag || build.isPending}
            >
              {build.isPending ? <Spinner /> : <Hammer />}
              {targetBuildTag ? `Build ${targetBuildTag}` : "Build"}
            </Button>
          )}
        </div>
        {sdk.installed_versions.length > 1 && !building && (
          <RemoveAllButton repo={sdk.repo} onConfirm={() => remove.mutate("all")} />
        )}
      </CardFooter>
    </Card>
  )
}

function RemoveVersionBadge({ repo, version, disabled, onRemove }: { repo: string; version: string; disabled: boolean; onRemove: () => void }) {
  return (
    <AlertDialog>
      <Badge variant="outline" className="gap-1 pr-1 font-mono font-normal">
        {version}
        <AlertDialogTrigger asChild>
          <button
            type="button"
            disabled={disabled}
            className="text-muted-foreground hover:text-destructive rounded-sm p-0.5 disabled:opacity-50"
            aria-label={`Remove ${repo}:${version}`}
          >
            <X className="size-3" />
          </button>
        </AlertDialogTrigger>
      </Badge>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>Remove {repo}:{version}?</AlertDialogTitle>
          <AlertDialogDescription>
            The Docker image is deleted. Exports pinned to this version need it rebuilt first. Other versions are kept.
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>Keep it</AlertDialogCancel>
          <AlertDialogAction variant="destructive" onClick={onRemove}>
            Remove image
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}

function RemoveAllButton({ repo, onConfirm }: { repo: string; onConfirm: () => void }) {
  return (
    <AlertDialog>
      <AlertDialogTrigger asChild>
        <Button variant="ghost" size="sm" className="text-muted-foreground hover:text-destructive">
          Remove all versions
        </Button>
      </AlertDialogTrigger>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>Remove every {repo} image?</AlertDialogTitle>
          <AlertDialogDescription>All installed versions of this SDK are deleted. You will need to build it again to export.</AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>Cancel</AlertDialogCancel>
          <AlertDialogAction variant="destructive" onClick={onConfirm}>
            Remove all
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}

function TokenField({ slug, disabled }: { slug: string; disabled: boolean }) {
  const [token, setToken] = useState("")
  const save = useMutation({
    mutationFn: () => api.setSdkToken(slug, token),
    onSuccess: () => {
      setToken("")
      toast.success("API token stored in the persistent ~/.qai_hub volume")
    },
    onError: (err) => toast.error("Token not saved", { description: errorMessage(err) }),
  })
  return (
    <Field>
      <FieldLabel htmlFor={`token-${slug}`}>Qualcomm AI Hub API token</FieldLabel>
      <InputGroup>
        <InputGroupAddon>
          <KeyRound />
        </InputGroupAddon>
        <InputGroupInput
          id={`token-${slug}`}
          type="password"
          autoComplete="off"
          placeholder={disabled ? "Install the image first" : "Paste your token"}
          value={token}
          disabled={disabled}
          onChange={(e) => setToken(e.target.value)}
        />
        <InputGroupAddon align="inline-end">
          <InputGroupButton disabled={disabled || !token.trim() || save.isPending} onClick={() => save.mutate()}>
            {save.isPending ? <Spinner /> : "Save"}
          </InputGroupButton>
        </InputGroupAddon>
      </InputGroup>
      <FieldDescription>Only AI Hub uploads models to the cloud. The token is stored locally in a Docker volume.</FieldDescription>
    </Field>
  )
}

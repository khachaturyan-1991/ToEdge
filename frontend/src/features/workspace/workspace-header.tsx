import { useMutation, useQueryClient } from "@tanstack/react-query"
import { Check, Download, Lock, Upload } from "lucide-react"
import { toast } from "sonner"

import { FileButton } from "@/components/file-button"
import { PageHeader } from "@/components/page-header"
import { TargetIcon } from "@/components/target-icon"
import { Button } from "@/components/ui/button"
import { Spinner } from "@/components/ui/spinner"
import { queryKeys } from "@/hooks/queries"
import { api, errorMessage } from "@/lib/api"
import { targetMeta } from "@/lib/targets"
import type { ConfigField, Workspace } from "@/lib/types"

import { SelectControl } from "./field-controls"
import { usePendingSaves } from "./pending-saves"

/** Target name with its chip selectors, the autosave state and recipe import/export. */
export function WorkspaceHeader({ ws, fields }: { ws: Workspace; fields: ConfigField[] }) {
  const slug = ws.vendor.slug
  const { saving, saveField } = usePendingSaves()
  const queryClient = useQueryClient()

  const importRecipe = useMutation({
    mutationFn: (file: File) => api.importRecipe(slug, file),
    onSuccess: (updated) => {
      queryClient.setQueryData(queryKeys.workspace(slug), updated)
      void queryClient.invalidateQueries({ queryKey: ["calibration-preview", slug] })
      void queryClient.invalidateQueries({ queryKey: ["analytics", slug] })
      toast.success("Recipe imported")
    },
    onError: (err) => toast.error("Recipe import failed", { description: errorMessage(err) }),
  })

  const chipset = String(ws.fields.find((field) => field.key === "target.chipset")?.value ?? "").trim()
  return (
    <PageHeader
      icon={<TargetIcon slug={slug} />}
      title={targetMeta(slug)?.title ?? ws.vendor.title}
      description={ws.vendor.description}
      titleAddon={chipset ? <span className="text-sm">Chipset {chipset}</span> : fields.map((field) => (
        <SelectControl
          key={field.key}
          className="max-w-64"
          field={field}
          disabled={ws.busy || field.options.length < 2}
          onChange={saveField}
          aria-label={field.label}
          title={field.help || field.label}
        />
      ))}
      actions={
        <>
          <span className="text-muted-foreground mr-2 flex items-center gap-1.5 text-xs" aria-live="polite">
            <SaveState saving={saving} locked={ws.busy} />
          </span>
          <FileButton
            variant="outline"
            accept=".yaml,.yml,.json"
            disabled={ws.busy || importRecipe.isPending}
            onFiles={([file]) => importRecipe.mutate(file)}
          >
            {importRecipe.isPending ? <Spinner /> : <Upload />} Import recipe
          </FileButton>
          <Button asChild variant="outline">
            <a href={api.recipeDownloadUrl(slug)} download={`${slug}-recipe.yaml`}>
              <Download /> Export recipe
            </a>
          </Button>
        </>
      }
    />
  )
}

function SaveState({ saving, locked }: { saving: boolean; locked: boolean }) {
  if (locked)
    return (
      <>
        <Lock className="size-3.5" aria-hidden /> Settings unlock when the run finishes
      </>
    )
  if (saving)
    return (
      <>
        <Spinner className="size-3.5" /> Saving
      </>
    )
  return (
    <>
      <Check className="text-success size-3.5" aria-hidden /> Saved automatically
    </>
  )
}

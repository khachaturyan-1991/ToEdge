import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { Download, Trash2, Upload } from "lucide-react"
import { toast } from "sonner"

import { FileButton } from "@/components/file-button"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { queryKeys } from "@/hooks/queries"
import { api, errorMessage } from "@/lib/api"
import type { ConfigField } from "@/lib/types"

export function ScriptFileControl({
  slug,
  field,
  disabled,
  refreshKey,
}: {
  slug: string
  field: ConfigField
  disabled: boolean
  refreshKey: string
}) {
  const accept = field.accept ?? ".alls"
  if (accept === ".json") {
    return <JsonFileControl slug={slug} field={field} disabled={disabled} />
  }
  return <AllsScriptControl slug={slug} field={field} disabled={disabled} refreshKey={refreshKey} />
}

function JsonFileControl({ slug, field, disabled }: { slug: string; field: ConfigField; disabled: boolean }) {
  const queryClient = useQueryClient()
  const attachedPath = typeof field.value === "string" ? field.value.trim() : ""

  const contentQuery = useQuery({
    queryKey: ["script-content", slug, field.key, attachedPath],
    queryFn: () => api.scriptContent(slug, field.key),
    enabled: Boolean(attachedPath),
    retry: false,
  })

  const upload = useMutation({
    mutationFn: (file: File) => api.uploadScript(slug, file, field.key),
    onSuccess: ({ workspace }) => {
      queryClient.setQueryData(queryKeys.workspace(slug), workspace)
      queryClient.invalidateQueries({ queryKey: ["script-content", slug, field.key] })
      queryClient.invalidateQueries({ queryKey: ["effective-script", slug] })
      toast.success(`${field.label} uploaded`)
    },
    onError: (err) => toast.error("JSON upload failed", { description: errorMessage(err) }),
  })

  const clear = useMutation({
    mutationFn: () => api.clearScript(slug, field.key),
    onSuccess: ({ workspace }) => {
      queryClient.setQueryData(queryKeys.workspace(slug), workspace)
      queryClient.invalidateQueries({ queryKey: ["script-content", slug, field.key] })
      queryClient.invalidateQueries({ queryKey: ["effective-script", slug] })
      toast.success(`${field.label} removed`)
    },
    onError: (err) => toast.error("Could not remove JSON config", { description: errorMessage(err) }),
  })

  const filename = attachedPath ? attachedPath.split("/").pop() : null

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <FileButton
          variant="outline"
          accept=".json"
          disabled={disabled || upload.isPending || clear.isPending}
          onFiles={([file]) => upload.mutate(file)}
        >
          <Upload /> {filename ? "Replace .json file" : "Choose .json file"}
        </FileButton>
        {filename && (
          <>
            <span className="font-mono text-xs break-all">{filename}</span>
            <Button
              type="button"
              variant="outline"
              size="sm"
              disabled={disabled || upload.isPending || clear.isPending}
              onClick={() => clear.mutate()}
            >
              <Trash2 /> Remove
            </Button>
          </>
        )}
      </div>

      {filename && contentQuery.data && (
        <ScriptText text={contentQuery.data.exists ? contentQuery.data.content : "(file not found)"} />
      )}
    </div>
  )
}

function AllsScriptControl({
  slug,
  field,
  disabled,
  refreshKey,
}: {
  slug: string
  field: ConfigField
  disabled: boolean
  refreshKey: string
}) {
  const queryClient = useQueryClient()
  const accept = field.accept ?? ".alls"

  const scriptQuery = useQuery({
    queryKey: ["effective-script", slug, refreshKey],
    queryFn: () => api.effectiveScript(slug),
    retry: false,
  })

  const upload = useMutation({
    mutationFn: (file: File) => api.uploadScript(slug, file, field.key),
    onSuccess: ({ workspace }) => {
      queryClient.setQueryData(queryKeys.workspace(slug), workspace)
      queryClient.invalidateQueries({ queryKey: ["effective-script", slug] })
      toast.success("Model script uploaded")
    },
    onError: (err) => toast.error("Script upload failed", { description: errorMessage(err) }),
  })

  const payload = scriptQuery.data

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <FileButton
          variant="outline"
          accept={accept}
          disabled={disabled || upload.isPending}
          onFiles={([file]) => upload.mutate(file)}
        >
          <Upload /> Choose {accept} script
        </FileButton>
        {payload?.effective_text && (
          <Button asChild variant="outline">
            <a href={api.effectiveScriptDownloadUrl(slug)} download={payload.filename}>
              <Download /> Download optimization script
            </a>
          </Button>
        )}
        {payload?.changed && <Badge variant="warning">Modified by UI settings</Badge>}
      </div>

      {scriptQuery.isError && <p role="alert">{errorMessage(scriptQuery.error)}</p>}
      {payload && (
        <Tabs defaultValue="effective">
          <TabsList>
            <TabsTrigger value="effective">Optimization</TabsTrigger>
            <TabsTrigger value="compile">Compilation</TabsTrigger>
            <TabsTrigger value="uploaded">As uploaded</TabsTrigger>
          </TabsList>
          <TabsContent value="effective">
            <ScriptText text={payload.effective_text} />
          </TabsContent>
          <TabsContent value="compile">
            <ScriptText text={payload.compile_script} />
          </TabsContent>
          <TabsContent value="uploaded">
            <ScriptText text={payload.uploaded_text} />
          </TabsContent>
        </Tabs>
      )}
    </div>
  )
}

function ScriptText({ text }: { text: string }) {
  return (
    <pre tabIndex={0} className="bg-muted/50 max-h-60 overflow-auto rounded-lg p-3 font-mono text-xs leading-relaxed">
      {text || "(empty)"}
    </pre>
  )
}

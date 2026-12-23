import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { Download, Upload } from "lucide-react"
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
              <Download /> Download effective script
            </a>
          </Button>
        )}
        {payload?.changed && <Badge variant="warning">Modified by UI settings</Badge>}
      </div>

      {payload && (
        <Tabs defaultValue="effective">
          <TabsList>
            <TabsTrigger value="effective">Sent to compiler</TabsTrigger>
            <TabsTrigger value="uploaded">As uploaded</TabsTrigger>
          </TabsList>
          <TabsContent value="effective">
            <ScriptText text={payload.effective_text} />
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

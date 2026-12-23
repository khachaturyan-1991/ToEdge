import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { Download, FileCode2, Upload } from "lucide-react"
import { useRef, useState } from "react"
import { toast } from "sonner"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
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
  const inputRef = useRef<HTMLInputElement>(null)
  const [view, setView] = useState<"effective" | "uploaded">("effective")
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
  const shownText = view === "effective" ? payload?.effective_text ?? "" : payload?.uploaded_text ?? ""

  return (
    <div className="space-y-3 md:col-span-2">
      <div className="flex flex-wrap items-center gap-2">
        <input
          ref={inputRef}
          type="file"
          accept={accept}
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0]
            if (file) upload.mutate(file)
            e.target.value = ""
          }}
        />
        <Button
          type="button"
          size="sm"
          variant="outline"
          disabled={disabled || upload.isPending}
          onClick={() => inputRef.current?.click()}
        >
          <Upload className="size-3.5" aria-hidden /> Choose {accept} script
        </Button>
        {payload?.effective_text && (
          <Button asChild size="sm" variant="outline">
            <a href={api.effectiveScriptDownloadUrl(slug)} download={payload.filename}>
              <Download className="size-3.5" aria-hidden /> Download effective script
            </a>
          </Button>
        )}
        {payload?.changed && (
          <Badge variant="outline" className="border-yellow-500/50 text-yellow-700 dark:text-yellow-400">
            Modified by UI settings
          </Badge>
        )}
      </div>

      {payload && (
        <div className="bg-muted/20 space-y-2 rounded-lg border p-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-muted-foreground inline-flex items-center gap-1.5 text-xs">
              <FileCode2 className="size-3.5" aria-hidden />
              {view === "effective" ? "Effective script (sent to compiler)" : "Uploaded script (read-only)"}
            </span>
            <div className="flex items-center gap-1">
              <Button
                type="button"
                size="sm"
                variant={view === "effective" ? "secondary" : "ghost"}
                onClick={() => setView("effective")}
              >
                Effective
              </Button>
              <Button
                type="button"
                size="sm"
                variant={view === "uploaded" ? "secondary" : "ghost"}
                onClick={() => setView("uploaded")}
              >
                Uploaded
              </Button>
            </div>
          </div>
          <pre className="bg-background max-h-60 overflow-auto rounded border p-2.5 font-mono text-[11px] leading-relaxed">
            {shownText || "(empty)"}
          </pre>
        </div>
      )}
    </div>
  )
}

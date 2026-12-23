import { useMutation, useQueryClient } from "@tanstack/react-query"
import { useRef, useState } from "react"
import { toast } from "sonner"

import { Section } from "@/components/section"
import { Button } from "@/components/ui/button"
import { Label } from "@/components/ui/label"
import { Progress } from "@/components/ui/progress"
import { Spinner } from "@/components/ui/spinner"
import { Switch } from "@/components/ui/switch"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { queryKeys } from "@/hooks/queries"
import { api, errorMessage } from "@/lib/api"
import { formatShape } from "@/lib/format"
import type { Workspace } from "@/lib/types"

export function ModelSection({ ws, disabled }: { ws: Workspace; disabled: boolean }) {
  const slug = ws.vendor.slug
  const queryClient = useQueryClient()
  const inputRef = useRef<HTMLInputElement>(null)
  const [progress, setProgress] = useState<number | null>(null)
  const [simplify, setSimplify] = useState(false)

  const upload = useMutation({
    mutationFn: (file: File) => api.uploadModel(slug, file, simplify, setProgress),
    onMutate: () => setProgress(0),
    onSettled: () => setProgress(null),
    onSuccess: ({ result, workspace }) => {
      queryClient.setQueryData(queryKeys.workspace(slug), workspace)
      const applied = Object.keys(result.applied_defaults)
      if (result.simplify_warning) {
        toast.warning("Uploaded original model (simplification skipped)", {
          description: result.simplify_warning,
        })
      }
      toast.success("Model uploaded", {
        description: applied.length ? `Defaults applied from the model: ${applied.join(", ")}` : undefined,
      })
    },
    onError: (err) => toast.error("Model upload failed", { description: errorMessage(err) }),
  })

  const fileName = ws.model.path?.split("/").pop()
  const needsModel = !fileName || Boolean(ws.model.error)
  const busy = progress != null

  return (
    <Section title="Model" description="input onnx model">
      <div className="flex flex-wrap items-center gap-3">
        <Button
          type="button"
          size="sm"
          variant={needsModel ? "default" : "outline"}
          className={
            needsModel
              ? undefined
              : "border-primary/30 bg-primary/12 text-primary hover:bg-primary/20 hover:text-primary dark:border-primary/35 dark:bg-primary/15 dark:hover:bg-primary/25"
          }
          disabled={disabled || busy}
          onClick={() => inputRef.current?.click()}
        >
          {busy && <Spinner />}
          {busy ? "Uploading…" : fileName ? "Replace" : "Upload ONNX"}
        </Button>
        <input
          ref={inputRef}
          type="file"
          accept=".onnx"
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0]
            e.currentTarget.value = ""
            if (file) upload.mutate(file)
          }}
        />
        {fileName ? (
          <span className="font-mono text-xs break-all">{fileName}</span>
        ) : (
          <span className="text-muted-foreground text-xs">No model loaded</span>
        )}
      </div>

      {busy && <Progress value={Math.round((progress ?? 0) * 100)} className="h-1" aria-label="Upload progress" />}

      {ws.model.inputs.length > 0 && (
        <div className="overflow-x-auto rounded-md border">
          <Table>
            <TableHeader>
              <TableRow className="hover:bg-transparent">
                <TableHead className="h-8 text-xs">Input</TableHead>
                <TableHead className="h-8 text-xs">Shape</TableHead>
                <TableHead className="h-8 text-xs">Type</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {ws.model.inputs.map((t) => (
                <TableRow key={t.name} className="hover:bg-transparent">
                  <TableCell className="font-mono text-xs">{t.name}</TableCell>
                  <TableCell className="font-mono text-xs tabular-nums">{formatShape(t)}</TableCell>
                  <TableCell className="text-muted-foreground font-mono text-xs">{t.dtype}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      )}

      {ws.model.error && <p className="text-destructive text-sm">{ws.model.error}</p>}

      <div className="flex items-center gap-2">
        <Switch id="simplify" size="sm" checked={simplify} onCheckedChange={setSimplify} disabled={disabled} />
        <Label htmlFor="simplify" className="text-muted-foreground text-xs font-normal">
          Use simplified onnx
        </Label>
      </div>
    </Section>
  )
}

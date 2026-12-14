import { useMutation, useQueryClient } from "@tanstack/react-query"
import { useState } from "react"
import { toast } from "sonner"

import { FileDrop } from "@/components/file-drop"
import { Section } from "@/components/section"
import { Label } from "@/components/ui/label"
import { Switch } from "@/components/ui/switch"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { queryKeys } from "@/hooks/queries"
import { api, errorMessage } from "@/lib/api"
import { formatShape } from "@/lib/format"
import type { Workspace } from "@/lib/types"

export function ModelSection({ ws, disabled }: { ws: Workspace; disabled: boolean }) {
  const slug = ws.vendor.slug
  const queryClient = useQueryClient()
  const [progress, setProgress] = useState<number | null>(null)
  const [simplify, setSimplify] = useState(false)

  const upload = useMutation({
    mutationFn: (file: File) => api.uploadModel(slug, file, simplify, setProgress),
    onMutate: () => setProgress(0),
    onSettled: () => setProgress(null),
    onSuccess: ({ result, workspace }) => {
      queryClient.setQueryData(queryKeys.workspace(slug), workspace)
      const applied = Object.keys(result.applied_defaults)
      toast.success("Model uploaded", {
        description: applied.length ? `Defaults applied from the model: ${applied.join(", ")}` : undefined,
      })
    },
    onError: (err) => toast.error("Model upload failed", { description: errorMessage(err) }),
  })

  const fileName = ws.model.path?.split("/").pop()

  return (
    <Section
      title="Model"
      description={
        fileName ? (
          <span className="text-foreground font-mono text-xs break-all">{ws.model.path}</span>
        ) : (
          "A self-contained .onnx file. Inputs are read from the graph."
        )
      }
    >
      {ws.model.inputs.length > 0 && (
        <div className="overflow-hidden rounded-md border">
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

      <FileDrop
        accept=".onnx"
        disabled={disabled}
        progress={progress}
        title={progress != null ? "Uploading and inspecting…" : fileName ? "Drop a new .onnx file to replace it" : "Drop an .onnx file here"}
        hint="External weight files are not supported."
        action={fileName ? "Replace" : "Choose file"}
        onFiles={([file]) => upload.mutate(file)}
      />

      <div className="flex items-center gap-2">
        <Switch id="simplify" size="sm" checked={simplify} onCheckedChange={setSimplify} disabled={disabled} />
        <Label htmlFor="simplify" className="text-muted-foreground text-xs font-normal">
          Also save an onnxsim-simplified copy on upload
        </Label>
      </div>
    </Section>
  )
}

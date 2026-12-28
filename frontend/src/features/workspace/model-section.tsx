import { useMutation, useQueryClient } from "@tanstack/react-query"
import { Box } from "lucide-react"
import { useState } from "react"
import { toast } from "sonner"

import { FileDrop } from "@/components/file-drop"
import { SectionCard } from "@/components/section-card"
import { Button } from "@/components/ui/button"
import { Field, FieldContent, FieldDescription, FieldError, FieldLabel } from "@/components/ui/field"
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

  const clear = useMutation({
    mutationFn: () => api.clearModel(slug),
    onSuccess: (workspace) => {
      queryClient.setQueryData(queryKeys.workspace(slug), workspace)
      toast.success("Model cleared")
    },
    onError: (err) => toast.error("Failed to clear model", { description: errorMessage(err) }),
  })

  const fileName = ws.model.path?.split("/").pop()
  const needsModel = !fileName || Boolean(ws.model.error)
  const busy = progress != null || upload.isPending

  return (
    <SectionCard title="Model" description="The ONNX model to convert">
      <FileDrop
        icon={<Box aria-hidden />}
        accept=".onnx"
        disabled={disabled || clear.isPending}
        progress={progress}
        title={fileName ?? "Drop an .onnx file"}
        hint={fileName ? "Drop another to replace it" : "or pick one from disk"}
        action={fileName ? "Replace" : "Browse"}
        actionVariant={needsModel ? "default" : "soft"}
        extraActions={
          fileName ? (
            <Button
              type="button"
              variant="ghost"
              disabled={disabled || busy || clear.isPending}
              onClick={() => clear.mutate()}
            >
              Clear
            </Button>
          ) : undefined
        }
        onFiles={([file]) => {
          if (/\.onnx$/i.test(file.name)) upload.mutate(file)
          else toast.error("Only .onnx models can be converted.")
        }}
      />

      {ws.model.error && <FieldError>{ws.model.error}</FieldError>}

      {ws.model.inputs.length > 0 && (
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Input</TableHead>
              <TableHead>Shape</TableHead>
              <TableHead>Type</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody className="font-mono text-xs">
            {ws.model.inputs.map((t) => (
              <TableRow key={t.name}>
                <TableCell>{t.name}</TableCell>
                <TableCell className="tabular-nums">{formatShape(t)}</TableCell>
                <TableCell className="text-muted-foreground">{t.dtype}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}

      <Field orientation="horizontal">
        <FieldContent>
          <FieldLabel htmlFor="simplify">Simplify on upload</FieldLabel>
          <FieldDescription>Applies to the next model you upload.</FieldDescription>
        </FieldContent>
        <Switch id="simplify" checked={simplify} onCheckedChange={setSimplify} disabled={disabled} />
      </Field>
    </SectionCard>
  )
}

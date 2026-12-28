import { useMutation, useQueryClient } from "@tanstack/react-query"
import { Images } from "lucide-react"
import { useState } from "react"
import { toast } from "sonner"

import { FileDrop } from "@/components/file-drop"
import { SectionCard } from "@/components/section-card"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { queryKeys } from "@/hooks/queries"
import { api, errorMessage } from "@/lib/api"
import type { Workspace } from "@/lib/types"

const IMAGE_EXT = /\.(png|jpe?g)$/i

export function CalibrationSection({ ws, disabled }: { ws: Workspace; disabled: boolean }) {
  const slug = ws.vendor.slug
  const queryClient = useQueryClient()
  const [progress, setProgress] = useState<number | null>(null)
  const uploaded = ws.calibration.source === "uploaded"
  const hasValidModel = Boolean(ws.model.path) && !ws.model.error

  const upload = useMutation({
    mutationFn: (files: File[]) => api.uploadCalibration(slug, files, setProgress),
    onMutate: () => setProgress(0),
    onSettled: () => setProgress(null),
    onSuccess: ({ processed, workspace }) => {
      queryClient.setQueryData(queryKeys.workspace(slug), workspace)
      queryClient.invalidateQueries({ queryKey: ["calibration-preview", slug] })
      toast.success(`${processed} calibration images prepared`)
    },
    onError: (err) => toast.error("Calibration upload failed", { description: errorMessage(err) }),
  })

  const clear = useMutation({
    mutationFn: () => api.clearCalibration(slug),
    onSuccess: (workspace) => {
      queryClient.setQueryData(queryKeys.workspace(slug), workspace)
      queryClient.invalidateQueries({ queryKey: ["calibration-preview", slug] })
      toast.success("Calibration data cleared")
    },
    onError: (err) => toast.error("Failed to clear calibration data", { description: errorMessage(err) }),
  })

  const { image_count: count, stats } = ws.calibration
  const busy = progress != null || upload.isPending

  return (
    <SectionCard
      title="Calibration data"
      description="Images that guide quantization"
      action={uploaded ? <Badge variant="success">Uploaded</Badge> : <Badge variant="warning">Synthetic</Badge>}
    >
      <FileDrop
        icon={<Images aria-hidden />}
        directory
        disabled={disabled || !hasValidModel || clear.isPending}
        progress={progress}
        title={uploaded ? `${count} ${count === 1 ? "image" : "images"}` : "Drop images"}
        hint={hasValidModel ? ".png or .jpg, or pick a folder" : "Add a model first"}
        action={uploaded ? "Replace" : "Browse"}
        actionVariant="soft"
        extraActions={
          uploaded ? (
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
        onFiles={(files) => {
          const images = files.filter((f) => IMAGE_EXT.test(f.name))
          if (images.length) upload.mutate(images)
          else toast.error("That selection contains no .png, .jpg or .jpeg files.")
        }}
      />

      {uploaded && stats ? (
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Mean (RGB)</TableHead>
              <TableHead>Std (RGB)</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody className="font-mono text-xs tabular-nums">
            <TableRow>
              <TableCell>{formatChannels(stats.mean_rgb)}</TableCell>
              <TableCell>{formatChannels(stats.std_rgb)}</TableCell>
            </TableRow>
          </TableBody>
        </Table>
      ) : (
        !uploaded && <p className="text-muted-foreground text-sm">{ws.calibration.summary}</p>
      )}
    </SectionCard>
  )
}

const formatChannels = (values: number[]) => values.map((v) => v.toFixed(1)).join(", ")

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { ChevronLeft, ChevronRight } from "lucide-react"
import { useRef, useState } from "react"
import { toast } from "sonner"

import { Section } from "@/components/section"
import { StatusIndicator } from "@/components/status-indicator"
import { Button } from "@/components/ui/button"
import { Progress } from "@/components/ui/progress"
import { Spinner } from "@/components/ui/spinner"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { queryKeys } from "@/hooks/queries"
import { api, errorMessage } from "@/lib/api"
import type { Workspace } from "@/lib/types"

const IMAGE_EXT = /\.(png|jpe?g)$/i

/** Uploaded calibration count, effective sample count used, and configured sample limit. */
export function calibrationCounts(ws: Workspace): { uploaded: number; used: number; limit: number } {
  const numSamplesField = ws.fields.find((f) => f.key === "calibration.num_samples")
  const defaultMax = ws.vendor.slug === "hailo" ? 1024 : 100
  const rawLimit = numSamplesField ? Number(numSamplesField.value ?? numSamplesField.default ?? defaultMax) : defaultMax
  const limit = Number.isFinite(rawLimit) && rawLimit > 0 ? Math.floor(rawLimit) : defaultMax
  const uploaded = ws.calibration.image_count
  return { uploaded, used: Math.min(uploaded, limit), limit }
}

export function PreprocessingPreview({ ws }: { ws: Workspace }) {
  const slug = ws.vendor.slug
  const [sampleIndex, setSampleIndex] = useState(0)
  const uploaded = ws.calibration.source === "uploaded"

  const prepKey = JSON.stringify(
    ws.fields
      .filter((f) => f.key.startsWith("calibration.preprocessing.") || f.key.startsWith("calibration.normalization."))
      .map((f) => [f.key, f.value]),
  )

  const previewQuery = useQuery({
    queryKey: ["calibration-preview", slug, sampleIndex, prepKey, ws.model.path, ws.calibration.image_count],
    queryFn: () => api.calibrationPreview(slug, sampleIndex),
    enabled: uploaded,
    staleTime: 0,
  })
  const preview = previewQuery.data?.preview ?? null
  if (!preview) return null

  return (
    <div className="bg-muted/20 mt-5 space-y-3 rounded-lg border p-3">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium">Preprocessing preview</span>
        {preview.total_images > 1 && (
          <div className="flex items-center gap-1">
            <Button
              type="button"
              variant="ghost"
              size="icon"
              className="size-7"
              aria-label="Previous calibration image"
              onClick={() => setSampleIndex((i) => (i - 1 + preview.total_images) % preview.total_images)}
            >
              <ChevronLeft className="size-4" />
            </Button>
            <span className="text-muted-foreground min-w-12 text-center text-xs tabular-nums">
              {preview.sample_index + 1} / {preview.total_images}
            </span>
            <Button
              type="button"
              variant="ghost"
              size="icon"
              className="size-7"
              aria-label="Next calibration image"
              onClick={() => setSampleIndex((i) => (i + 1) % preview.total_images)}
            >
              <ChevronRight className="size-4" />
            </Button>
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <div className="bg-background space-y-2 rounded-md border p-2">
          <p className="text-muted-foreground truncate text-xs font-medium">
            Original — {preview.original_meta.filename}
          </p>
          <img
            src={preview.original_data_uri}
            alt={`Original calibration sample ${preview.original_meta.filename}`}
            className="bg-muted/40 max-h-52 w-full rounded border object-contain"
          />
          <p className="text-muted-foreground font-mono text-[11px]">
            {preview.original_meta.shape} · {preview.original_meta.dtype} · range {preview.original_meta.value_range}
          </p>
        </div>
        <div className="bg-background space-y-2 rounded-md border p-2">
          <p className="text-muted-foreground truncate text-xs font-medium">
            Preprocessed ({preview.preprocessed_meta.resize_strategy.replace("_", " ")}
            {preview.preprocessed_meta.color_format === "bgr" ? " · BGR shown as RGB" : " · RGB"})
          </p>
          <img
            src={preview.preprocessed_data_uri}
            alt="Preprocessed calibration sample"
            className="bg-muted/40 max-h-52 w-full rounded border object-contain"
          />
          <p className="text-muted-foreground font-mono text-[11px]">
            {preview.preprocessed_meta.shape} · {preview.preprocessed_meta.dtype} · display{" "}
            {preview.preprocessed_meta.value_range}
            {preview.preprocessed_meta.tensor_value_range
              ? ` · tensor ${preview.preprocessed_meta.tensor_value_range}`
              : ""}
          </p>
        </div>
      </div>
    </div>
  )
}

export function CalibrationSection({ ws, disabled }: { ws: Workspace; disabled: boolean }) {
  const slug = ws.vendor.slug
  const queryClient = useQueryClient()
  const inputRef = useRef<HTMLInputElement>(null)
  const [progress, setProgress] = useState<number | null>(null)
  const uploaded = ws.calibration.source === "uploaded"
  const busy = progress != null
  const hasValidModel = Boolean(ws.model.path) && !ws.model.error
  const inactive = disabled || busy || !hasValidModel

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

  return (
    <Section
      title="Calibration data"
      description={uploaded ? "Calibration set for quantization" : ws.calibration.summary}
      meta={
        uploaded ? (
          <StatusIndicator tone="success">Uploaded</StatusIndicator>
        ) : (
          <StatusIndicator tone="warning">Synthetic</StatusIndicator>
        )
      }
    >
      <div className="flex flex-wrap items-center gap-3">
        <Button
          type="button"
          size="sm"
          variant="outline"
          className="border-primary/30 bg-primary/12 text-primary hover:bg-primary/20 hover:text-primary dark:border-primary/35 dark:bg-primary/15 dark:hover:bg-primary/25"
          disabled={inactive}
          onClick={() => inputRef.current?.click()}
        >
          {busy && <Spinner />}
          {busy ? "Uploading…" : uploaded ? "Replace folder" : "Choose folder"}
        </Button>
        <input
          ref={inputRef}
          type="file"
          multiple
          disabled={inactive}
          {...{ webkitdirectory: "", directory: "" }}
          className="hidden"
          onChange={(e) => {
            const files = Array.from(e.target.files ?? [])
            e.currentTarget.value = ""
            if (!files.length) return
            const images = files.filter((f) => IMAGE_EXT.test(f.name))
            if (!images.length) {
              toast.error("That selection contains no .png, .jpg or .jpeg files.")
              return
            }
            upload.mutate(images)
          }}
        />
        {!hasValidModel ? (
          <span className="text-muted-foreground text-xs">Load a model first</span>
        ) : uploaded ? (
          <span className="text-xs tabular-nums">
            {ws.calibration.image_count} {ws.calibration.image_count === 1 ? "image" : "images"}
          </span>
        ) : (
          <span className="text-muted-foreground text-xs">Synthetic fallback (no images uploaded)</span>
        )}
      </div>

      {busy && <Progress value={Math.round((progress ?? 0) * 100)} className="h-1" aria-label="Upload progress" />}

      {uploaded && (
        <div className="overflow-x-auto rounded-md border">
          <Table>
            <TableHeader>
              <TableRow className="hover:bg-transparent">
                <TableHead className="h-8 text-xs">Mean (RGB)</TableHead>
                <TableHead className="h-8 text-xs">Std (RGB)</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              <TableRow className="hover:bg-transparent">
                <TableCell className="font-mono text-xs tabular-nums">
                  {ws.calibration.stats ? ws.calibration.stats.mean_rgb.map((v) => v.toFixed(1)).join(", ") : "—"}
                </TableCell>
                <TableCell className="font-mono text-xs tabular-nums">
                  {ws.calibration.stats ? ws.calibration.stats.std_rgb.map((v) => v.toFixed(1)).join(", ") : "—"}
                </TableCell>
              </TableRow>
            </TableBody>
          </Table>
        </div>
      )}
    </Section>
  )
}

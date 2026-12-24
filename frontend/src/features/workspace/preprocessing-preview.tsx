import { useQuery } from "@tanstack/react-query"
import { ChevronLeft, ChevronRight } from "lucide-react"
import { useState } from "react"

import { Button } from "@/components/ui/button"
import { api } from "@/lib/api"
import type { Workspace } from "@/lib/types"

/** One uploaded calibration image before and after preprocessing, using the current settings. */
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

  const { original_meta: original, preprocessed_meta: processed, total_images: total } = preview
  const step = (delta: number) => setSampleIndex((i) => (i + delta + total) % total)

  return (
    <section className="space-y-3">
      <header className="flex items-center justify-between gap-2">
        <h3 className="text-sm font-medium">Preview</h3>
        {total > 1 && (
          <div className="flex items-center gap-1">
            <Button variant="ghost" size="icon-sm" aria-label="Previous calibration image" onClick={() => step(-1)}>
              <ChevronLeft />
            </Button>
            <span className="text-muted-foreground min-w-12 text-center text-xs tabular-nums">
              {preview.sample_index + 1} / {total}
            </span>
            <Button variant="ghost" size="icon-sm" aria-label="Next calibration image" onClick={() => step(1)}>
              <ChevronRight />
            </Button>
          </div>
        )}
      </header>
      <div className="grid grid-cols-2 items-stretch gap-3">
        <PreviewImage
          src={preview.original_data_uri}
          alt={`Original calibration sample ${original.filename}`}
          title={`Original — ${original.filename}`}
          lines={[original.shape, original.dtype, `range ${original.value_range}`]}
        />
        <PreviewImage
          src={preview.preprocessed_data_uri}
          alt="Preprocessed calibration sample"
          title={`Preprocessed — ${processed.resize_strategy.replace("_", " ")} · ${
            processed.color_format === "bgr" ? "BGR shown as RGB" : "RGB"
          }`}
          lines={
            [
              processed.shape,
              processed.dtype,
              `display ${processed.value_range}`,
              processed.tensor_value_range && `tensor ${processed.tensor_value_range}`,
            ].filter(Boolean) as string[]
          }
        />
      </div>
    </section>
  )
}

function PreviewImage({ src, alt, title, lines }: { src: string; alt: string; title: string; lines: string[] }) {
  return (
    <figure className="bg-muted/50 flex h-full w-full min-w-0 flex-col gap-2 rounded-lg p-3">
      <div className="bg-background/60 flex aspect-square w-full items-center justify-center overflow-hidden rounded-md">
        <img src={src} alt={alt} className="h-full w-full object-contain" />
      </div>
      <figcaption className="flex min-w-0 flex-col gap-0.5 [overflow-wrap:anywhere]">
        <p className="text-xs font-medium">{title}</p>
        {lines.map((line) => (
          <span key={line} className="text-muted-foreground font-mono text-xs">
            {line}
          </span>
        ))}
      </figcaption>
    </figure>
  )
}

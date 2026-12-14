import { useMutation, useQueryClient } from "@tanstack/react-query"
import { useState } from "react"
import { toast } from "sonner"

import { FileDrop } from "@/components/file-drop"
import { Section } from "@/components/section"
import { StatusIndicator } from "@/components/status-indicator"
import { queryKeys } from "@/hooks/queries"
import { api, errorMessage } from "@/lib/api"
import type { Workspace } from "@/lib/types"

const IMAGE_EXT = /\.(png|jpe?g)$/i

export function CalibrationSection({ ws, disabled }: { ws: Workspace; disabled: boolean }) {
  const slug = ws.vendor.slug
  const queryClient = useQueryClient()
  const [progress, setProgress] = useState<number | null>(null)
  const uploaded = ws.calibration.source === "uploaded"

  const upload = useMutation({
    mutationFn: (files: File[]) => api.uploadCalibration(slug, files, setProgress),
    onMutate: () => setProgress(0),
    onSettled: () => setProgress(null),
    onSuccess: ({ processed, workspace }) => {
      queryClient.setQueryData(queryKeys.workspace(slug), workspace)
      toast.success(`${processed} calibration images prepared`)
    },
    onError: (err) => toast.error("Calibration upload failed", { description: errorMessage(err) }),
  })

  return (
    <Section
      title="Calibration data"
      description={ws.calibration.summary}
      meta={
        uploaded ? (
          <StatusIndicator tone="success">Uploaded</StatusIndicator>
        ) : (
          <StatusIndicator tone="warning">Synthetic</StatusIndicator>
        )
      }
    >
      <FileDrop
        directory
        accept="image/png,image/jpeg"
        disabled={disabled}
        progress={progress}
        title={progress != null ? "Uploading images…" : "Drop a folder of PNG or JPEG images"}
        hint="100–500 images that resemble real inputs give the most accurate quantization."
        action={uploaded ? "Replace folder" : "Choose folder"}
        onFiles={(files) => {
          const images = files.filter((f) => IMAGE_EXT.test(f.name))
          if (!images.length) {
            toast.error("That selection contains no .png, .jpg or .jpeg files.")
            return
          }
          upload.mutate(images)
        }}
      />
    </Section>
  )
}

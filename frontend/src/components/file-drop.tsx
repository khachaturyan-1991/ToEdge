import { useId, useState } from "react"

import { FileButton } from "@/components/file-button"
import type { Button } from "@/components/ui/button"
import { Item, ItemActions, ItemContent, ItemDescription, ItemFooter, ItemMedia, ItemTitle } from "@/components/ui/item"
import { Progress } from "@/components/ui/progress"
import { Spinner } from "@/components/ui/spinner"
import { cn } from "@/lib/utils"

type FileDropProps = {
  accept?: string
  /** Lets the user pick a whole folder (images for calibration). */
  directory?: boolean
  disabled?: boolean
  icon?: React.ReactNode
  title: string
  hint?: React.ReactNode
  /** Label of the browse button. */
  action: string
  actionVariant?: React.ComponentProps<typeof Button>["variant"]
  /** Optional secondary actions rendered next to the browse button. */
  extraActions?: React.ReactNode
  /** Upload progress from 0 to 1; null when idle. */
  progress?: number | null
  onFiles: (files: File[]) => void
}

/** A drop zone row: drag files onto it, or use the button. Shows upload progress inline. */
export function FileDrop({
  accept,
  directory,
  disabled,
  icon,
  title,
  hint,
  action,
  actionVariant = "outline",
  extraActions,
  progress,
  onFiles,
}: FileDropProps) {
  const [dragging, setDragging] = useState(false)
  const hintId = useId()
  const busy = progress != null
  const inactive = disabled || busy

  return (
    <Item
      variant="outline"
      onDragOver={(e) => {
        e.preventDefault()
        if (!inactive) setDragging(true)
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault()
        setDragging(false)
        const files = Array.from(e.dataTransfer.files)
        if (!inactive && files.length) onFiles(files)
      }}
      className={cn("border-input border-dashed", dragging && "border-primary bg-primary/5")}
    >
      {icon && <ItemMedia variant="tile">{icon}</ItemMedia>}
      <ItemContent className="min-w-32">
        <ItemTitle className="line-clamp-2 break-all">{title}</ItemTitle>
        {hint && (
          <ItemDescription id={hintId} className="text-xs">
            {hint}
          </ItemDescription>
        )}
      </ItemContent>
      <ItemActions>
        {extraActions}
        <FileButton
          accept={accept}
          directory={directory}
          variant={actionVariant}
          disabled={inactive}
          aria-describedby={hint ? hintId : undefined}
          onFiles={onFiles}
        >
          {busy && <Spinner />}
          {busy ? "Uploading…" : action}
        </FileButton>
      </ItemActions>
      {busy && (
        <ItemFooter>
          <Progress value={Math.round(progress * 100)} aria-label="Upload progress" />
        </ItemFooter>
      )}
    </Item>
  )
}

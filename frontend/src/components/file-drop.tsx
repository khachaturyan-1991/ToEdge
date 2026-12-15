import { useId, useRef, useState } from "react"

import { Button } from "@/components/ui/button"
import { Progress } from "@/components/ui/progress"
import { Spinner } from "@/components/ui/spinner"
import { cn } from "@/lib/utils"

type FileDropProps = {
  accept?: string
  multiple?: boolean
  /** Lets the user pick a whole folder (images for calibration). */
  directory?: boolean
  disabled?: boolean
  title: string
  hint?: string
  /** Label of the browse button. */
  action?: string
  progress?: number | null
  onFiles: (files: File[]) => void
}

/** A compact drop row: drag files onto it, or use the button. Shows upload progress inline. */
export function FileDrop({ accept, multiple, directory, disabled, title, hint, action, progress, onFiles }: FileDropProps) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)
  const hintId = useId()
  const busy = progress != null
  const inactive = disabled || busy

  const pick = (list: FileList | null) => {
    const files = Array.from(list ?? [])
    if (files.length) onFiles(files)
  }

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault()
        if (!inactive) setDragging(true)
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault()
        setDragging(false)
        if (!inactive) pick(e.dataTransfer.files)
      }}
      className={cn(
        "flex items-center gap-4 rounded-md border border-dashed px-4 py-3 transition-colors",
        dragging && "border-foreground/40 bg-muted/60",
        disabled && "opacity-60",
      )}
    >
      <div className="min-w-0 flex-1">
        <p className="text-sm break-words">{title}</p>
        {hint && (
          <p id={hintId} className="text-muted-foreground text-xs">
            {hint}
          </p>
        )}
        {busy && <Progress value={Math.round((progress ?? 0) * 100)} className="mt-2 h-1" aria-label="Upload progress" />}
      </div>
      <Button
        type="button"
        variant="outline"
        size="sm"
        disabled={inactive}
        aria-describedby={hint ? hintId : undefined}
        onClick={() => inputRef.current?.click()}
      >
        {busy && <Spinner />}
        {action ?? (directory ? "Choose folder" : "Choose file")}
      </Button>
      <input
        ref={inputRef}
        type="file"
        className="hidden"
        accept={accept}
        multiple={multiple || directory}
        {...(directory ? { webkitdirectory: "", directory: "" } : {})}
        onChange={(e) => {
          pick(e.target.files)
          e.target.value = ""
        }}
      />
    </div>
  )
}

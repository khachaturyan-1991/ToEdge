import { useRef } from "react"

import { Button } from "@/components/ui/button"

/** A shadcn Button that opens the file picker and hands over the chosen files. */
export function FileButton({
  accept,
  multiple,
  directory,
  onFiles,
  ...props
}: Omit<React.ComponentProps<typeof Button>, "onClick" | "type" | "asChild"> & {
  accept?: string
  multiple?: boolean
  /** Lets the user pick a whole folder (images for calibration). */
  directory?: boolean
  onFiles: (files: File[]) => void
}) {
  const inputRef = useRef<HTMLInputElement>(null)
  return (
    <>
      <Button type="button" {...props} onClick={() => inputRef.current?.click()} />
      <input
        ref={inputRef}
        type="file"
        className="hidden"
        accept={accept}
        multiple={multiple || directory}
        disabled={props.disabled}
        {...(directory ? { webkitdirectory: "", directory: "" } : {})}
        onChange={(e) => {
          const files = Array.from(e.target.files ?? [])
          // Reset so picking the same file again still fires a change.
          e.target.value = ""
          if (files.length) onFiles(files)
        }}
      />
    </>
  )
}

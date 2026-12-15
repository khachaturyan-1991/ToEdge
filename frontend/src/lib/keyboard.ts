const IS_MAC = typeof navigator !== "undefined" && /Mac|iPhone|iPad/.test(navigator.platform)

/** The platform's command modifier as shown in shortcuts. */
export const MOD_KEY = IS_MAC ? "⌘" : "Ctrl"

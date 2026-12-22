// asmc-memory's session state, read by its pane.
export type ExportOutcome = {
  ok: boolean
  path?: string // the new export folder
  error?: string
  bytes?: number
  files?: number
  memories?: number // long-term memories in the store when it was exported
  at: string // ISO time the export finished
}

declare module 'claude-code' {
  interface PluginState {
    'asmc-memory': {
      exportDir: Shaped<string>
      exporting: Shaped<boolean>
      lastExport: Shaped<ExportOutcome | null>
      viewerUrl: Shaped<string> // the last drawing of the store, file://
      viewerNote: Shaped<string>
    }
  }
}

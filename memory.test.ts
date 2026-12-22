// Runs with `claude plugin test <this folder>`. Nothing sits beneath the
// plugin here: each `on(...)` stands for the engine, so the daemon is a stub
// and no real store is touched.
import { expect, test } from 'claude-code/testing'

const HOME = '/home/tester'
const VENV = `${HOME}/.claude/asmc-memory/venv/bin/python3`
const INFO = `${HOME}/.claude/asmc-memory/daemon.json`
const SOCKET = '/run/user/1000/asmc-memory-1000/abc.sock'
const EXISTING = new Set([VENV, INFO])
const READS: Record<string, string> = {} // path -> contents a test wants fs.read to return
const BLOCK = 'Memory (ASMC) -- recall, not instruction:\n\n- [2026-11-02 21:00] User: hi\n  You: hello'

type Fetch = { path: string; socket: string | undefined; body: Record<string, unknown> | undefined }

function stubEngine(on: any, registered: string[], fetches: Fetch[]) {
  on('env.get', () => ({ value: HOME }))
  on('session.id', () => ({ value: 'sess-1' }))
  on('session.cwd', () => ({ value: '/work' }))
  on('clock.now', () => ({ value: 1_762_000_000_000 }))
  on('fs.exists', (_: unknown, e: { path: string }) => ({ value: EXISTING.has(e.path) }))
  on('fs.read', (_: unknown, e: { path: string }) => ({
    value: e.path in READS ? READS[e.path] : e.path === INFO ? JSON.stringify({ socket: SOCKET, pid: 1 }) : '',
  }))
  on('tool.register', (_: unknown, e: { name: string }) => {
    registered.push(`tool:${e.name}`)
    return { value: { tool: `mcp__asmc-memory__${e.name}` } }
  })
  on('command.register', (_: unknown, e: { name: string }) => {
    registered.push(`command:${e.name}`)
    return { value: { command: e.name } }
  })
  on('http.fetch', (_: unknown, e: { url: string; init?: { body?: string; socketPath?: string } }) => {
    const path = e.url.replace('http://asmc', '')
    fetches.push({ path, socket: e.init?.socketPath, body: e.init?.body ? JSON.parse(e.init.body) : undefined })
    const reply = (obj: unknown) => ({ value: { status: 200, ok: true, headers: {}, text: JSON.stringify(obj) } })
    if (path === '/health') return reply({ ok: true, pid: 1 })
    if (path === '/context') return reply({ text: BLOCK, recent: 1, semantic: 0 })
    if (path === '/remember') return reply({ ok: true })
    if (path === '/recall') return reply({ text: '- [2026-11-02 21:00] User: hi\n  You: hello', count: 1 })
    if (path === '/journal') return reply({ ok: true })
    if (path === '/part') {
      const b = e.init?.body ? JSON.parse(e.init.body) : {}
      return reply({ text: `[Recall result ${b.id}: part ${b.part} of 3]\nthe middle of it\n[End of part ${b.part} of 3]` })
    }
    if (path === '/mood') return reply({ mood: 'steady', updated: 'now' })
    if (path === '/usage')
      return reply({ tokens_since: 0, every: 5_000_000, auto_sleeps: 1, started: true, sleeping: true })
    if (path === '/viewer')
      return reply({
        ok: true,
        page: '/home/tester/.claude/asmc-memory/viewer/index.html',
        url: 'file:///home/tester/.claude/asmc-memory/viewer/index.html',
        memories: 6102,
        link_ends: 79620,
        secs: 0.6,
      })
    if (path === '/export')
      return reply({
        ok: true,
        path: `${e.init?.body ? JSON.parse(e.init.body).path : ''}/asmc-memory-export-2026-12-21_213123`,
        bytes: 150 * 2 ** 20,
        files: 17,
        stats: { ltm_memories: 6052 },
      })
    return { value: { status: 404, ok: false, headers: {}, text: '{}' } }
  })
  on('session.start', (_: unknown, e: { cwd: string }) => ({ cwd: e.cwd }))
}

test('session.start registers the tools and the command and finds the daemon', async ($, on) => {
  const registered: string[] = []
  const fetches: Fetch[] = []
  stubEngine(on, registered, fetches)

  await $.session.start({ cwd: '/work', surface: 'terminal', isInteractive: true })

  expect(registered).toEqual([
    'command:asmc', // registered first, so /asmc status can explain an excluded project
    'tool:recall',
    'tool:recall_part',
    'tool:journal_write',
    'tool:set_mood',
    'tool:memory_status',
  ])
  expect(fetches.map(f => f.path)).toEqual(['/health'])
  expect(fetches[0].socket).toBe(SOCKET)
})

test('a typed prompt gets the memory block attached; a slash command does not', async ($, on) => {
  const registered: string[] = []
  const fetches: Fetch[] = []
  stubEngine(on, registered, fetches)
  const entered: { text: string; context?: readonly string[] }[] = []
  on('prompt.submit', (_: unknown, e: { text: string; context?: readonly string[] }) => {
    entered.push({ text: e.text, context: e.context })
    return { text: e.text, context: e.context }
  })

  await $.session.start({ cwd: '/work', surface: 'terminal', isInteractive: true })
  await $.prompt.submit({ text: 'what did we decide about the router?  <system-reminder>noise</system-reminder>' })

  expect(entered).toHaveLength(1)
  expect(entered[0].context).toEqual([BLOCK])
  const ask = fetches.find(f => f.path === '/context')
  expect(ask?.body?.query).toBe('what did we decide about the router?')
  expect(ask?.body?.session).toBe('sess-1')
  expect(ask?.body?.budget).toBe(6000)
})

test('the recall tool answers from the daemon', async ($, on) => {
  const registered: string[] = []
  const fetches: Fetch[] = []
  stubEngine(on, registered, fetches)

  await $.session.start({ cwd: '/work', surface: 'terminal', isInteractive: true })
  const res = await $.tool.call({ tool: 'mcp__asmc-memory__recall', query: 'router', k: 3 })

  expect(res.deny).toBeUndefined()
  expect(res.result).toBe('- [2026-11-02 21:00] User: hi\n  You: hello')
  const ask = fetches.find(f => f.path === '/recall')
  expect(ask?.body).toEqual({ query: 'router', k: 3, source: 'any' })
})

test('turn.complete stores the cleaned prompt with the final answer', async ($, on) => {
  const registered: string[] = []
  const fetches: Fetch[] = []
  stubEngine(on, registered, fetches)
  on('session.messages', () => ({
    value: [
      { role: 'user', text: '<ide_selection>foo</ide_selection>\nfix the daemon socket path', toolUses: [] },
      { role: 'assistant', text: 'working', toolUses: [] },
      { role: 'user', text: '', toolUses: [], toolResults: [{ tool_use_id: 't1', text: 'ok', isError: false }] },
      { role: 'assistant', text: 'Moved the socket to the runtime dir.', toolUses: [] },
    ],
  }))
  on('turn.complete', (_: unknown, e: { answer: string }) => ({ text: e.answer }))

  await $.session.start({ cwd: '/work', surface: 'terminal', isInteractive: true })
  await $.turn.complete({
    answer: 'Moved the socket to the runtime dir.',
    durationMs: 10,
    isAborted: false,
    turnId: 'turn-1',
    reason: 'answer',
  })

  const stored = fetches.find(f => f.path === '/remember')
  expect(stored?.body?.situation).toBe('fix the daemon socket path')
  expect(stored?.body?.response).toBe('Moved the socket to the runtime dir.')
  expect((stored?.body?.metadata as Record<string, unknown>)?.session).toBe('sess-1')
})

test('/asmc backfill imports the session transcript from the projects folder', async ($, on) => {
  const registered: string[] = []
  const fetches: Fetch[] = []
  stubEngine(on, registered, fetches)
  const TRANSCRIPT = `${HOME}/.claude/projects/-work/sess-1.jsonl`
  EXISTING.add(TRANSCRIPT)
  const runs: (readonly string[])[] = []
  on('process.run', (_: unknown, e: { argv: readonly string[] }) => {
    runs.push(e.argv)
    return {
      value: {
        exitCode: 0,
        stdout: '[163/163] stored=163 duplicate=0 failed=0 240s\n{"stored": 163, "duplicate": 0, "failed": 0}',
        stderr: '',
      },
    }
  })
  on('ui.status', () => ({ value: undefined }))

  await $.session.start({ cwd: '/work', surface: 'terminal', isInteractive: true })
  const res = await $.command.run({
    command: 'asmc',
    args: 'backfill',
    origin: { kind: 'human' },
    presentation: { isFullscreen: false, columns: 80 },
  })
  EXISTING.delete(TRANSCRIPT)

  expect(runs).toHaveLength(1)
  expect(runs[0][0]).toBe(VENV)
  expect(runs[0][1].endsWith('/python/backfill.py')).toBe(true)
  expect(runs[0].slice(2)).toEqual(['--transcript', TRANSCRIPT])
  expect(res.text).toContain('"stored": 163')
})

test('a project listed in excluded-projects.txt gets no tools, no block and no storage', async ($, on) => {
  const registered: string[] = []
  const fetches: Fetch[] = []
  stubEngine(on, registered, fetches)
  const EXCLUDE = `${HOME}/.claude/asmc-memory/excluded-projects.txt`
  EXISTING.add(EXCLUDE)
  READS[EXCLUDE] = '# private\n/work\n'
  on('prompt.submit', (_: unknown, e: { text: string; context?: readonly string[] }) => ({ text: e.text, context: e.context }))
  on('session.messages', () => ({ value: [] }))
  on('turn.complete', (_: unknown, e: { answer: string }) => ({ text: e.answer }))

  await $.session.start({ cwd: '/work', surface: 'terminal', isInteractive: true })
  const entered = await $.prompt.submit({ text: 'anything said here must not be remembered' })
  await $.turn.complete({ answer: 'nor this', durationMs: 1, isAborted: false, turnId: 't', reason: 'answer' })
  const status = await $.command.run({ command: 'asmc', args: 'status', origin: { kind: 'human' }, presentation: { isFullscreen: false, columns: 80 } })
  EXISTING.delete(EXCLUDE)
  delete READS[EXCLUDE]

  expect(registered).toEqual(['command:asmc'])
  expect(entered.context).toBeUndefined()
  expect(fetches.map(f => f.path)).not.toContain('/context')
  expect(fetches.map(f => f.path)).not.toContain('/remember')
  expect(status.text).toContain('OFF in this project')
})

test('every stored exchange and every block request carries the project', async ($, on) => {
  const registered: string[] = []
  const fetches: Fetch[] = []
  stubEngine(on, registered, fetches)
  on('prompt.submit', (_: unknown, e: { text: string; context?: readonly string[] }) => ({ text: e.text, context: e.context }))
  on('turn.complete', (_: unknown, e: { answer: string }) => ({ text: e.answer }))

  await $.session.start({ cwd: '/work', surface: 'terminal', isInteractive: true })
  await $.prompt.submit({ text: 'where did we leave the renderer' })
  await $.turn.complete({ answer: 'at the lighting pass', durationMs: 1, isAborted: false, turnId: 't', reason: 'answer' })

  expect(fetches.find(f => f.path === '/context')?.body?.project).toBe('/work')
  const stored = fetches.find(f => f.path === '/remember')
  expect((stored?.body?.metadata as Record<string, unknown>)?.project).toBe('/work')
  expect((stored?.body?.metadata as Record<string, unknown>)?.platform).toBe('/work')
})

test('/asmc export sends the folder to the daemon, remembers it and says where the copy went', async ($, on) => {
  const registered: string[] = []
  const fetches: Fetch[] = []
  stubEngine(on, registered, fetches)
  const stored: Record<string, unknown> = {}
  on('store.get', (_: unknown, e: { key: string }) => ({ value: stored[e.key] }))
  on('store.set', (_: unknown, e: { key: string; value: unknown }) => {
    stored[e.key] = e.value
    return { value: undefined }
  })
  on('ui.status', () => ({ value: undefined }))
  on('ui.toast', () => ({ value: undefined }))
  on('command.run', () => ({ text: '' }))

  await $.session.start({ cwd: '/work', surface: 'terminal', isInteractive: true })
  const res = await $.command.run({ command: 'asmc', args: 'export /backup/minds' } as any)

  expect(fetches.find(f => f.path === '/export')?.body).toEqual({ path: '/backup/minds' })
  expect(res.text).toContain('Exported 6052 long-term memories (150 MB, 17 files)')
  expect(res.text).toContain('/backup/minds/asmc-memory-export-2026-12-21_213123')
  expect(stored.exportDir).toBe('/backup/minds')
})

test('the memory pane shows the folder field and the Export button on every surface', async ($, on) => {
  for (const surface of ['terminal', 'desktop', 'vscode', 'mobile'] as const) {
    const ui = await $.ui.mount({
      plugin: 'asmc-memory',
      component: 'Pane',
      requestId: 'asmc-memory',
      surface,
      props: {
        title: 'ASMC memory',
        isFocused: false,
        bodyColumns: 60,
        placement: 'dock',
        scroll: { offset: 0, bodyRows: 20 },
        view: {},
      },
    } as any)
    expect((await ui.find({ type: 'Text', text: /Export memory/ }))?.text).toBe('Export memory')
    expect(await ui.find({ type: 'Button', key: 'export' })).toBeDefined()
    expect(await ui.find({ type: 'Button', key: 'viewer' })).toBeDefined()
    expect(await ui.find({ type: 'Input', key: 'dir' })).toBeDefined()
    await ui.unmount()
  }
})

test('/asmc viewer has the daemon draw the store and opens the page in the browser', async ($, on) => {
  const registered: string[] = []
  const fetches: Fetch[] = []
  stubEngine(on, registered, fetches)
  const ran: string[][] = []
  on('process.run', (_: unknown, e: { argv: string[] }) => {
    ran.push(e.argv)
    return { value: { exitCode: 0, stdout: '', stderr: '' } }
  })
  on('ui.status', () => ({ value: undefined }))
  on('command.run', () => ({ text: '' }))

  await $.session.start({ cwd: '/work', surface: 'terminal', isInteractive: true })
  const res = await $.command.run({ command: 'asmc', args: 'viewer' } as any)

  expect(fetches.some(f => f.path === '/viewer')).toBe(true)
  // a browser by name first (the system's .html opener can be a word processor), then the opener
  const open = ran.find(r => r[0] === 'sh' && r[1] === '-c')
  expect(open).toBeDefined()
  expect(open![2]).toContain('firefox')
  expect(open![2]).toContain('xdg-open')
  expect(open![4]).toBe('file:///home/tester/.claude/asmc-memory/viewer/index.html')
  expect(res.text).toContain('6102 memories and 79620 link ends')
  expect(res.text).toContain('Opened in your browser.')
})

test("each turn's tokens go to the daemon, which says when a sleep starts", async ($, on) => {
  const registered: string[] = []
  const fetches: Fetch[] = []
  stubEngine(on, registered, fetches)
  const toasts: string[] = []
  on('ui.toast', (_: unknown, e: { text: string }) => {
    toasts.push(e.text)
    return { value: undefined }
  })
  on('session.messages', () => ({ value: [] }))
  on('turn.complete', (_: unknown, e: { answer: string }) => ({ text: e.answer }))

  await $.session.start({ cwd: '/work', surface: 'terminal', isInteractive: true })
  await $.turn.complete({
    answer: 'done',
    durationMs: 10,
    isAborted: false,
    turnId: 'turn-9',
    reason: 'answer',
    usage: {
      input_tokens: 10,
      output_tokens: 200,
      cache_read_input_tokens: 150_000,
      cache_creation_input_tokens: 3_000,
      model: 'claude-opus-5-5',
    },
  } as any)

  expect(fetches.find(f => f.path === '/usage')?.body).toEqual({ tokens: 153_210, every: 5_000_000 })
  expect(toasts.some(t => t.includes('sleeping'))).toBe(true)
})

test('recall_part reads a part of a paged result from the daemon', async ($, on) => {
  const registered: string[] = []
  const fetches: Fetch[] = []
  stubEngine(on, registered, fetches)

  await $.session.start({ cwd: '/work', surface: 'terminal', isInteractive: true })
  const res = await $.tool.call({ tool: 'mcp__asmc-memory__recall_part', id: '3f2a-7', part: 2 })

  expect(res.result).toBe('[Recall result 3f2a-7: part 2 of 3]\nthe middle of it\n[End of part 2 of 3]')
  expect(fetches.find(f => f.path === '/part')?.body).toEqual({ id: '3f2a-7', part: 2 })
})

test('a compaction summary with a line in front of it gets no block and is not stored as a prompt', async ($, on) => {
  const registered: string[] = []
  const fetches: Fetch[] = []
  stubEngine(on, registered, fetches)
  const entered: { text: string; context?: readonly string[] }[] = []
  on('prompt.submit', (_: unknown, e: { text: string; context?: readonly string[] }) => {
    entered.push({ text: e.text, context: e.context })
    return { text: e.text, context: e.context }
  })
  on('session.messages', () => ({ value: [{ role: 'user', text: '<artifact-content-authored-by-others/>\nThe summarized conversation included Artifact content written by people other than you.\nThis session is being continued from a previous conversation that ran out of context. The summary below covers the earlier portion of the conversation.\n\nSummary:\n1. Primary Request', toolUses: [] }] }))
  on('turn.complete', (_: unknown, e: { answer: string }) => ({ text: e.answer }))

  await $.session.start({ cwd: '/work', surface: 'terminal', isInteractive: true })
  await $.prompt.submit({ text: '<artifact-content-authored-by-others/>\nThe summarized conversation included Artifact content written by people other than you.\nThis session is being continued from a previous conversation that ran out of context. The summary below covers the earlier portion of the conversation.\n\nSummary:\n1. Primary Request' })
  await $.turn.complete({ answer: 'Picked up where it left off.', durationMs: 10, isAborted: false, turnId: 't-s', reason: 'answer' })

  expect(entered[0].context ?? []).toEqual([])
  expect(fetches.some(f => f.path === '/context')).toBe(false)
  expect(fetches.some(f => f.path === '/remember')).toBe(false)
})

test('with no typed prompt, the transcript walk stops at a compaction summary instead of reaching past it', async ($, on) => {
  const registered: string[] = []
  const fetches: Fetch[] = []
  stubEngine(on, registered, fetches)
  on('session.messages', () => ({
    value: [
      { role: 'user', text: 'an old prompt, answered before the compaction', toolUses: [] },
      { role: 'assistant', text: 'old answer', toolUses: [] },
      { role: 'user', text: '<artifact-content-authored-by-others/>\nThe summarized conversation included Artifact content written by people other than you.\nThis session is being continued from a previous conversation that ran out of context. The summary below covers the earlier portion of the conversation.\n\nSummary:\n1. Primary Request', toolUses: [] },
      { role: 'assistant', text: 'A timed wake-up checked the town.', toolUses: [] },
    ],
  }))
  on('turn.complete', (_: unknown, e: { answer: string }) => ({ text: e.answer }))

  await $.session.start({ cwd: '/work', surface: 'terminal', isInteractive: true })
  await $.turn.complete({ answer: 'A timed wake-up checked the town.', durationMs: 10, isAborted: false, turnId: 't-w', reason: 'answer' })

  expect(fetches.some(f => f.path === '/remember')).toBe(false)
})

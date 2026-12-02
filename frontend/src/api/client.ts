import type {
  BenchmarkSummary,
  DatasetInfo,
  ExecutionPolicy,
  PresetScenario,
  RunSummary,
  SampleItem,
  TaskSpec,
  TaskType,
  WorkflowRunRecord,
} from '../types/workflow'

const API_BASE = '/api'

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json' },
    ...init,
  })
  if (!res.ok) {
    const text = await res.text()
    throw new Error(`API ${res.status}: ${text}`)
  }
  return res.json() as Promise<T>
}

export const api = {
  getHealth: () => fetchJson<Record<string, any>>(`${API_BASE}/health`),
  getDatasets: () => fetchJson<DatasetInfo[]>(`${API_BASE}/datasets`),
  getPresets: () => fetchJson<PresetScenario[]>(`${API_BASE}/presets`),
  getTasks: () => fetchJson<TaskSpec[]>(`${API_BASE}/tasks`),
  getSamples: (datasetId: string, split: string = 'test') =>
    fetchJson<{ dataset_id: string; split: string; total: number; samples: SampleItem[] }>(
      `${API_BASE}/datasets/${encodeURIComponent(datasetId)}/samples?split=${encodeURIComponent(split)}`
    ),
  startRun: (params: {
    dataset_id: string
    sample_id: string
    task_type: TaskType
    policy: ExecutionPolicy
    step_mode: boolean
    use_llm_reasoning: boolean
  }) =>
    fetchJson<{ run_id: string; run: WorkflowRunRecord }>(`${API_BASE}/runs`, {
      method: 'POST',
      body: JSON.stringify(params),
    }),
  getRun: (runId: string) =>
    fetchJson<WorkflowRunRecord>(`${API_BASE}/runs/${encodeURIComponent(runId)}`),
  listRuns: () => fetchJson<RunSummary[]>(`${API_BASE}/runs`),
  controlRun: (runId: string, action: 'step' | 'pause' | 'resume' | 'cancel') =>
    fetchJson<{ status: string; run_id: string }>(
      `${API_BASE}/runs/${encodeURIComponent(runId)}/control`,
      {
        method: 'POST',
        body: JSON.stringify({ action }),
      }
    ),
  getBenchmark: () => fetchJson<BenchmarkSummary>(`${API_BASE}/benchmarks/latest`),
  getRevisionBenchmark: () => fetchJson<Record<string, any>>(`${API_BASE}/benchmarks/revision`),
  getIclrBenchmark: () => fetchJson<Record<string, any>>(`${API_BASE}/benchmarks/iclr`),
  getConferenceBenchmark: () => fetchJson<Record<string, any>>(`${API_BASE}/benchmarks/conference`),
  getLargeScaleBenchmark: () => fetchJson<Record<string, any>>(`${API_BASE}/benchmarks/large_scale`),
}

export function connectRunWebSocket(
  runId: string,
  onMessage: (msg: any) => void,
  onClose?: () => void
): WebSocket {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  const wsUrl = `${proto}//${window.location.host}/ws/runs/${encodeURIComponent(runId)}`
  const ws = new WebSocket(wsUrl)
  ws.onmessage = (ev) => {
    try {
      const parsed = JSON.parse(ev.data)
      onMessage(parsed)
    } catch {
      // ignore malformed frames
    }
  }
  ws.onclose = () => {
    if (onClose) onClose()
  }
  return ws
}

export type NodeStatus =
  | 'idle'
  | 'running'
  | 'waiting_step'
  | 'completed'
  | 'skipped'
  | 'error'

export type TaskType =
  | 'tool_wear_screening'
  | 'tool_wear_detection'
  | 'root_cause_analysis'
  | 'sensor_drift_monitoring'
  | 'visual_flank_inspection'
  | 'countermeasure_recommendation'

export type ExecutionPolicy =
  | 'agent_adaptive'
  | 'vision_only'
  | 'ts_only'
  | 'fixed_fusion'

export interface DatasetInfo {
  dataset_id: string
  title: string
  source: string
  license: string
  domain: string
  modalities: string[]
  classes: string[]
  class_kr: Record<string, string>
  has_root_cause_gt: boolean
  description: string
  total_samples: number
  test_samples: number
}

export interface PresetScenario {
  id: string
  title: string
  badge: string
  description: string
  dataset_id: string
  sample_id: string
  task_type: TaskType
  policy: ExecutionPolicy
  use_llm_reasoning: boolean
}

export interface TaskSpec {
  task_type: TaskType
  title: string
  description: string
  default_modalities: string[]
  supports_escalation: boolean
  evaluation_type: string
}

export interface SampleItem {
  sample_id: string
  dataset_id: string
  split: string
  label: string
  label_kr?: string
  tool_id?: string
  ride_id?: number
  blade_id?: number
  tool_image_url?: string
  spec_x_url?: string
  spec_y_url?: string
  spec_z_url?: string
}

export interface NodeExecutionRecord {
  node_id: string
  node_type: string
  label: string
  status: NodeStatus
  started_at?: string | null
  ended_at?: string | null
  latency_ms?: number | null
  command: Record<string, any>
  inputs_summary: Record<string, any>
  outputs_summary: Record<string, any>
  reasoning?: string | null
  visualization: Record<string, any>
  error?: string | null
}

export interface EdgeExecutionRecord {
  edge_id: string
  source: string
  target: string
  label: string
  status: 'idle' | 'active' | 'completed' | 'skipped'
  data_summary: string
}

export interface WorkflowEvent {
  event_id: number
  run_id: string
  timestamp: string
  event_type: string
  node_id?: string | null
  edge_id?: string | null
  payload: Record<string, any>
}

export interface WorkflowRunRecord {
  run_id: string
  created_at: string
  dataset: string
  sample_id: string
  ground_truth_label?: string | null
  tool_id?: string | null
  ride_id?: number | null
  blade_id?: number | null
  task_type: TaskType
  policy: ExecutionPolicy
  step_mode: boolean
  use_llm_reasoning: boolean
  status: string
  total_latency_ms: number
  fms_called: string[]
  fms_skipped: string[]
  escalated: boolean
  plan?: Record<string, any> | null
  nodes: Record<string, NodeExecutionRecord>
  edges: Record<string, EdgeExecutionRecord>
  final_result: Record<string, any>
  events: WorkflowEvent[]
}

export interface RunSummary {
  run_id: string
  created_at: string
  dataset: string
  sample_id: string
  tool_id?: string | null
  ground_truth_label?: string | null
  task_type: TaskType
  policy: ExecutionPolicy
  status: string
  total_latency_ms: number
  fms_called: string[]
  fms_skipped: string[]
  escalated: boolean
  predicted_class?: string | null
  confidence?: number | null
  anomaly_score?: number | null
  correct?: boolean | null
}

export interface BenchmarkSummary {
  generated_at?: string
  split?: string
  num_test_samples?: number
  models?: Record<string, any>
  experiments?: Record<string, any>
  task_routing_audit?: any[]
}

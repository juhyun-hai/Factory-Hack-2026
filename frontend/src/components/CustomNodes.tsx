import React from 'react'
import { Handle, Position, type NodeProps } from '@xyflow/react'
import {
  Activity,
  Brain,
  CheckCircle2,
  Database,
  Eye,
  FileText,
  GitMerge,
  ListChecks,
  Loader2,
  PauseCircle,
  Search,
  SkipForward,
  AlertTriangle,
} from 'lucide-react'
import type { NodeExecutionRecord } from '../types/workflow'

export interface MfgNodeData extends Record<string, unknown> {
  record: NodeExecutionRecord
  subtitle: string
  accent: string
  metricPreview?: string
}

const NODE_ICONS: Record<string, React.ReactNode> = {
  dataset: <Database size={16} />,
  retrieval: <Search size={16} />,
  planner: <ListChecks size={16} />,
  vision_fm: <Eye size={16} />,
  ts_fm: <Activity size={16} />,
  log_fm: <FileText size={16} />,
  fusion: <GitMerge size={16} />,
  reasoning: <Brain size={16} />,
}

const STATUS_KR: Record<string, string> = {
  idle: '대기',
  running: '실행 중',
  waiting_step: 'Step 대기',
  completed: '완료',
  skipped: '스킵됨',
  error: '오류',
}

function StatusIcon({ status }: { status: string }) {
  switch (status) {
    case 'running':
      return <Loader2 size={11} />
    case 'waiting_step':
      return <PauseCircle size={11} />
    case 'completed':
      return <CheckCircle2 size={11} />
    case 'skipped':
      return <SkipForward size={11} />
    case 'error':
      return <AlertTriangle size={11} />
    default:
      return null
  }
}

export const MfgWorkflowNode: React.FC<NodeProps> = ({ data, selected }) => {
  const nodeData = data as MfgNodeData
  const rec = nodeData.record
  const status = rec?.status || 'idle'
  const icon = NODE_ICONS[rec?.node_type || 'planner'] || <ListChecks size={16} />

  const showTarget = rec?.node_id !== 'dataset'
  const showSource = rec?.node_id !== 'reasoning'

  return (
    <div
      className={`mfg-node status-${status} ${selected ? 'selected' : ''}`}
      data-node-id={rec?.node_id}
    >
      {showTarget && <Handle type="target" position={Position.Left} />}

      <div className="node-accent-bar" style={{ background: nodeData.accent }} />
      <div className="node-body">
        <div className="node-header">
          <div className="node-icon-box" style={{ background: nodeData.accent }}>
            {icon}
          </div>
          <div className="node-title-wrap">
            <div className="node-title">{rec?.label || 'Node'}</div>
            <div className="node-subtitle">{nodeData.subtitle}</div>
          </div>
        </div>

        {nodeData.metricPreview && (
          <div className="node-metric-line" title={nodeData.metricPreview}>
            {nodeData.metricPreview}
          </div>
        )}

        <div className="node-footer">
          <span className={`status-badge ${status}`}>
            <StatusIcon status={status} />
            {STATUS_KR[status] || status}
          </span>
          <span className="node-latency">
            {rec?.latency_ms != null ? `${rec.latency_ms.toFixed(0)} ms` : '—'}
          </span>
        </div>
      </div>

      {showSource && <Handle type="source" position={Position.Right} />}
    </div>
  )
}

export const customNodeTypes = {
  mfgNode: MfgWorkflowNode,
}

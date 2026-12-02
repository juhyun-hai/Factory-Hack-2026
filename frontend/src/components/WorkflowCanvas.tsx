import React, { useMemo } from 'react'
import {
  Background,
  BackgroundVariant,
  Controls,
  MarkerType,
  MiniMap,
  ReactFlow,
  type Edge,
  type Node,
} from '@xyflow/react'
import { customNodeTypes, type MfgNodeData } from './CustomNodes'
import type {
  EdgeExecutionRecord,
  NodeExecutionRecord,
  WorkflowRunRecord,
} from '../types/workflow'

interface WorkflowCanvasProps {
  run: WorkflowRunRecord | null
  selectedNodeId: string | null
  onSelectNode: (nodeId: string) => void
}

// Compact 4-column n8n layout (~1120px wide) so every node stays BIG & readable!
const NODE_LAYOUT: Record<
  string,
  { x: number; y: number; subtitle: string; accent: string; defaultLabel: string; nodeType: string }
> = {
  dataset: {
    x: 20,
    y: 120,
    subtitle: '멀티모달 제조 데이터 입력',
    accent: '#14b8a6',
    defaultLabel: '1. 입력 데이터 (Dataset)',
    nodeType: 'dataset',
  },
  retrieval: {
    x: 20,
    y: 340,
    subtitle: '유사 공정 & 가용 모달리티 탐색',
    accent: '#0ea5e9',
    defaultLabel: '2. 유사 공정 탐색 (Retrieval)',
    nodeType: 'retrieval',
  },
  planner: {
    x: 310,
    y: 230,
    subtitle: '작업 분석 · 5개 FM 동적 라우팅',
    accent: '#f59e0b',
    defaultLabel: '3. 작업 지휘 & FM 선택',
    nodeType: 'planner',
  },
  vision_dinov2: {
    x: 610,
    y: 10,
    subtitle: 'facebook/dinov2-base (동결)',
    accent: '#a855f7',
    defaultLabel: 'Vision FM 1 · DINOv2',
    nodeType: 'vision_fm',
  },
  vision_clip: {
    x: 610,
    y: 132,
    subtitle: 'openai/clip-vit-base (제로샷)',
    accent: '#c084fc',
    defaultLabel: 'Vision FM 2 · CLIP',
    nodeType: 'vision_fm',
  },
  ts_ttm: {
    x: 610,
    y: 254,
    subtitle: 'IBM Granite TTM-r2 (512→96)',
    accent: '#06b6d4',
    defaultLabel: 'TS FM 1 · Granite TTM',
    nodeType: 'ts_fm',
  },
  ts_chronos: {
    x: 610,
    y: 376,
    subtitle: 'Amazon Chronos-Bolt (확률예측)',
    accent: '#22d3ee',
    defaultLabel: 'TS FM 2 · Chronos-Bolt',
    nodeType: 'ts_fm',
  },
  log_bge: {
    x: 610,
    y: 498,
    subtitle: 'BAAI/bge-small (로그 검색)',
    accent: '#fb923c',
    defaultLabel: 'Log FM · BGE-Small',
    nodeType: 'log_fm',
  },
  fusion: {
    x: 920,
    y: 155,
    subtitle: '불확실성 기반 신뢰도 가중 융합',
    accent: '#ec4899',
    defaultLabel: '4. 멀티모달 신뢰도 융합',
    nodeType: 'fusion',
  },
  reasoning: {
    x: 920,
    y: 350,
    subtitle: 'Qwen2.5 원인 분석 & 최종 진단',
    accent: '#10b981',
    defaultLabel: '5. 원인 추론 & 최종 진단',
    nodeType: 'reasoning',
  },
}

const DEFAULT_EDGES = [
  { id: 'dataset->retrieval', source: 'dataset', target: 'retrieval', label: '공정 메타' },
  { id: 'retrieval->planner', source: 'retrieval', target: 'planner', label: '추천 FM 풀' },
  { id: 'planner->vision_dinov2', source: 'planner', target: 'vision_dinov2', label: 'RGB' },
  { id: 'planner->vision_clip', source: 'planner', target: 'vision_clip', label: 'RGB+텍스트' },
  { id: 'planner->ts_ttm', source: 'planner', target: 'ts_ttm', label: '다변량 시계열' },
  { id: 'planner->ts_chronos', source: 'planner', target: 'ts_chronos', label: '1D 센서' },
  { id: 'planner->log_bge', source: 'planner', target: 'log_bge', label: '공정 로그' },
  { id: 'vision_dinov2->ts_ttm', source: 'vision_dinov2', target: 'ts_ttm', label: '⚡ 에스컬레이션' },
  { id: 'vision_dinov2->fusion', source: 'vision_dinov2', target: 'fusion', label: '' },
  { id: 'vision_clip->fusion', source: 'vision_clip', target: 'fusion', label: '' },
  { id: 'ts_ttm->fusion', source: 'ts_ttm', target: 'fusion', label: '' },
  { id: 'ts_chronos->fusion', source: 'ts_chronos', target: 'fusion', label: '' },
  { id: 'log_bge->fusion', source: 'log_bge', target: 'fusion', label: '' },
  { id: 'fusion->reasoning', source: 'fusion', target: 'reasoning', label: '융합 증거' },
]

function buildMetricPreview(rec?: NodeExecutionRecord): string | undefined {
  if (!rec) return undefined
  if (rec.status === 'skipped') return '스킵됨 (호출 안 함)'
  if (rec.status === 'waiting_step') return '⏸ Step 버튼 클릭 대기 중'
  if (rec.status === 'error') return rec.error || '실행 오류'
  const out = rec.outputs_summary || {}

  if (rec.node_id === 'dataset' && out.sample_id) {
    return `${out.sample_id} · 정답: ${out['실제 정답 (GT)'] || out.ground_truth_label}`
  }
  if (rec.node_id === 'retrieval' && out.recommended_pool) {
    return `가용 FM ${(out.recommended_pool as string[]).length}종 추천`
  }
  if (rec.node_id === 'planner' && out.selected_fms) {
    return `선택: ${(out.selected_fms as string[]).length}종 실행`
  }
  if (
    ['vision_dinov2', 'vision_clip', 'ts_ttm', 'ts_chronos', 'log_bge'].includes(rec.node_id) &&
    out.predicted_class
  ) {
    const conf = out.confidence != null ? `${(out.confidence * 100).toFixed(0)}%` : ''
    return `${out.predicted_class} (${conf}) · 이상 ${(out.anomaly_score ?? 0).toFixed(2)}`
  }
  if (rec.node_id === 'fusion' && out['융합 최종 판정']) {
    return `${out['융합 최종 판정']} (${out['최종 확신도'] || ''})`
  }
  if (rec.node_id === 'reasoning' && out.predicted_class_kr) {
    return `${out.predicted_class_kr} ${out.matches_ground_truth ? '✅' : '❌'}`
  }
  return undefined
}

export const WorkflowCanvas: React.FC<WorkflowCanvasProps> = ({
  run,
  selectedNodeId,
  onSelectNode,
}) => {
  const nodes: Node<MfgNodeData>[] = useMemo(() => {
    return Object.entries(NODE_LAYOUT).map(([nodeId, meta]) => {
      const rec: NodeExecutionRecord = run?.nodes?.[nodeId] || {
        node_id: nodeId,
        node_type: meta.nodeType,
        label: meta.defaultLabel,
        status: 'idle',
        command: {},
        inputs_summary: {},
        outputs_summary: {},
        visualization: {},
      }
      return {
        id: nodeId,
        type: 'mfgNode',
        position: { x: meta.x, y: meta.y },
        selected: selectedNodeId === nodeId,
        data: {
          record: rec,
          subtitle: meta.subtitle,
          accent: meta.accent,
          metricPreview: buildMetricPreview(rec),
        },
      }
    })
  }, [run, selectedNodeId])

  const edges: Edge[] = useMemo(() => {
    return DEFAULT_EDGES.map((def) => {
      const edgeRec: EdgeExecutionRecord | undefined = run?.edges?.[def.id]
      const status = edgeRec?.status || 'idle'
      const isEsc = def.id === 'vision_dinov2->ts_ttm'

      let stroke = '#334155'
      let strokeWidth = 1.8
      let animated = false
      let strokeDasharray: string | undefined = isEsc ? '6 4' : undefined

      if (status === 'active') {
        stroke = '#38bdf8'
        strokeWidth = 3.2
        animated = true
        strokeDasharray = undefined
      } else if (status === 'completed') {
        stroke = isEsc ? '#f59e0b' : '#22c55e'
        strokeWidth = 2.6
        animated = isEsc
        strokeDasharray = undefined
      } else if (status === 'skipped') {
        stroke = '#1e293b'
        strokeWidth = 1.0
        strokeDasharray = '3 6'
      }

      return {
        id: def.id,
        source: def.source,
        target: def.target,
        type: 'smoothstep',
        animated,
        label: status === 'skipped' ? '' : edgeRec?.data_summary || def.label,
        labelStyle: {
          fill: status === 'completed' ? '#e2e8f0' : status === 'active' ? '#7dd3fc' : '#64748b',
          fontSize: 10.5,
          fontWeight: 600,
        },
        labelBgStyle: { fill: '#0f1117', fillOpacity: 0.9 },
        labelBgPadding: [4, 2] as [number, number],
        labelBgBorderRadius: 4,
        style: {
          stroke,
          strokeWidth,
          strokeDasharray,
          opacity: status === 'skipped' ? 0.22 : 1,
        },
        markerEnd: {
          type: MarkerType.ArrowClosed,
          color: stroke,
          width: 15,
          height: 15,
        },
      }
    })
  }, [run])

  const calledCount = run?.fms_called?.length || 0
  const skippedCount = run?.fms_skipped?.length || 0

  return (
    <div className="canvas-area">
      <div className="canvas-hud">
        <div className={`hud-pill status-${run?.status || 'idle'}`}>
          상태: <strong>{run ? run.status.toUpperCase() : '준비됨'}</strong>
        </div>
        {run && (
          <>
            <div className="hud-pill">
              호출된 FM: <strong>{calledCount} / 5개</strong>
              {skippedCount > 0 ? ` (${skippedCount}개 자동 스킵)` : ''}
            </div>
            {run.escalated && (
              <div className="hud-pill status-waiting_step">
                ⚡ 동적 에스컬레이션 발동 (시계열/로그 FM 추가 호출)
              </div>
            )}
            <div className="hud-pill">
              총 소요시간: <strong>{run.total_latency_ms.toFixed(0)} ms</strong>
            </div>
          </>
        )}
      </div>

      <ReactFlow
        nodes={nodes}
        edges={edges}
        nodeTypes={customNodeTypes}
        onNodeClick={(_, node) => onSelectNode(node.id)}
        fitView
        fitViewOptions={{ padding: 0.12 }}
        minZoom={0.45}
        maxZoom={1.7}
        proOptions={{ hideAttribution: true }}
      >
        <Background variant={BackgroundVariant.Dots} gap={20} size={1.2} color="#232a3a" />
        <Controls />
        <MiniMap
          nodeColor={(n) => (n.data as MfgNodeData)?.accent || '#6366f1'}
          maskColor="rgba(15, 17, 23, 0.72)"
        />
      </ReactFlow>
    </div>
  )
}

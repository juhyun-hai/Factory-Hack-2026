import React, { useState } from 'react'
import { Layers, Focus, Code2 } from 'lucide-react'
import type { NodeExecutionRecord, WorkflowRunRecord } from '../types/workflow'
import { NodeVisualBlocks } from './NodeVisuals'

interface InspectorPanelProps {
  run: WorkflowRunRecord | null
  selectedNodeId: string | null
  onSelectNode: (nodeId: string) => void
}

const PIPELINE_ORDER = [
  'dataset',
  'retrieval',
  'planner',
  'vision_dinov2',
  'vision_clip',
  'ts_ttm',
  'ts_chronos',
  'log_bge',
  'fusion',
  'reasoning',
]

export const InspectorPanel: React.FC<InspectorPanelProps> = ({
  run,
  selectedNodeId,
  onSelectNode,
}) => {
  // Default to 'story' so user IMMEDIATELY sees Input -> Retrieval -> FM Embeddings -> Fusion -> Cause in order!
  const [mode, setMode] = useState<'story' | 'node' | 'json'>('story')

  const selectedNode: NodeExecutionRecord | undefined =
    selectedNodeId && run?.nodes ? run.nodes[selectedNodeId] : undefined

  const orderedNodes: NodeExecutionRecord[] = run
    ? PIPELINE_ORDER.map((id) => run.nodes[id]).filter(
        (n): n is NodeExecutionRecord => Boolean(n && n.status !== 'idle')
      )
    : []

  return (
    <aside className="inspector-panel">
      <div className="inspector-header">
        <div>
          <div style={{ fontWeight: 700, fontSize: 14.5 }}>
            단계별 시각화 & 인스펙터
          </div>
          <div style={{ fontSize: 11.5, color: '#94a3b8', marginTop: 2 }}>
            입력 데이터 → FM 임베딩·중간결과 → 융합 → 판단 원인 순서대로 확인
          </div>
        </div>
      </div>

      <div className="inspector-tabs">
        <button
          type="button"
          className={`inspector-tab ${mode === 'story' ? 'active' : ''}`}
          onClick={() => setMode('story')}
        >
          <Layers size={13} style={{ marginRight: 5, verticalAlign: -2 }} />
          전체 흐름 시각화 (순서대로)
        </button>
        <button
          type="button"
          className={`inspector-tab ${mode === 'node' ? 'active' : ''}`}
          onClick={() => setMode('node')}
        >
          <Focus size={13} style={{ marginRight: 5, verticalAlign: -2 }} />
          선택 노드 집중
        </button>
        <button
          type="button"
          className={`inspector-tab ${mode === 'json' ? 'active' : ''}`}
          onClick={() => setMode('json')}
        >
          <Code2 size={13} style={{ marginRight: 5, verticalAlign: -2 }} />
          명령 · JSON
        </button>
      </div>

      <div className="inspector-content">
        {!run && (
          <div className="inspector-card">
            <div style={{ fontSize: 13, color: '#cbd5e1', lineHeight: 1.6 }}>
              상단의 <b>추천 시나리오</b> 중 하나를 클릭하거나 <b>실행</b> 버튼을 누르면
              입력 데이터부터 5개 FM의 2D 임베딩·예측 그래프·판단 원인까지 순서대로 시각화됩니다.
            </div>
          </div>
        )}

        {/* MODE 1: STEP-BY-STEP FULL VISUAL STORY */}
        {run && mode === 'story' && (
          <>
            {orderedNodes.map((n, idx) => (
              <div
                key={n.node_id}
                className={`story-step-card ${selectedNodeId === n.node_id ? 'highlighted' : ''} status-${n.status}`}
                onClick={() => onSelectNode(n.node_id)}
              >
                <div className="story-step-header">
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <span className="step-num">{idx + 1}</span>
                    <span style={{ fontWeight: 700, fontSize: 13 }}>{n.label}</span>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                    <span className={`status-badge ${n.status}`}>{n.status}</span>
                    {n.latency_ms != null && (
                      <span className="node-latency">{n.latency_ms.toFixed(0)} ms</span>
                    )}
                  </div>
                </div>

                {n.reasoning && (
                  <div className="story-reasoning">{n.reasoning}</div>
                )}

                <NodeVisualBlocks node={n} />
              </div>
            ))}
          </>
        )}

        {/* MODE 2: FOCUSED SINGLE NODE */}
        {run && mode === 'node' && selectedNode && (
          <div className="story-step-card highlighted">
            <div className="story-step-header">
              <div style={{ fontWeight: 700, fontSize: 14 }}>{selectedNode.label}</div>
              <span className={`status-badge ${selectedNode.status}`}>{selectedNode.status}</span>
            </div>

            {selectedNode.reasoning && (
              <div className="story-reasoning">{selectedNode.reasoning}</div>
            )}

            <NodeVisualBlocks node={selectedNode} />

            {Object.keys(selectedNode.outputs_summary || {}).length > 0 && (
              <div className="viz-box" style={{ marginTop: 10 }}>
                <div className="viz-title">핵심 수치 요약</div>
                <div className="kv-grid">
                  {Object.entries(selectedNode.outputs_summary)
                    .filter(([, v]) => typeof v !== 'object' || v === null)
                    .slice(0, 8)
                    .map(([k, v]) => (
                      <div className="kv-item" key={k}>
                        <div className="kv-label">{k}</div>
                        <div className="kv-value">{String(v)}</div>
                      </div>
                    ))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* MODE 3: RAW COMMAND & JSON */}
        {run && mode === 'json' && selectedNode && (
          <>
            <div className="inspector-card">
              <div className="inspector-card-title">선택 노드 실행 명령 ({selectedNode.node_id})</div>
              <div className="code-block">{JSON.stringify(selectedNode.command, null, 2)}</div>
            </div>
            <div className="inspector-card">
              <div className="inspector-card-title">입력 요약 (Inputs)</div>
              <div className="code-block">{JSON.stringify(selectedNode.inputs_summary, null, 2)}</div>
            </div>
            <div className="inspector-card">
              <div className="inspector-card-title">출력 전체 (Outputs)</div>
              <div className="code-block">{JSON.stringify(selectedNode.outputs_summary, null, 2)}</div>
            </div>
          </>
        )}
      </div>
    </aside>
  )
}

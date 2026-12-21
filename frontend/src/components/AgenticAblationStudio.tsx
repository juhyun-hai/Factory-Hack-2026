import React, { useEffect, useMemo, useState } from 'react'
import {
  Background,
  Controls,
  Handle,
  MarkerType,
  Position,
  ReactFlow,
  type Edge,
  type Node,
  type NodeProps,
} from '@xyflow/react'
import { Play, RotateCcw, SkipForward, Pause, Sparkles, Scissors, RefreshCw } from 'lucide-react'
import { PlotlyChart } from './PlotlyChart'

interface AgenticAblationStudioProps {
  data: Record<string, any> | null
  onOpenFullBenchmarks: () => void
}

const STAGES = [
  { id: 1, short: '1. 다중 데이터셋 파인튜닝', desc: '4개 제조 데이터셋 × 3모달(RGB·IR·3D) 6개 어댑터 PyTorch 파인튜닝' },
  { id: 2, short: '2. 타겟 정상 캘리브레이션 (Before)', desc: '타겟 정상 데이터만 사용해 초기 6개 모델 융합 및 건별 가중치(%) 산출' },
  { id: 3, short: '3. LLM 자율 LODO Ablation', desc: 'Qwen2.5 LLM 에이전트가 타겟 정상 전용 검증에서 데이터셋을 하나씩 제외하며 검증' },
  { id: 4, short: '4. 방해 데이터셋 쳐내기 (PRUNED)', desc: '부정 전이(도메인 불일치) 데이터셋을 자동 식별하여 가중치 0.0%로 제거' },
  { id: 5, short: '5. 생존 데이터셋 재학습 & 최종 성능', desc: '생존한 데이터셋만으로 통합 어댑터 재학습 → 성능 상승 & 최종 가중치(%) 확정' },
]

const EXPERT_META: Record<string, { title: string; dataset: string; modality: string; color: string }> = {
  mvtec_rgb: { title: 'Vision FM · MVTec AD', dataset: 'MVTec AD (8종)', modality: 'RGB', color: '#38bdf8' },
  visa_rgb: { title: 'Vision FM · VisA', dataset: 'VisA (8종)', modality: 'RGB', color: '#60a5fa' },
  mulsen_src_rgb: { title: 'Vision FM · MulSen RGB', dataset: 'MulSen Source (7종)', modality: 'RGB', color: '#818cf8' },
  mudestreda_spec: { title: 'Vision FM · Mudestreda Spec', dataset: '절삭력 스펙트로그램', modality: 'RGB(불일치)', color: '#f87171' },
  mulsen_src_ir: { title: 'Thermal FM · MulSen IR', dataset: 'MulSen 열화상 (7종)', modality: 'IR 열화상', color: '#fb923c' },
  mulsen_src_3d: { title: '3D Laser FM · MulSen 3D', dataset: 'MulSen 3D .stl (7종)', modality: '3D 레이저', color: '#c084fc' },
}

const AblationFlowNode: React.FC<NodeProps> = ({ data, selected }) => {
  const d = data as Record<string, any>
  const state = (d.state as string) || 'idle'
  const isPruned = state === 'pruned'
  const isActive = state === 'active'
  const isDone = state === 'done'
  const accent = (d.accent as string) || '#38bdf8'

  const borderColor = isPruned
    ? '#ef4444'
    : isActive
      ? '#38bdf8'
      : isDone
        ? accent
        : '#2a3245'

  return (
    <div
      style={{
        width: d.width || 228,
        padding: '10px 12px',
        borderRadius: 10,
        background: isPruned ? 'rgba(69, 10, 10, 0.55)' : isActive ? '#172554' : '#181e2c',
        border: `2px ${isPruned ? 'dashed' : 'solid'} ${selected ? '#fbbf24' : borderColor}`,
        boxShadow: isActive ? '0 0 18px rgba(56, 189, 248, 0.35)' : isPruned ? '0 0 12px rgba(239,68,68,0.25)' : '0 4px 12px rgba(0,0,0,0.35)',
        opacity: state === 'idle' ? 0.55 : isPruned ? 0.72 : 1,
        transition: 'all 0.25s ease',
        color: '#eef2ff',
        cursor: 'pointer',
      }}
    >
      <Handle type="target" position={Position.Left} style={{ background: borderColor, width: 7, height: 7 }} />
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
        <span
          style={{
            fontSize: 10,
            fontWeight: 700,
            padding: '1px 6px',
            borderRadius: 99,
            background: isPruned ? '#7f1d1d' : `${accent}24`,
            color: isPruned ? '#fecaca' : accent,
            border: `1px solid ${isPruned ? '#ef4444' : accent}55`,
          }}
        >
          {d.badge}
        </span>
        {d.weightText && (
          <span
            style={{
              fontSize: 11.5,
              fontWeight: 800,
              color: isPruned ? '#f87171' : '#34d399',
              textDecoration: isPruned ? 'line-through' : 'none',
            }}
          >
            {d.weightText}
          </span>
        )}
      </div>

      <div
        style={{
          fontSize: 12.5,
          fontWeight: 700,
          lineHeight: 1.25,
          textDecoration: isPruned ? 'line-through' : 'none',
          color: isPruned ? '#fca5a5' : '#f8fafc',
        }}
      >
        {d.title}
      </div>

      {d.subtitle && (
        <div style={{ fontSize: 10.5, color: '#94a3b8', marginTop: 3, lineHeight: 1.3 }}>
          {d.subtitle}
        </div>
      )}

      {d.metricLine && (
        <div
          style={{
            marginTop: 6,
            paddingTop: 5,
            borderTop: '1px solid #2a3245',
            fontSize: 11,
            fontWeight: 600,
            color: d.metricColor || '#e2e8f0',
          }}
        >
          {d.metricLine}
        </div>
      )}
      <Handle type="source" position={Position.Right} style={{ background: borderColor, width: 7, height: 7 }} />
    </div>
  )
}

const nodeTypes = { ablationNode: AblationFlowNode }

export const AgenticAblationStudio: React.FC<AgenticAblationStudioProps> = ({
  data,
  onOpenFullBenchmarks,
}) => {
  const targets = useMemo(() => (data?.per_target ? Object.keys(data.per_target) : []), [data])
  const [selectedTarget, setSelectedTarget] = useState<string>('solar_panel')
  const [stage, setStage] = useState<number>(5)
  const [isPlaying, setIsPlaying] = useState<boolean>(false)
  const [selectedSampleIdx, setSelectedSampleIdx] = useState<number>(0)
  const [selectedNodeId, setSelectedNodeId] = useState<string>('llm_ablation')

  const targetKey = targets.includes(selectedTarget) ? selectedTarget : targets[0] || ''
  const targetData = targetKey ? data?.per_target?.[targetKey] : null

  useEffect(() => {
    setSelectedSampleIdx(0)
  }, [targetKey])

  useEffect(() => {
    if (!isPlaying) return
    const timer = window.setInterval(() => {
      setStage((prev) => {
        if (prev >= 5) {
          setIsPlaying(false)
          return 5
        }
        return prev + 1
      })
    }, 1250)
    return () => window.clearInterval(timer)
  }, [isPlaying])

  const handlePlay = () => {
    setStage(1)
    setIsPlaying(true)
  }

  const prunedList: string[] = targetData?.llm_pruning_decision?.prune_experts || []
  const isPostPrune = stage >= 4
  const isPostRetrain = stage >= 5

  // Build dynamic React Flow nodes & edges reflecting the live stage (1..5)
  const { nodes, edges } = useMemo<{ nodes: Node[]; edges: Edge[] }>(() => {
    if (!targetData) return { nodes: [], edges: [] }

    const expertOrder = [
      'mvtec_rgb',
      'visa_rgb',
      'mulsen_src_rgb',
      'mudestreda_spec',
      'mulsen_src_ir',
      'mulsen_src_3d',
    ]

    const beforeWeights = targetData.before_weight_pct || {}
    const finalWeights = targetData.final_weight_pct || {}
    const soloAuroc = targetData.solo_test_auroc || {}
    const ftLogs = data?.adapter_training_logs || {}

    const builtNodes: Node[] = [
      {
        id: 'target_input',
        type: 'ablationNode',
        position: { x: 20, y: 235 },
        data: {
          width: 215,
          badge: '타겟 공정 (라벨 0개)',
          title: `신규 공정: ${targetKey}`,
          subtitle: `정상 데이터 ${targetData.n_train_normal}장만 제공\n테스트 ${targetData.n_test}건 (RGB + IR + 3D)`,
          metricLine: '타겟 불량 라벨: 0개 (Normal-Only)',
          metricColor: '#2dd4bf',
          accent: '#14b8a6',
          state: stage >= 2 ? 'done' : 'active',
        },
      },
    ]

    expertOrder.forEach((eid, idx) => {
      const meta = EXPERT_META[eid]
      const pruned = prunedList.includes(eid)
      const wVal = isPostRetrain
        ? Number(finalWeights[eid] ?? 0)
        : stage >= 2
          ? pruned && isPostPrune
            ? 0
            : Number(beforeWeights[eid] ?? 16.7)
          : null

      const ft = ftLogs[eid]
      const solo = Number(soloAuroc[eid] ?? 0) * 100
      const nodeState =
        pruned && isPostPrune
          ? 'pruned'
          : stage === 1
            ? 'active'
            : stage >= 2
              ? 'done'
              : 'idle'

      builtNodes.push({
        id: eid,
        type: 'ablationNode',
        position: { x: 295, y: 12 + idx * 102 },
        data: {
          width: 248,
          badge: pruned && isPostPrune ? '✕ PRUNED (제거됨)' : meta.modality,
          title: meta.title,
          subtitle: ft
            ? `${meta.dataset} · FT Loss ${ft.init_loss.toFixed(2)}→${ft.final_loss.toFixed(2)}`
            : meta.dataset,
          weightText: wVal !== null ? `${wVal.toFixed(1)}%` : undefined,
          metricLine:
            pruned && isPostPrune
              ? `단독 ${solo.toFixed(1)}% → 도메인 불일치 제거`
              : `단독 AUROC ${solo.toFixed(1)}%`,
          metricColor: pruned && isPostPrune ? '#f87171' : '#cbd5e1',
          accent: meta.color,
          state: nodeState,
        },
      })
    })

    // Column 3: LLM Autonomous Ablation Agent + Retraining Node
    builtNodes.push({
      id: 'llm_ablation',
      type: 'ablationNode',
      position: { x: 615, y: 110 },
      data: {
        width: 255,
        badge: 'Qwen2.5-1.5B LLM Agent',
        title: '자율 LODO Ablation & 쳐내기',
        subtitle:
          stage >= 3
            ? `정상 전용 검증에서 데이터셋별 기여도 계산\n제거 결정: ${prunedList.join(', ') || '없음'}`
            : '대기 중 (초기 융합 후 자동 실행)',
        metricLine:
          stage >= 4
            ? `✕ ${prunedList.join(', ')} → 0.0% 쳐내기 완료`
            : stage === 3
              ? 'Leave-One-Dataset-Out 검증 중...'
              : 'Autonomous Self-Ablation',
        metricColor: stage >= 4 ? '#fbbf24' : '#38bdf8',
        accent: '#f59e0b',
        state: stage === 3 || stage === 4 ? 'active' : stage > 4 ? 'done' : 'idle',
      },
    })

    const rtLog = targetData.retrain_log
    builtNodes.push({
      id: 'retrain_node',
      type: 'ablationNode',
      position: { x: 615, y: 345 },
      data: {
        width: 255,
        badge: 'GPU 재학습 (Surviving Only)',
        title: '생존 데이터셋 통합 재학습',
        subtitle:
          stage >= 5 && rtLog
            ? `제거된 데이터 제외 · ${rtLog.epochs}ep 재학습\nLoss ${rtLog.init_loss.toFixed(2)} → ${rtLog.final_loss.toFixed(2)}`
            : '쳐내기 완료 후 생존 데이터셋으로 재학습',
        weightText: isPostRetrain ? `${Number(finalWeights.retrained_multi_rgb ?? 0).toFixed(1)}%` : undefined,
        metricLine:
          stage >= 5
            ? `통합 어댑터 재학습 완료 (가중치 ${Number(finalWeights.retrained_multi_rgb ?? 0).toFixed(1)}%)`
            : '대기 중',
        metricColor: '#34d399',
        accent: '#10b981',
        state: stage === 5 ? 'active' : 'idle',
      },
    })

    // Column 4: Final Per-Sample Weighted Fusion & Performance Jump
    const bef = Number(targetData.before_ablation_test_auroc) * 100
    const aft = Number(targetData.after_retrain_test_auroc) * 100
    const gain = Number(targetData.test_auroc_gain_pp)

    builtNodes.push({
      id: 'final_fusion',
      type: 'ablationNode',
      position: { x: 935, y: 215 },
      data: {
        width: 250,
        badge: isPostRetrain ? '최종 완료 (After)' : '초기 융합 (Before)',
        title: '건별 가중치(%) 융합 & 판정',
        subtitle: isPostRetrain
          ? `Before (All 6): ${bef.toFixed(2)}%\nAfter (재학습): ${aft.toFixed(2)}%`
          : stage >= 2
            ? `초기 All-6 Test AUROC: ${bef.toFixed(2)}%\n(부정 전이 데이터 포함 상태)`
            : '실행 대기 중',
        metricLine: isPostRetrain
          ? `성능 변화: ${gain >= 0 ? '+' : ''}${gain.toFixed(2)}%p (${aft.toFixed(2)}%)`
          : stage >= 2
            ? `현재: ${bef.toFixed(2)}%`
            : '—',
        metricColor: isPostRetrain ? (gain >= 0 ? '#34d399' : '#fbbf24') : '#f59e0b',
        accent: isPostRetrain ? '#10b981' : '#f59e0b',
        state: stage === 2 || stage === 5 ? 'active' : stage > 2 ? 'done' : 'idle',
      },
    })

    const builtEdges: Edge[] = []
    expertOrder.forEach((eid) => {
      const pruned = prunedList.includes(eid)
      const edgePruned = pruned && isPostPrune

      builtEdges.push({
        id: `in->${eid}`,
        source: 'target_input',
        target: eid,
        animated: stage === 2 && !edgePruned,
        style: {
          stroke: edgePruned ? '#7f1d1d' : stage >= 2 ? '#475569' : '#2a3245',
          strokeDasharray: edgePruned ? '5 5' : undefined,
          strokeWidth: edgePruned ? 1.2 : 1.8,
        },
        markerEnd: { type: MarkerType.ArrowClosed, color: edgePruned ? '#7f1d1d' : '#475569' },
      })

      builtEdges.push({
        id: `${eid}->llm`,
        source: eid,
        target: 'llm_ablation',
        animated: stage === 3,
        style: {
          stroke: edgePruned ? '#ef4444' : stage >= 3 ? '#f59e0b' : '#2a3245',
          strokeDasharray: edgePruned ? '4 4' : undefined,
          strokeWidth: edgePruned ? 1.5 : 1.8,
        },
        label: edgePruned ? '✕ 0%' : undefined,
        labelStyle: { fill: '#f87171', fontSize: 10, fontWeight: 700 },
        labelBgStyle: { fill: '#450a0a', fillOpacity: 0.9 },
      })

      if (!edgePruned) {
        builtEdges.push({
          id: `${eid}->retrain`,
          source: eid,
          target: 'retrain_node',
          animated: stage === 5,
          style: {
            stroke: stage >= 5 ? '#10b981' : '#1e293b',
            strokeWidth: stage >= 5 ? 2 : 1,
          },
        })
      }
    })

    builtEdges.push({
      id: 'llm->retrain',
      source: 'llm_ablation',
      target: 'retrain_node',
      animated: stage === 4 || stage === 5,
      label: stage >= 4 ? `생존 ${6 - prunedList.length}개만 재학습` : undefined,
      labelStyle: { fill: '#34d399', fontSize: 10, fontWeight: 700 },
      labelBgStyle: { fill: '#064e3b', fillOpacity: 0.9 },
      style: { stroke: stage >= 4 ? '#10b981' : '#334155', strokeWidth: 2.2 },
      markerEnd: { type: MarkerType.ArrowClosed, color: stage >= 4 ? '#10b981' : '#334155' },
    })

    builtEdges.push({
      id: 'llm->final',
      source: 'llm_ablation',
      target: 'final_fusion',
      animated: stage === 4,
      label: stage >= 4 ? '건별 가중치(%)' : undefined,
      labelStyle: { fill: '#fbbf24', fontSize: 10, fontWeight: 700 },
      labelBgStyle: { fill: '#1e293b', fillOpacity: 0.9 },
      style: { stroke: stage >= 3 ? '#f59e0b' : '#334155', strokeWidth: 2 },
      markerEnd: { type: MarkerType.ArrowClosed, color: stage >= 3 ? '#f59e0b' : '#334155' },
    })

    builtEdges.push({
      id: 'retrain->final',
      source: 'retrain_node',
      target: 'final_fusion',
      animated: stage === 5,
      label: stage >= 5 ? `AUROC ${aft.toFixed(1)}%` : undefined,
      labelStyle: { fill: '#34d399', fontSize: 10, fontWeight: 700 },
      labelBgStyle: { fill: '#064e3b', fillOpacity: 0.9 },
      style: { stroke: stage >= 5 ? '#10b981' : '#334155', strokeWidth: 2.4 },
      markerEnd: { type: MarkerType.ArrowClosed, color: stage >= 5 ? '#10b981' : '#334155' },
    })

    return { nodes: builtNodes, edges: builtEdges }
  }, [data, targetData, targetKey, stage, isPostPrune, isPostRetrain, prunedList])

  if (!data || !targetData) {
    return (
      <div style={{ flex: 1, display: 'flex', alignItems: 'center', justifyContent: 'center', color: '#94a3b8' }}>
        다중 데이터셋 자율 Ablation 결과를 불러오는 중...
      </div>
    )
  }

  // Active weight chart data changes live between Before (stage < 4) and After (stage >= 5)
  const displayWeights: [string, number][] = Object.entries(
    isPostRetrain ? targetData.final_weight_pct : targetData.before_weight_pct
  ).map(([k, v]) => [k, Number(v)])

  const perSampleList: Record<string, number>[] = targetData.per_sample_weights_pct_preview || []
  const curSampleW = perSampleList[selectedSampleIdx] || {}

  return (
    <div style={{ display: 'flex', flexDirection: 'column', flex: 1, minHeight: 0 }}>
      {/* Dedicated Agentic Ablation Control Bar */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 10,
          padding: '8px 16px',
          background: '#131824',
          borderBottom: '1px solid #2a3245',
          flexWrap: 'wrap',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <span style={{ fontSize: 12, fontWeight: 700, color: '#38bdf8' }}>타겟 공정 (정상만 존재):</span>
          <select
            value={targetKey}
            onChange={(e) => setSelectedTarget(e.target.value)}
            style={{
              background: '#0f172a',
              color: '#f8fafc',
              border: '1px solid #3b4661',
              borderRadius: 7,
              padding: '5px 10px',
              fontSize: 12.5,
              fontWeight: 600,
            }}
          >
            {targets.map((t) => {
              const td = data.per_target[t]
              const g = Number(td.test_auroc_gain_pp)
              return (
                <option key={t} value={t}>
                  {t} ({(td.before_ablation_test_auroc * 100).toFixed(1)}% → {(td.after_retrain_test_auroc * 100).toFixed(1)}%, {g >= 0 ? '+' : ''}
                  {g.toFixed(1)}%p)
                </option>
              )
            })}
          </select>

          <button
            type="button"
            className="btn btn-primary"
            onClick={() => (isPlaying ? setIsPlaying(false) : handlePlay())}
            style={{ display: 'flex', alignItems: 'center', gap: 5, padding: '5px 11px', fontSize: 12 }}
          >
            {isPlaying ? <Pause size={13} /> : <Play size={13} />}
            {isPlaying ? '일시정지' : '자율 시연 재생'}
          </button>
          <button
            type="button"
            className="btn"
            onClick={() => {
              setIsPlaying(false)
              setStage((s) => (s >= 5 ? 1 : s + 1))
            }}
            style={{ display: 'flex', alignItems: 'center', gap: 4, padding: '5px 10px', fontSize: 12 }}
          >
            <SkipForward size={13} /> 다음 단계
          </button>
          <button
            type="button"
            className="btn"
            onClick={() => {
              setIsPlaying(false)
              setStage(1)
            }}
            style={{ display: 'flex', alignItems: 'center', gap: 4, padding: '5px 9px', fontSize: 12 }}
          >
            <RotateCcw size={13} />
          </button>
        </div>

        {/* 5-Stage Progress Stepper */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 4, flexWrap: 'wrap' }}>
          {STAGES.map((st) => (
            <button
              key={st.id}
              type="button"
              onClick={() => {
                setIsPlaying(false)
                setStage(st.id)
              }}
              style={{
                padding: '4px 8px',
                borderRadius: 6,
                fontSize: 11,
                fontWeight: stage === st.id ? 700 : 500,
                cursor: 'pointer',
                border: `1px solid ${stage === st.id ? '#38bdf8' : stage > st.id ? '#10b98155' : '#2a3245'}`,
                background: stage === st.id ? '#172554' : stage > st.id ? '#064e3b55' : '#181e2c',
                color: stage === st.id ? '#7dd3fc' : stage > st.id ? '#6ee7b7' : '#94a3b8',
              }}
            >
              {st.short}
            </button>
          ))}
          <button
            type="button"
            className="btn"
            onClick={onOpenFullBenchmarks}
            style={{ padding: '4px 9px', fontSize: 11, marginLeft: 4 }}
          >
            전체 8개 공정 요약표
          </button>
        </div>
      </div>

      {/* Main Split: Left Live React Flow Canvas + Right Live Inspector */}
      <div style={{ display: 'flex', flex: 1, minHeight: 0 }}>
        {/* Canvas */}
        <div style={{ flex: 1, position: 'relative', minWidth: 0 }}>
          <div
            style={{
              position: 'absolute',
              top: 10,
              left: 14,
              zIndex: 10,
              background: 'rgba(15, 23, 42, 0.9)',
              border: '1px solid #334155',
              borderRadius: 8,
              padding: '6px 12px',
              fontSize: 12,
              color: '#e2e8f0',
              backdropFilter: 'blur(6px)',
            }}
          >
            <strong style={{ color: '#38bdf8' }}>Step {stage}/5 · </strong>
            {STAGES[stage - 1].desc}
          </div>

          <ReactFlow
            nodes={nodes}
            edges={edges}
            nodeTypes={nodeTypes}
            onNodeClick={(_, n) => setSelectedNodeId(n.id)}
            fitView
            fitViewOptions={{ padding: 0.14 }}
            proOptions={{ hideAttribution: true }}
          >
            <Background color="#1e293b" gap={20} />
            <Controls />
          </ReactFlow>
        </div>

        {/* Right Live Inspector Panel */}
        <aside
          style={{
            width: 445,
            background: '#141925',
            borderLeft: '1px solid #2a3245',
            overflowY: 'auto',
            padding: 14,
            display: 'flex',
            flexDirection: 'column',
            gap: 10,
          }}
        >
          {/* KPI Comparison Cards */}
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 7 }}>
            <div className="inspector-card" style={{ marginBottom: 0, padding: '8px 10px' }}>
              <div style={{ fontSize: 10, color: '#94a3b8' }}>Before (All 6)</div>
              <div style={{ fontSize: 18, fontWeight: 800, color: '#f59e0b' }}>
                {(targetData.before_ablation_test_auroc * 100).toFixed(1)}%
              </div>
              <div style={{ fontSize: 10, color: '#94a3b8' }}>
                8개 평균 {(data.mean_before_ablation_auroc * 100).toFixed(1)}%
              </div>
            </div>
            <div className="inspector-card" style={{ marginBottom: 0, padding: '8px 10px' }}>
              <div style={{ fontSize: 10, color: '#94a3b8' }}>After (재학습)</div>
              <div style={{ fontSize: 18, fontWeight: 800, color: '#10b981' }}>
                {(targetData.after_retrain_test_auroc * 100).toFixed(1)}%
              </div>
              <div style={{ fontSize: 10, color: '#34d399', fontWeight: 600 }}>
                8개 평균 {(data.mean_after_retrain_auroc * 100).toFixed(1)}%
              </div>
            </div>
            <div className="inspector-card" style={{ marginBottom: 0, padding: '8px 10px' }}>
              <div style={{ fontSize: 10, color: '#94a3b8' }}>Ablation 이득</div>
              <div
                style={{
                  fontSize: 18,
                  fontWeight: 800,
                  color: targetData.test_auroc_gain_pp >= 0 ? '#34d399' : '#fbbf24',
                }}
              >
                {targetData.test_auroc_gain_pp >= 0 ? '+' : ''}
                {targetData.test_auroc_gain_pp.toFixed(1)}%p
              </div>
              <div style={{ fontSize: 10, color: '#38bdf8' }}>
                평균 +{data.mean_gain_pp.toFixed(2)}%p
              </div>
            </div>
          </div>

          {/* Criterion 1: Live Multi-Dataset Weight Distribution (%) */}
          <div className="inspector-card" style={{ marginBottom: 0 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontWeight: 700, fontSize: 12.5, marginBottom: 4 }}>
              <Sparkles size={14} color="#38bdf8" />
              기준 1 · {isPostRetrain ? '최종 데이터셋/모달 가중치 분포 (%)' : '초기 6개 데이터셋 가중치 분포 (%)'}
            </div>
            <PlotlyChart
              data={[
                {
                  type: 'bar',
                  orientation: 'h',
                  y: displayWeights.map(([k, v]) => (v === 0 ? `${k} [PRUNED]` : k)),
                  x: displayWeights.map(([, v]) => v),
                  text: displayWeights.map(([, v]) => (v === 0 ? '0.0% (Pruned)' : `${v.toFixed(1)}%`)),
                  textposition: 'outside',
                  marker: {
                    color: displayWeights.map(([k, v]) =>
                      v === 0
                        ? '#ef4444'
                        : k.includes('retrained')
                          ? '#10b981'
                          : k.includes('ir')
                            ? '#fb923c'
                            : k.includes('3d')
                              ? '#c084fc'
                              : '#38bdf8'
                    ),
                  },
                },
              ]}
              layout={{
                height: 200,
                margin: { l: 132, r: 44, t: 6, b: 26 },
                paper_bgcolor: 'transparent',
                plot_bgcolor: 'transparent',
                font: { color: '#e2e8f0', size: 10 },
                xaxis: { range: [0, 29], gridcolor: '#1e293b', ticksuffix: '%' },
                yaxis: { autorange: 'reversed' },
              }}
            />
          </div>

          {/* Criterion 2: Autonomous LLM LODO Ablation Table */}
          <div className="inspector-card" style={{ marginBottom: 0 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontWeight: 700, fontSize: 12.5, marginBottom: 6 }}>
              <Scissors size={14} color="#f59e0b" />
              기준 2 · LLM 자율 LODO Ablation & 쳐내기 판단
            </div>
            <div
              style={{
                background: '#0f172a',
                border: '1px solid #1e293b',
                borderRadius: 6,
                padding: '6px 8px',
                fontSize: 11,
                color: '#cbd5e1',
                marginBottom: 8,
              }}
            >
              <div>
                <strong>제거(PRUNED):</strong>{' '}
                <span style={{ color: '#f87171', fontWeight: 700 }}>{prunedList.join(', ')}</span>
              </div>
              <div style={{ marginTop: 2, color: '#94a3b8' }}>
                {targetData.llm_pruning_decision?.retrain_plan}
              </div>
            </div>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 10.5 }}>
              <thead>
                <tr style={{ borderBottom: '1px solid #334155', color: '#94a3b8', textAlign: 'left' }}>
                  <th style={{ padding: '3px 4px' }}>데이터셋 모델</th>
                  <th style={{ padding: '3px 4px' }}>정렬도</th>
                  <th style={{ padding: '3px 4px' }}>제거 ΔVal</th>
                  <th style={{ padding: '3px 4px' }}>최종%</th>
                  <th style={{ padding: '3px 4px' }}>판정</th>
                </tr>
              </thead>
              <tbody>
                {(targetData.ablation_report?.ablation_table || []).map((r: any) => {
                  const isP = prunedList.includes(r.dropped_expert)
                  return (
                    <tr
                      key={r.dropped_expert}
                      style={{
                        borderBottom: '1px solid #1e293b',
                        background: selectedNodeId === r.dropped_expert ? '#1e293b' : 'transparent',
                      }}
                    >
                      <td style={{ padding: '3px 4px', fontWeight: 600 }}>{r.dropped_expert}</td>
                      <td style={{ padding: '3px 4px', color: r.domain_alignment < 0.55 ? '#f87171' : '#e2e8f0' }}>
                        {Number(r.domain_alignment).toFixed(2)}
                      </td>
                      <td style={{ padding: '3px 4px', color: r.delta_when_removed > 0 ? '#f87171' : '#34d399' }}>
                        {r.delta_when_removed >= 0 ? '+' : ''}
                        {Number(r.delta_when_removed).toFixed(3)}
                      </td>
                      <td style={{ padding: '3px 4px', fontWeight: 700 }}>
                        {Number(targetData.final_weight_pct?.[r.dropped_expert] ?? 0).toFixed(1)}%
                      </td>
                      <td style={{ padding: '3px 4px' }}>
                        <span
                          style={{
                            padding: '1px 5px',
                            borderRadius: 4,
                            fontSize: 9.5,
                            fontWeight: 700,
                            background: isP ? '#7f1d1d' : '#064e3b',
                            color: isP ? '#fecaca' : '#a7f3d0',
                          }}
                        >
                          {isP ? 'PRUNED' : 'KEEP'}
                        </span>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>

          {/* Per-Sample Dynamic Weights (%) & Qwen2.5 Interpretation */}
          <div className="inspector-card" style={{ marginBottom: 0 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontWeight: 700, fontSize: 12.5 }}>
                <RefreshCw size={13} color="#34d399" />
                건별(Per-Sample) 모델 가중치(%) & LLM 해석
              </div>
              {perSampleList.length > 0 && (
                <select
                  value={selectedSampleIdx}
                  onChange={(e) => setSelectedSampleIdx(Number(e.target.value))}
                  style={{
                    background: '#0f172a',
                    color: '#e2e8f0',
                    border: '1px solid #334155',
                    borderRadius: 5,
                    padding: '2px 6px',
                    fontSize: 11,
                  }}
                >
                  {perSampleList.map((_, i) => (
                    <option key={i} value={i}>
                      Sample #{i}
                    </option>
                  ))}
                </select>
              )}
            </div>

            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4, marginBottom: 8 }}>
              {Object.entries(curSampleW).map(([k, v]) => (
                <span
                  key={k}
                  style={{
                    fontSize: 10.5,
                    padding: '2px 7px',
                    borderRadius: 5,
                    background: Number(v) === 0 ? '#450a0a' : '#0f172a',
                    border: `1px solid ${Number(v) === 0 ? '#ef4444' : '#334155'}`,
                    color: Number(v) === 0 ? '#fca5a5' : '#7dd3fc',
                    fontWeight: 600,
                  }}
                >
                  {k}: {Number(v).toFixed(1)}%
                </span>
              ))}
            </div>

            {(targetData.llm_sample_interpretations || []).map((si: any) => (
              <div
                key={si.sample_idx}
                style={{
                  background: '#0f172a',
                  border: '1px solid #1e293b',
                  borderRadius: 6,
                  padding: '7px 8px',
                  marginBottom: 6,
                  fontSize: 11,
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 3 }}>
                  <strong>
                    Sample #{si.sample_idx} ·{' '}
                    <span style={{ color: si.verdict === 'ANOMALY' ? '#f87171' : '#34d399' }}>{si.verdict}</span>
                  </strong>
                  <span style={{ color: '#94a3b8', fontSize: 10 }}>
                    GT: {si.ground_truth_label} · Score {si.fused_score}
                  </span>
                </div>
                <div style={{ color: '#cbd5e1', lineHeight: 1.35 }}>
                  {Array.isArray(si.interpretation) ? si.interpretation.join(' ') : si.interpretation}
                </div>
              </div>
            ))}
          </div>
        </aside>
      </div>
    </div>
  )
}

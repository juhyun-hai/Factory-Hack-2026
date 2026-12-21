import React, { useCallback, useEffect, useRef, useState } from 'react'
import { api, connectRunWebSocket } from './api/client'
import { AgenticAblationStudio } from './components/AgenticAblationStudio'
import { HistoryDrawer } from './components/HistoryDrawer'
import { InspectorPanel } from './components/InspectorPanel'
import { Toolbar } from './components/Toolbar'
import { WorkflowCanvas } from './components/WorkflowCanvas'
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
} from './types/workflow'

export const App: React.FC = () => {
  const [studioMode, setStudioMode] = useState<'agentic_ablation' | 'legacy_5fm'>('agentic_ablation')
  const [datasets, setDatasets] = useState<DatasetInfo[]>([])
  const [presets, setPresets] = useState<PresetScenario[]>([])
  const [activePresetId, setActivePresetId] = useState<string | null>(null)
  const [tasks, setTasks] = useState<TaskSpec[]>([])
  const [samples, setSamples] = useState<SampleItem[]>([])

  const [selectedDatasetId, setSelectedDatasetId] = useState<string>('mudestreda')
  const [selectedSampleId, setSelectedSampleId] = useState<string>('')
  const [selectedTask, setSelectedTask] = useState<TaskType>('root_cause_analysis')
  const [selectedPolicy, setSelectedPolicy] = useState<ExecutionPolicy>('agent_adaptive')
  const [stepMode, setStepMode] = useState<boolean>(false)
  const [useLlm, setUseLlm] = useState<boolean>(false)

  const [currentRun, setCurrentRun] = useState<WorkflowRunRecord | null>(null)
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>('reasoning')
  const [historyOpen, setHistoryOpen] = useState<boolean>(false)
  const [runHistory, setRunHistory] = useState<RunSummary[]>([])
  const [benchmark, setBenchmark] = useState<BenchmarkSummary | null>(null)
  const [revisionReport, setRevisionReport] = useState<Record<string, any> | null>(null)
  const [iclrReport, setIclrReport] = useState<Record<string, any> | null>(null)
  const [confReport, setConfReport] = useState<Record<string, any> | null>(null)
  const [largeScaleReport, setLargeScaleReport] = useState<Record<string, any> | null>(null)
  const [isReplaying, setIsReplaying] = useState<boolean>(false)
  const [errorBanner, setErrorBanner] = useState<string | null>(null)

  const wsRef = useRef<WebSocket | null>(null)
  const didAutoDemo = useRef<boolean>(false)

  const refreshHistory = useCallback(async () => {
    try {
      setRunHistory(await api.listRuns())
    } catch {
      // ignore
    }
  }, [])

  const launchRun = useCallback(
    async (params: {
      dataset_id: string
      sample_id: string
      task_type: TaskType
      policy: ExecutionPolicy
      step_mode: boolean
      use_llm_reasoning: boolean
    }) => {
      setErrorBanner(null)
      wsRef.current?.close()
      try {
        const { run_id, run } = await api.startRun(params)
        setCurrentRun(run)
        const ws = connectRunWebSocket(
          run_id,
          (msg) => {
            if (msg.type === 'state_snapshot' && msg.run) {
              setCurrentRun(msg.run)
              if (msg.active_node_id) {
                setSelectedNodeId(msg.active_node_id)
              }
              if (msg.run.status === 'completed' || msg.run.status === 'error') {
                refreshHistory()
              }
            }
          },
          () => refreshHistory()
        )
        wsRef.current = ws
      } catch (e) {
        setErrorBanner(String(e))
      }
    },
    [refreshHistory]
  )

  useEffect(() => {
    Promise.all([
      api.getDatasets(),
      api.getPresets(),
      api.getTasks(),
      api.getBenchmark(),
      api.getRevisionBenchmark().catch(() => null),
      api.getIclrBenchmark().catch(() => null),
      api.getConferenceBenchmark().catch(() => null),
      api.getLargeScaleBenchmark().catch(() => null),
    ])
      .then(([dsList, presetList, taskList, bench, rev, iclr, conf, largeScale]) => {
        setDatasets(dsList)
        setPresets(presetList)
        setTasks(taskList)
        setBenchmark(bench)
        setRevisionReport(rev)
        setIclrReport(iclr)
        setConfReport(conf)
        setLargeScaleReport(largeScale)

        // Immediately run Scenario #1 (Mudestreda False-Alarm Multimodal Escalation Rescue) on first load!
        if (!didAutoDemo.current && presetList.length > 0) {
          didAutoDemo.current = true
          const p0 = presetList[0]
          setActivePresetId(p0.id)
          setSelectedDatasetId(p0.dataset_id)
          setSelectedSampleId(p0.sample_id)
          setSelectedTask(p0.task_type)
          setSelectedPolicy(p0.policy)
          setUseLlm(p0.use_llm_reasoning)
          launchRun({
            dataset_id: p0.dataset_id,
            sample_id: p0.sample_id,
            task_type: p0.task_type,
            policy: p0.policy,
            step_mode: false,
            use_llm_reasoning: p0.use_llm_reasoning,
          })
        }
      })
      .catch((e) => setErrorBanner(String(e)))

    refreshHistory()
    return () => {
      wsRef.current?.close()
    }
  }, [launchRun, refreshHistory])

  useEffect(() => {
    api
      .getSamples(selectedDatasetId, 'test')
      .then((res) => {
        setSamples(res.samples)
        if (res.samples.length > 0) {
          const exists = res.samples.some((s) => s.sample_id === selectedSampleId)
          if (!exists) setSelectedSampleId(res.samples[0].sample_id)
        }
      })
      .catch((e) => setErrorBanner(String(e)))
  }, [selectedDatasetId])

  const handleSelectPreset = (p: PresetScenario) => {
    setActivePresetId(p.id)
    setSelectedDatasetId(p.dataset_id)
    setSelectedSampleId(p.sample_id)
    setSelectedTask(p.task_type)
    setSelectedPolicy(p.policy)
    setUseLlm(p.use_llm_reasoning)
    launchRun({
      dataset_id: p.dataset_id,
      sample_id: p.sample_id,
      task_type: p.task_type,
      policy: p.policy,
      step_mode: stepMode,
      use_llm_reasoning: p.use_llm_reasoning,
    })
  }

  const handleRun = () => {
    if (!selectedSampleId) return
    setActivePresetId(null)
    launchRun({
      dataset_id: selectedDatasetId,
      sample_id: selectedSampleId,
      task_type: selectedTask,
      policy: selectedPolicy,
      step_mode: stepMode,
      use_llm_reasoning: useLlm,
    })
  }

  const handleControl = async (action: 'step' | 'pause' | 'resume') => {
    if (!currentRun) return
    try {
      await api.controlRun(currentRun.run_id, action)
    } catch (e) {
      setErrorBanner(String(e))
    }
  }

  const handleLoadRun = async (runId: string) => {
    wsRef.current?.close()
    try {
      const run = await api.getRun(runId)
      setCurrentRun(run)
      setSelectedNodeId('reasoning')
    } catch (e) {
      setErrorBanner(String(e))
    }
  }

  const handleReplay = async () => {
    if (!currentRun || currentRun.events.length === 0) return
    setIsReplaying(true)
    const fullRun = currentRun

    const resetNodes: typeof fullRun.nodes = {}
    for (const [k, v] of Object.entries(fullRun.nodes)) {
      resetNodes[k] = { ...v, status: 'idle', latency_ms: null }
    }
    const resetEdges: typeof fullRun.edges = {}
    for (const [k, v] of Object.entries(fullRun.edges)) {
      resetEdges[k] = { ...v, status: 'idle' }
    }

    let snap: WorkflowRunRecord = {
      ...fullRun,
      status: 'running',
      fms_called: [],
      nodes: resetNodes,
      edges: resetEdges,
    }
    setCurrentRun(snap)

    for (const ev of fullRun.events) {
      await new Promise((r) => setTimeout(r, 320))
      const nextNodes = { ...snap.nodes }
      const nextEdges = { ...snap.edges }
      const nextFms = [...snap.fms_called]

      if (ev.node_id && fullRun.nodes[ev.node_id]) {
        if (ev.event_type === 'node_started') {
          nextNodes[ev.node_id] = { ...nextNodes[ev.node_id], status: 'running' }
          setSelectedNodeId(ev.node_id)
        } else if (ev.event_type === 'node_completed') {
          nextNodes[ev.node_id] = { ...fullRun.nodes[ev.node_id], status: 'completed' }
          if (
            ['vision_dinov2', 'vision_clip', 'ts_ttm', 'ts_chronos', 'log_bge'].includes(ev.node_id)
          ) {
            if (!nextFms.includes(ev.node_id)) nextFms.push(ev.node_id)
          }
        } else if (ev.event_type === 'node_skipped') {
          nextNodes[ev.node_id] = { ...fullRun.nodes[ev.node_id], status: 'skipped' }
        }
      }
      if (ev.edge_id && nextEdges[ev.edge_id]) {
        const edgeStatus =
          ev.event_type === 'edge_activated'
            ? 'active'
            : ev.event_type === 'edge_completed'
              ? 'completed'
              : ev.event_type === 'edge_skipped'
                ? 'skipped'
                : nextEdges[ev.edge_id].status
        nextEdges[ev.edge_id] = { ...fullRun.edges[ev.edge_id], status: edgeStatus as any }
      }

      snap = { ...snap, fms_called: nextFms, nodes: nextNodes, edges: nextEdges }
      setCurrentRun(snap)
    }

    setCurrentRun(fullRun)
    setSelectedNodeId('reasoning')
    setIsReplaying(false)
  }

  return (
    <div className="studio-shell">
      {/* Top Workspace Mode Switcher */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          padding: '6px 16px',
          background: '#0b0e16',
          borderBottom: '1px solid #2a3245',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <span style={{ fontWeight: 800, fontSize: 13.5, color: '#f8fafc', letterSpacing: '-0.02em' }}>
            Factory Hack 2026 · Multi-Modal Agentic AD Studio
          </span>
          <div style={{ display: 'flex', gap: 4, marginLeft: 10 }}>
            <button
              type="button"
              onClick={() => setStudioMode('agentic_ablation')}
              style={{
                padding: '5px 12px',
                borderRadius: 7,
                fontSize: 12,
                fontWeight: 700,
                cursor: 'pointer',
                border: `1px solid ${studioMode === 'agentic_ablation' ? '#38bdf8' : '#2a3245'}`,
                background: studioMode === 'agentic_ablation' ? '#172554' : '#161a23',
                color: studioMode === 'agentic_ablation' ? '#7dd3fc' : '#94a3b8',
              }}
            >
              ① 다중 데이터셋 파인튜닝 · LLM 자율 Ablation & 재학습 (핵심)
            </button>
            <button
              type="button"
              onClick={() => setStudioMode('legacy_5fm')}
              style={{
                padding: '5px 12px',
                borderRadius: 7,
                fontSize: 12,
                fontWeight: 600,
                cursor: 'pointer',
                border: `1px solid ${studioMode === 'legacy_5fm' ? '#a855f7' : '#2a3245'}`,
                background: studioMode === 'legacy_5fm' ? '#2e1065' : '#161a23',
                color: studioMode === 'legacy_5fm' ? '#e9d5ff' : '#94a3b8',
              }}
            >
              ② 기존 5-FM 실시간 워크플로우 (Mudestreda · AI4I · MVTec)
            </button>
          </div>
        </div>
        <button
          type="button"
          className="btn"
          style={{ padding: '4px 10px', fontSize: 11.5 }}
          onClick={() => {
            refreshHistory()
            setHistoryOpen(true)
          }}
        >
          전체 벤치마크 대시보드
        </button>
      </div>

      {studioMode === 'agentic_ablation' ? (
        <AgenticAblationStudio
          data={largeScaleReport?.agentic_ablation || null}
          onOpenFullBenchmarks={() => {
            refreshHistory()
            setHistoryOpen(true)
          }}
        />
      ) : (
        <>
          <Toolbar
            datasets={datasets}
            presets={presets}
            activePresetId={activePresetId}
            tasks={tasks}
            samples={samples}
            selectedDatasetId={selectedDatasetId}
            selectedSampleId={selectedSampleId}
            selectedTask={selectedTask}
            selectedPolicy={selectedPolicy}
            stepMode={stepMode}
            useLlm={useLlm}
            runStatus={currentRun?.status || 'idle'}
            isReplaying={isReplaying}
            canReplay={Boolean(currentRun && currentRun.events && currentRun.events.length > 0)}
            onSelectPreset={handleSelectPreset}
            onChangeDataset={setSelectedDatasetId}
            onChangeSample={setSelectedSampleId}
            onChangeTask={setSelectedTask}
            onChangePolicy={setSelectedPolicy}
            onToggleStepMode={() => setStepMode((s) => !s)}
            onToggleLlm={() => setUseLlm((v) => !v)}
            onRun={handleRun}
            onStep={() => handleControl('step')}
            onPause={() => handleControl('pause')}
            onResume={() => handleControl('resume')}
            onReplay={handleReplay}
            onOpenHistory={() => {
              refreshHistory()
              setHistoryOpen(true)
            }}
          />

          {errorBanner && (
            <div
              style={{
                background: '#450a0a',
                color: '#fecaca',
                padding: '6px 16px',
                fontSize: 12,
                borderBottom: '1px solid #991b1b',
                display: 'flex',
                justifyContent: 'space-between',
              }}
            >
              <span>{errorBanner}</span>
              <button
                type="button"
                onClick={() => setErrorBanner(null)}
                style={{ background: 'none', border: 'none', color: '#fecaca', cursor: 'pointer' }}
              >
                닫기
              </button>
            </div>
          )}

          <main className="studio-body">
            <WorkflowCanvas
              run={currentRun}
              selectedNodeId={selectedNodeId}
              onSelectNode={setSelectedNodeId}
            />
            <InspectorPanel
              run={currentRun}
              selectedNodeId={selectedNodeId}
              onSelectNode={setSelectedNodeId}
            />
          </main>
        </>
      )}

      <HistoryDrawer
        open={historyOpen}
        runs={runHistory}
        benchmark={benchmark}
        revisionReport={revisionReport}
        iclrReport={iclrReport}
        confReport={confReport}
        largeScaleReport={largeScaleReport}
        onClose={() => setHistoryOpen(false)}
        onLoadRun={handleLoadRun}
      />
    </div>
  )
}

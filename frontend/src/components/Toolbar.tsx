import React from 'react'
import {
  History,
  Pause,
  Play,
  RotateCcw,
  Sparkles,
  StepForward,
  Zap,
} from 'lucide-react'
import type {
  DatasetInfo,
  ExecutionPolicy,
  PresetScenario,
  SampleItem,
  TaskSpec,
  TaskType,
} from '../types/workflow'

interface ToolbarProps {
  datasets: DatasetInfo[]
  presets: PresetScenario[]
  activePresetId: string | null
  tasks: TaskSpec[]
  samples: SampleItem[]
  selectedDatasetId: string
  selectedSampleId: string
  selectedTask: TaskType
  selectedPolicy: ExecutionPolicy
  stepMode: boolean
  useLlm: boolean
  runStatus: string
  isReplaying: boolean
  canReplay: boolean
  onSelectPreset: (preset: PresetScenario) => void
  onChangeDataset: (datasetId: string) => void
  onChangeSample: (sampleId: string) => void
  onChangeTask: (task: TaskType) => void
  onChangePolicy: (policy: ExecutionPolicy) => void
  onToggleStepMode: () => void
  onToggleLlm: () => void
  onRun: () => void
  onStep: () => void
  onPause: () => void
  onResume: () => void
  onReplay: () => void
  onOpenHistory: () => void
}

const TASK_KR: Record<string, string> = {
  tool_wear_screening: '적응형 고속 스크리닝 (필요 시 에스컬레이션)',
  tool_wear_detection: '정밀 멀티모달 이상/결함 탐지',
  root_cause_analysis: '멀티모달 원인 분석 (전체 FM 동원)',
  sensor_drift_monitoring: '센서 시계열 드리프트 감시 (시계열 FM 전용)',
  visual_flank_inspection: '광학 비전 표면 검사 (Vision FM 전용)',
  countermeasure_recommendation: '원인 진단 + 현장 대책 추천',
}

export const Toolbar: React.FC<ToolbarProps> = ({
  datasets,
  presets,
  activePresetId,
  tasks,
  samples,
  selectedDatasetId,
  selectedSampleId,
  selectedTask,
  selectedPolicy,
  stepMode,
  useLlm,
  runStatus,
  isReplaying,
  canReplay,
  onSelectPreset,
  onChangeDataset,
  onChangeSample,
  onChangeTask,
  onChangePolicy,
  onToggleStepMode,
  onToggleLlm,
  onRun,
  onStep,
  onPause,
  onResume,
  onReplay,
  onOpenHistory,
}) => {
  const isActive = runStatus === 'running' || runStatus === 'waiting_step' || runStatus === 'paused'

  return (
    <div className="toolbar-wrapper">
      <header className="studio-toolbar">
        <div className="toolbar-brand">
          <div className="brand-logo">MA</div>
          <div>
            <div className="brand-title">제조 AI Multi-Agent Workflow Studio</div>
            <div className="brand-sub">3개 실제 제조 데이터셋 · 5개 전문 FM 풀 · LangGraph 동적 오케스트레이션</div>
          </div>
        </div>

        <div className="toolbar-controls">
          <div className="control-group">
            <span className="control-label">데이터셋</span>
            <select
              className="studio-select"
              value={selectedDatasetId}
              onChange={(e) => onChangeDataset(e.target.value)}
              disabled={isActive}
            >
              {datasets.map((d) => (
                <option key={d.dataset_id} value={d.dataset_id}>
                  {d.title}
                </option>
              ))}
            </select>
          </div>

          <div className="control-group">
            <span className="control-label">샘플</span>
            <select
              className="studio-select"
              value={selectedSampleId}
              onChange={(e) => onChangeSample(e.target.value)}
              disabled={isActive || samples.length === 0}
            >
              {samples.map((s) => (
                <option key={s.sample_id} value={s.sample_id}>
                  {s.sample_id} [{s.label_kr || s.label}]
                </option>
              ))}
            </select>
          </div>

          <div className="control-group">
            <span className="control-label">작업</span>
            <select
              className="studio-select"
              value={selectedTask}
              onChange={(e) => onChangeTask(e.target.value as TaskType)}
              disabled={isActive}
            >
              {tasks.map((t) => (
                <option key={t.task_type} value={t.task_type}>
                  {TASK_KR[t.task_type] || t.title}
                </option>
              ))}
            </select>
          </div>

          <div className="control-group">
            <span className="control-label">전략</span>
            <select
              className="studio-select"
              value={selectedPolicy}
              onChange={(e) => onChangePolicy(e.target.value as ExecutionPolicy)}
              disabled={isActive}
            >
              <option value="agent_adaptive">Agent 동적 선택 (Exp D)</option>
              <option value="fixed_fusion">전체 FM 고정 융합 (Base C)</option>
              <option value="vision_only">Vision FM 단독 (Base A)</option>
              <option value="ts_only">Time-Series FM 단독 (Base B)</option>
            </select>
          </div>

          <button
            type="button"
            className={`toggle-chip ${stepMode ? 'on' : ''}`}
            onClick={onToggleStepMode}
            disabled={isActive}
          >
            <StepForward size={13} />
            Step 제어: {stepMode ? 'ON' : 'OFF'}
          </button>

          <button
            type="button"
            className={`toggle-chip ${useLlm ? 'on' : ''}`}
            onClick={onToggleLlm}
            disabled={isActive}
          >
            <Sparkles size={13} />
            Qwen LLM: {useLlm ? 'ON' : 'OFF'}
          </button>
        </div>

        <div className="toolbar-actions">
          <button
            type="button"
            className="btn btn-primary"
            onClick={onRun}
            disabled={isActive || isReplaying || !selectedSampleId}
          >
            <Play size={13} />
            {stepMode ? 'Step 실행' : '실행'}
          </button>

          <button
            type="button"
            className="btn btn-step"
            onClick={onStep}
            disabled={runStatus !== 'waiting_step' && runStatus !== 'paused'}
          >
            <StepForward size={13} />
            다음 단계
          </button>

          {runStatus === 'running' ? (
            <button type="button" className="btn" onClick={onPause}>
              <Pause size={13} />
              일시정지
            </button>
          ) : (
            <button
              type="button"
              className="btn btn-active"
              onClick={onResume}
              disabled={runStatus !== 'paused' && runStatus !== 'waiting_step'}
            >
              <Play size={13} />
              계속
            </button>
          )}

          <button
            type="button"
            className="btn"
            onClick={onReplay}
            disabled={!canReplay || isActive || isReplaying}
          >
            <RotateCcw size={13} />
            리플레이
          </button>

          <button type="button" className="btn" onClick={onOpenHistory}>
            <History size={13} />
            이력 · 벤치마크
          </button>
        </div>
      </header>

      {/* Guided One-Click Multi-Dataset / Multi-FM Scenario Bar */}
      {presets.length > 0 && (
        <div className="preset-bar">
          <span className="preset-bar-label">
            <Zap size={13} /> 추천 시나리오 (클릭 즉시 실행):
          </span>
          {presets.map((p) => (
            <button
              key={p.id}
              type="button"
              className={`preset-chip ${activePresetId === p.id ? 'active' : ''}`}
              onClick={() => onSelectPreset(p)}
              disabled={isActive || isReplaying}
              title={p.description}
            >
              <span className="preset-chip-title">{p.title}</span>
              <span className="preset-chip-badge">{p.badge}</span>
            </button>
          ))}
        </div>
      )}
    </div>
  )
}

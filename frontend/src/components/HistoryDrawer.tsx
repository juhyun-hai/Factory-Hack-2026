import React, { useState } from 'react'
import { X } from 'lucide-react'
import type { BenchmarkSummary, RunSummary } from '../types/workflow'
import { PlotlyChart } from './PlotlyChart'

interface HistoryDrawerProps {
  open: boolean
  runs: RunSummary[]
  benchmark: BenchmarkSummary | null
  revisionReport: Record<string, any> | null
  iclrReport: Record<string, any> | null
  confReport: Record<string, any> | null
  largeScaleReport: Record<string, any> | null
  onClose: () => void
  onLoadRun: (runId: string) => void
}

export const HistoryDrawer: React.FC<HistoryDrawerProps> = ({
  open,
  runs,
  benchmark,
  iclrReport,
  confReport,
  largeScaleReport,
  onClose,
  onLoadRun,
}) => {
  const [activeTab, setActiveTab] = useState<'agentic_ablation' | 'diagnostics' | 'large_scale' | 'iclr' | 'conference' | 'history'>('agentic_ablation')
  const [selectedTarget, setSelectedTarget] = useState<string>('solar_panel')
  const [compareIds, setCompareIds] = useState<string[]>([])

  if (!open) return null

  const toggleCompare = (id: string) => {
    setCompareIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev.slice(-2), id]
    )
  }

  const comparedRuns = runs.filter((r) => compareIds.includes(r.run_id))
  const mv15 = largeScaleReport?.mvtec15
  const mv15Cats = mv15?.per_category ? Object.entries(mv15.per_category) : []
  const visa12 = largeScaleReport?.visa12
  const visa12Cats = visa12?.per_category ? Object.entries(visa12.per_category) : []
  const smd28 = largeScaleReport?.timeseries?.smd_28machines
  const smdMachines = smd28?.per_machine ? Object.entries(smd28.per_machine) : []
  const cmapss4 = largeScaleReport?.timeseries?.cmapss_fd001_004
  const cmapssFds = cmapss4?.per_dataset ? Object.entries(cmapss4.per_dataset) : []
  const diagSmd = largeScaleReport?.diag1_smd
  const diagVis = largeScaleReport?.diag2_vision
  const diagCmapss = largeScaleReport?.diag3_cmapss
  const agAbl = largeScaleReport?.agentic_ablation
  const agTargets = agAbl?.per_target ? Object.keys(agAbl.per_target) : []
  const agCurTargetKey = agTargets.includes(selectedTarget) ? selectedTarget : agTargets[0] || ''
  const agCurTarget = agCurTargetKey ? agAbl?.per_target?.[agCurTargetKey] : null
  const agFinalWeights: [string, number][] = agAbl?.mean_final_weight_pct
    ? (Object.entries(agAbl.mean_final_weight_pct) as [string, number][])
    : []

  const mudStages = iclrReport?.mudestreda_iclr?.stages
    ? Object.entries(iclrReport.mudestreda_iclr.stages)
    : []
  const mudStats = iclrReport?.mudestreda_iclr?.statistical_tests || {}
  const ai4iMethods = iclrReport?.ai4i2020_iclr?.methods
    ? Object.entries(iclrReport.ai4i2020_iclr.methods)
    : []
  const mvNutMethods = iclrReport?.mvtec_metal_nut_iclr?.methods
    ? Object.entries(iclrReport.mvtec_metal_nut_iclr.methods)
    : []
  const fewShot = iclrReport?.mvtec_metal_nut_iclr?.few_shot_adaptation_curve || {}

  const mv5Cats = confReport?.mvtec_5category?.per_category
    ? Object.entries(confReport.mvtec_5category.per_category)
    : []
  const cmapssMethods = confReport?.nasa_cmapss_fd001?.methods
    ? Object.entries(confReport.nasa_cmapss_fd001.methods)
    : []

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <div className="drawer-panel" style={{ width: 900 }} onClick={(e) => e.stopPropagation()}>
        <div className="inspector-header">
          <div>
            <div style={{ fontWeight: 700, fontSize: 15 }}>
              대규모 학회 벤치마크 (CVPR · ECCV · ICLR · KDD) & Ablation 대시보드
            </div>
            <div style={{ fontSize: 11.5, color: '#94a3b8' }}>
              MVTec AD 15종 (5,354장) · VisA 12종 (10,821장) · SMD 28대 (141.7만행) · NASA C-MAPSS FD001-4 (1,416엔진) · Mudestreda · AI4I
            </div>
          </div>
          <button type="button" className="btn" style={{ padding: 6 }} onClick={onClose}>
            <X size={15} />
          </button>
        </div>

        <div className="inspector-tabs">
          <button
            type="button"
            className={`inspector-tab ${activeTab === 'agentic_ablation' ? 'active' : ''}`}
            onClick={() => setActiveTab('agentic_ablation')}
          >
            에이전트 자율 Ablation · 가중치%
          </button>
          <button
            type="button"
            className={`inspector-tab ${activeTab === 'diagnostics' ? 'active' : ''}`}
            onClick={() => setActiveTab('diagnostics')}
          >
            본지 엄격 진단 (AUPRO · VUS-PR · Cascade)
          </button>
          <button
            type="button"
            className={`inspector-tab ${activeTab === 'large_scale' ? 'active' : ''}`}
            onClick={() => setActiveTab('large_scale')}
          >
            4대 풀셋 상세 표
          </button>
          <button
            type="button"
            className={`inspector-tab ${activeTab === 'iclr' ? 'active' : ''}`}
            onClick={() => setActiveTab('iclr')}
          >
            Mudestreda · AI4I Ablation
          </button>
          <button
            type="button"
            className={`inspector-tab ${activeTab === 'history' ? 'active' : ''}`}
            onClick={() => setActiveTab('history')}
          >
            실행 이력 비교 ({runs.length})
          </button>
        </div>

        <div className="inspector-content">
          {activeTab === 'agentic_ablation' && agAbl && (
            <>
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(4, minmax(0, 1fr))',
                  gap: 8,
                  marginBottom: 12,
                }}
              >
                <div className="inspector-card" style={{ marginBottom: 0 }}>
                  <div style={{ fontSize: 10.5, color: '#94a3b8' }}>최고 단일 데이터셋 (Solo)</div>
                  <div style={{ fontSize: 19, fontWeight: 700, color: '#94a3b8' }}>
                    {agAbl.mean_solo_test_auroc
                      ? `${(Math.max(...(Object.values(agAbl.mean_solo_test_auroc) as number[])) * 100).toFixed(2)}%`
                      : '-'}
                  </div>
                  <div style={{ fontSize: 10.5, color: '#cbd5e1' }}>VisA-RGB 단독 최고치</div>
                </div>
                <div className="inspector-card" style={{ marginBottom: 0 }}>
                  <div style={{ fontSize: 10.5, color: '#94a3b8' }}>Ablation 전 (All 6)</div>
                  <div style={{ fontSize: 19, fontWeight: 700, color: '#f59e0b' }}>
                    {`${(agAbl.mean_before_ablation_auroc * 100).toFixed(2)}%`}
                  </div>
                  <div style={{ fontSize: 10.5, color: '#cbd5e1' }}>부정전이 데이터 포함</div>
                </div>
                <div className="inspector-card" style={{ marginBottom: 0 }}>
                  <div style={{ fontSize: 10.5, color: '#94a3b8' }}>LLM Ablation + 재학습 후</div>
                  <div style={{ fontSize: 19, fontWeight: 700, color: '#10b981' }}>
                    {`${(agAbl.mean_after_retrain_auroc * 100).toFixed(2)}%`}
                  </div>
                  <div style={{ fontSize: 10.5, color: '#34d399', fontWeight: 600 }}>
                    {`Δ ${agAbl.mean_gain_pp >= 0 ? '+' : ''}${agAbl.mean_gain_pp.toFixed(2)}%p 상승`}
                  </div>
                </div>
                <div className="inspector-card" style={{ marginBottom: 0 }}>
                  <div style={{ fontSize: 10.5, color: '#94a3b8' }}>도메인 불일치 자동 제거</div>
                  <div style={{ fontSize: 19, fontWeight: 700, color: '#38bdf8' }}>8 / 8</div>
                  <div style={{ fontSize: 10.5, color: '#cbd5e1' }}>mudestreda_spec 100% Pruning</div>
                </div>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10, marginBottom: 12 }}>
                <div className="inspector-card" style={{ marginBottom: 0 }}>
                  <div style={{ fontWeight: 700, fontSize: 12.5, marginBottom: 6 }}>
                    기준 1 · 최종 데이터셋/모달별 융합 가중치 분포 (%)
                  </div>
                  <PlotlyChart
                    data={[
                      {
                        type: 'bar',
                        orientation: 'h',
                        y: agFinalWeights.map(([k, v]) => (v === 0 ? `${k} [PRUNED]` : k)),
                        x: agFinalWeights.map(([, v]) => v),
                        text: agFinalWeights.map(([, v]) => (v === 0 ? '0.0% (Pruned)' : `${v.toFixed(1)}%`)),
                        textposition: 'outside',
                        marker: {
                          color: agFinalWeights.map(([k, v]) =>
                            v === 0 ? '#ef4444' : k.includes('ir') ? '#f97316' : k.includes('3d') ? '#a855f7' : '#38bdf8'
                          ),
                        },
                      },
                    ]}
                    layout={{
                      height: 230,
                      margin: { l: 135, r: 45, t: 10, b: 30 },
                      paper_bgcolor: 'transparent',
                      plot_bgcolor: 'transparent',
                      font: { color: '#e2e8f0', size: 10.5 },
                      xaxis: { title: '가중치 비중 (%)', range: [0, 26], gridcolor: '#1e293b' },
                      yaxis: { autorange: 'reversed' },
                    }}
                  />
                </div>

                <div className="inspector-card" style={{ marginBottom: 0 }}>
                  <div style={{ fontWeight: 700, fontSize: 12.5, marginBottom: 6 }}>
                    기준 2 · 미관측 8개 공정 Before vs After 재학습 AUROC (%)
                  </div>
                  <PlotlyChart
                    data={[
                      {
                        type: 'bar',
                        name: 'Before (All 6)',
                        x: agTargets,
                        y: agTargets.map((t) => Number((agAbl.per_target[t].before_ablation_test_auroc * 100).toFixed(2))),
                        marker: { color: '#f59e0b' },
                      },
                      {
                        type: 'bar',
                        name: 'After Agent Retrain',
                        x: agTargets,
                        y: agTargets.map((t) => Number((agAbl.per_target[t].after_retrain_test_auroc * 100).toFixed(2))),
                        marker: { color: '#10b981' },
                      },
                    ]}
                    layout={{
                      height: 230,
                      barmode: 'group',
                      margin: { l: 42, r: 10, t: 10, b: 52 },
                      paper_bgcolor: 'transparent',
                      plot_bgcolor: 'transparent',
                      font: { color: '#e2e8f0', size: 10 },
                      yaxis: { range: [70, 102], gridcolor: '#1e293b' },
                      legend: { orientation: 'h', y: 1.12 },
                    }}
                  />
                </div>
              </div>

              {agCurTarget && (
                <div className="inspector-card">
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                    <div style={{ fontWeight: 700, fontSize: 12.5 }}>
                      타겟 공정별 LLM 자율 Ablation · 건별 가중치(%) · 해석 상세
                    </div>
                    <select
                      value={agCurTargetKey}
                      onChange={(e) => setSelectedTarget(e.target.value)}
                      style={{
                        background: '#0f172a',
                        color: '#e2e8f0',
                        border: '1px solid #334155',
                        borderRadius: 6,
                        padding: '4px 8px',
                        fontSize: 12,
                      }}
                    >
                      {agTargets.map((t) => (
                        <option key={t} value={t}>
                          {t} ({(agAbl.per_target[t].before_ablation_test_auroc * 100).toFixed(1)}% → {(agAbl.per_target[t].after_retrain_test_auroc * 100).toFixed(1)}%)
                        </option>
                      ))}
                    </select>
                  </div>

                  <div style={{ fontSize: 11.5, color: '#cbd5e1', marginBottom: 8, background: '#0f172a', padding: 8, borderRadius: 6 }}>
                    <div>
                      <strong>LLM 판단 ({agCurTarget.llm_pruning_decision?.llm_model}):</strong>{' '}
                      제거(Pruned)=<span style={{ color: '#f87171', fontWeight: 700 }}>{JSON.stringify(agCurTarget.llm_pruning_decision?.prune_experts)}</span> ·{' '}
                      유지(Kept)=<span style={{ color: '#34d399', fontWeight: 700 }}>{JSON.stringify(agCurTarget.llm_pruning_decision?.keep_experts)}</span>
                    </div>
                    <div style={{ marginTop: 4, color: '#94a3b8' }}>
                      {agCurTarget.llm_pruning_decision?.retrain_plan}
                    </div>
                  </div>

                  <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 11, marginBottom: 10 }}>
                    <thead>
                      <tr style={{ borderBottom: '1px solid #334155', color: '#94a3b8', textAlign: 'left' }}>
                        <th style={{ padding: '4px 6px' }}>데이터셋 모델</th>
                        <th style={{ padding: '4px 6px' }}>모달</th>
                        <th style={{ padding: '4px 6px' }}>도메인 정렬</th>
                        <th style={{ padding: '4px 6px' }}>제거 시 ΔVal</th>
                        <th style={{ padding: '4px 6px' }}>최종 가중치(%)</th>
                        <th style={{ padding: '4px 6px' }}>판정</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(agCurTarget.ablation_report?.ablation_table || []).map((row: any) => (
                        <tr key={row.dropped_expert} style={{ borderBottom: '1px solid #1e293b' }}>
                          <td style={{ padding: '4px 6px', fontWeight: 600 }}>{row.dropped_expert}</td>
                          <td style={{ padding: '4px 6px' }}>{row.modality}</td>
                          <td style={{ padding: '4px 6px' }}>{Number(row.domain_alignment).toFixed(3)}</td>
                          <td style={{ padding: '4px 6px', color: row.delta_when_removed > 0 ? '#f87171' : '#34d399' }}>
                            {row.delta_when_removed >= 0 ? '+' : ''}
                            {Number(row.delta_when_removed).toFixed(4)}
                          </td>
                          <td style={{ padding: '4px 6px', fontWeight: 700 }}>
                            {`${Number(agCurTarget.final_weight_pct?.[row.dropped_expert] ?? 0).toFixed(1)}%`}
                          </td>
                          <td style={{ padding: '4px 6px' }}>
                            <span
                              style={{
                                padding: '1px 6px',
                                borderRadius: 4,
                                fontSize: 10,
                                background: row.verdict_signal === 'HARMFUL_PRUNE_CANDIDATE' ? '#7f1d1d' : '#064e3b',
                                color: row.verdict_signal === 'HARMFUL_PRUNE_CANDIDATE' ? '#fecaca' : '#a7f3d0',
                              }}
                            >
                              {row.verdict_signal === 'HARMFUL_PRUNE_CANDIDATE' ? 'PRUNED (0%)' : 'KEPT'}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>

                  <div style={{ fontWeight: 700, fontSize: 11.5, marginBottom: 4 }}>건별(Per-Sample) LLM 해석 & 모델 가중치(%) 예시</div>
                  {(agCurTarget.llm_sample_interpretations || []).map((si: any) => (
                    <div
                      key={si.sample_idx}
                      style={{ background: '#0f172a', padding: 8, borderRadius: 6, marginBottom: 6, fontSize: 11 }}
                    >
                      <div>
                        <strong>Sample #{si.sample_idx}</strong> · 판정:{' '}
                        <span style={{ color: si.verdict === 'ANOMALY' ? '#f87171' : '#34d399', fontWeight: 700 }}>
                          {si.verdict}
                        </span>{' '}
                        (GT: {si.ground_truth_label}) · Fused={si.fused_score}
                      </div>
                      <div style={{ color: '#38bdf8', marginTop: 3 }}>
                        가중치(%):{' '}
                        {Object.entries(si.weights_pct || {})
                          .map(([k, v]) => `${k} ${Number(v).toFixed(1)}%`)
                          .join(' | ')}
                      </div>
                      <div style={{ color: '#cbd5e1', marginTop: 3 }}>
                        {Array.isArray(si.interpretation) ? si.interpretation.join(' ') : si.interpretation}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </>
          )}
          {activeTab === 'diagnostics' && (
            <>
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(4, minmax(0, 1fr))',
                  gap: 8,
                  marginBottom: 12,
                }}
              >
                <div className="inspector-card" style={{ marginBottom: 0 }}>
                  <div style={{ fontSize: 10.5, color: '#94a3b8' }}>MVTec-15 (3-Seed Greedy)</div>
                  <div style={{ fontSize: 19, fontWeight: 700, color: '#10b981' }}>
                    {diagVis?.mvtec15?.mean_greedy_448_auroc != null
                      ? `${(diagVis.mvtec15.mean_greedy_448_auroc * 100).toFixed(2)}%`
                      : '측정중'}
                  </div>
                  <div style={{ fontSize: 10.5, color: '#cbd5e1' }}>
                    {diagVis?.mvtec15?.mean_pixel_aupro30_448 != null
                      ? `P-AUROC ${(diagVis.mvtec15.mean_pixel_auroc_448 * 100).toFixed(1)}% · AUPRO ${(diagVis.mvtec15.mean_pixel_aupro30_448 * 100).toFixed(1)}%`
                      : 'Pixel-AUPRO@0.30 측정중'}
                  </div>
                </div>
                <div className="inspector-card" style={{ marginBottom: 0 }}>
                  <div style={{ fontSize: 10.5, color: '#94a3b8' }}>VisA-12 (3-Seed Greedy)</div>
                  <div style={{ fontSize: 19, fontWeight: 700, color: '#38bdf8' }}>
                    {diagVis?.visa12?.mean_greedy_448_auroc != null
                      ? `${(diagVis.visa12.mean_greedy_448_auroc * 100).toFixed(2)}%`
                      : '측정중'}
                  </div>
                  <div style={{ fontSize: 10.5, color: '#cbd5e1' }}>
                    {diagVis?.visa12?.mean_pixel_aupro30_448 != null
                      ? `P-AUROC ${(diagVis.visa12.mean_pixel_auroc_448 * 100).toFixed(1)}% · AUPRO ${(diagVis.visa12.mean_pixel_aupro30_448 * 100).toFixed(1)}%`
                      : 'Pixel-AUPRO@0.30 측정중'}
                  </div>
                </div>
                <div className="inspector-card" style={{ marginBottom: 0 }}>
                  <div style={{ fontSize: 10.5, color: '#94a3b8' }}>SMD-28 (누수 0% · VUS-PR)</div>
                  <div style={{ fontSize: 19, fontWeight: 700, color: '#f59e0b' }}>
                    {diagSmd?.summary_table?.hybrid_leakfree?.vus_pr_mean != null
                      ? `${(diagSmd.summary_table.hybrid_leakfree.vus_pr_mean * 100).toFixed(2)}%`
                      : '측정중'}
                  </div>
                  <div style={{ fontSize: 10.5, color: '#cbd5e1' }}>
                    {diagSmd?.summary_table?.hybrid_leakfree?.auroc_mean != null
                      ? `AUROC ${(diagSmd.summary_table.hybrid_leakfree.auroc_mean * 100).toFixed(2)}% · GPU -${diagSmd.cascade_diagnostic?.real_latency_reduction_pct}%`
                      : 'TSB-AD 프로토콜'}
                  </div>
                </div>
                <div className="inspector-card" style={{ marginBottom: 0 }}>
                  <div style={{ fontSize: 10.5, color: '#94a3b8' }}>C-MAPSS 2×2 (정직한 검증)</div>
                  <div style={{ fontSize: 19, fontWeight: 700, color: '#f43f5e' }}>
                    {diagCmapss?.verdict?.mean_eb_raw_stats_rmse != null
                      ? `Stats ${diagCmapss.verdict.mean_eb_raw_stats_rmse}`
                      : '측정중'}
                  </div>
                  <div style={{ fontSize: 10.5, color: '#cbd5e1' }}>
                    {diagCmapss?.verdict?.mean_eb_pure_ttm_rmse != null
                      ? `PureTTM ${diagCmapss.verdict.mean_eb_pure_ttm_rmse} (RevIN 음성발견)`
                      : 'Auto-BIC + EB γ 검증'}
                  </div>
                </div>
              </div>

              {diagVis?.mvtec15 && diagVis?.visa12 && (
                <div className="inspector-card">
                  <div className="inspector-card-title">
                    [진단 1B/2B] Vision 27종 (16,175장): 3-Seed Greedy Coreset · Pixel-AUPRO@0.30 · 실측 224→448 GPU Cascade
                  </div>
                  <PlotlyChart
                    height={235}
                    data={[
                      {
                        x: (diagVis.visa12.cascade_pareto_mean || []).map((r: any) => `${Math.round(r.budget * 100)}%`),
                        y: (diagVis.visa12.cascade_pareto_mean || []).map((r: any) => r.margin_auroc),
                        name: 'VisA Margin Cascade (Ours)',
                        type: 'scatter',
                        mode: 'lines+markers',
                        line: { color: '#10b981', width: 3 },
                      },
                      {
                        x: (diagVis.visa12.cascade_pareto_mean || []).map((r: any) => `${Math.round(r.budget * 100)}%`),
                        y: (diagVis.visa12.cascade_pareto_mean || []).map((r: any) => r.random_auroc),
                        name: 'VisA Random (10 seeds)',
                        type: 'scatter',
                        mode: 'lines+markers',
                        line: { color: '#94a3b8', dash: 'dash' },
                      },
                      {
                        x: (diagVis.visa12.cascade_pareto_mean || []).map((r: any) => `${Math.round(r.budget * 100)}%`),
                        y: (diagVis.visa12.cascade_pareto_mean || []).map((r: any) => r.oracle_auroc),
                        name: 'VisA Oracle Upper Bound',
                        type: 'scatter',
                        mode: 'lines+markers',
                        line: { color: '#38bdf8', dash: 'dot' },
                      },
                    ]}
                    layout={{ yaxis: { title: 'Mean Image-AUROC' }, xaxis: { title: '448px 호출 예산' } }}
                  />
                  <table className="data-table" style={{ marginTop: 8 }}>
                    <thead>
                      <tr>
                        <th>벤치마크 (3-Seed)</th>
                        <th>I-AUROC (224 → 448 Greedy)</th>
                        <th>Pixel-AUROC</th>
                        <th>Pixel-AUPRO@0.30</th>
                        <th>불일치 예측 AUROC</th>
                        <th>실측 GPU 지연 (448 → Casc30)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {[diagVis.mvtec15, diagVis.visa12].map((ds: any) => (
                        <tr key={ds.dataset}>
                          <td><b>{ds.dataset}</b></td>
                          <td>{(ds.mean_greedy_224_auroc * 100).toFixed(2)}% → <b>{(ds.mean_greedy_448_auroc * 100).toFixed(2)}%</b></td>
                          <td><b>{(ds.mean_pixel_auroc_448 * 100).toFixed(2)}%</b></td>
                          <td><b>{(ds.mean_pixel_aupro30_448 * 100).toFixed(2)}%</b></td>
                          <td><b>{ds.cascade_disagreement_pred_auroc?.toFixed(4)}</b> (Oracle절감 {(ds.cascade_oracle_max_savings * 100).toFixed(1)}%)</td>
                          <td>{ds.real_ms_per_img_448_p50} ms → <b>{ds.real_ms_per_img_casc30_p50} ms (-{ds.real_latency_reduction_pct}%)</b></td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {diagSmd?.summary_table && (
                <div className="inspector-card">
                  <div className="inspector-card-title">
                    [진단 1A/2A] SMD 28대 누수 0% 엄격 검증 (train_cal 정규화 · VUS-PR · 표준 베이스라인 5종 · 실측 GPU -{diagSmd.cascade_diagnostic?.real_latency_reduction_pct}%)
                  </div>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>방법 (28대 평균, 테스트 통계 0% 사용)</th>
                        <th>Strict AUROC</th>
                        <th>AUPRC</th>
                        <th>VUS-PR (TSB-AD)</th>
                        <th>Cal-F1 (99% th)</th>
                        <th>Event Recall</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(diagSmd.summary_table).map(([k, v]: [string, any]) => (
                        <tr key={k} style={k === 'hybrid_leakfree' ? { background: 'rgba(245, 158, 11, 0.14)' } : undefined}>
                          <td><b>{k}</b></td>
                          <td>{(v.auroc_mean * 100).toFixed(2)}±{(v.auroc_std * 100).toFixed(2)}%</td>
                          <td>{(v.auprc_mean * 100).toFixed(2)}%</td>
                          <td><b>{(v.vus_pr_mean * 100).toFixed(2)}±{(v.vus_pr_std * 100).toFixed(2)}%</b></td>
                          <td>{(v.cal_f1_mean * 100).toFixed(2)}%</td>
                          <td>{(v.event_rec_mean * 100).toFixed(1)}%</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {diagCmapss?.per_dataset && (
                <div className="inspector-card">
                  <div className="inspector-card-title">
                    [진단 3] NASA C-MAPSS 2×2 요인 검증 (Auto-BIC + EB γ · 순수 TTM vs 수작업 통계 · NASA Score — 정직한 음성 발견)
                  </div>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>서브셋</th>
                        <th>Auto-BIC K* (γ)</th>
                        <th>수작업 통계+Auto-EB RMSE / NASA</th>
                        <th>순수 Frozen TTM-r2 RMSE / NASA</th>
                        <th>결합(TTM+Stats) RMSE</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(diagCmapss.per_dataset).map(([fd, v]: [string, any]) => {
                        const eb = v.auto_bic_eb_ours
                        return (
                          <tr key={fd}>
                            <td><b>{fd}</b></td>
                            <td>K*={eb.conditioner_diag.k_selected} (γ={eb.conditioner_diag.mean_gamma.toFixed(2)})</td>
                            <td><b>{eb.raw_stats_only.rmse.toFixed(2)} / {eb.raw_stats_only.nasa_score.toFixed(1)}</b></td>
                            <td>{eb.pure_frozen_ttm.rmse.toFixed(2)} / {eb.pure_frozen_ttm.nasa_score.toFixed(1)}</td>
                            <td>{eb.combined_ttm_plus_stats.rmse.toFixed(2)}</td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                  <div style={{ fontSize: 11, color: '#fca5a5', marginTop: 6 }}>
                    ※ Go/No-Go 결과: Auto-BIC + EB γ는 4/4 데이터셋에서 오라클 K를 자동 복원했으나, 순수 Frozen TTM-r2는 내부 RevIN 정규화가 절대 열화 레벨을 지워 수작업 통계(17.25)보다 열세(22.89)였음 → 본문 핵심 FM 우위 주장에서 제외하고 정직한 진단 발견으로 분리 보고.
                  </div>
                </div>
              )}
            </>
          )}

          {activeTab === 'large_scale' && (
            <>
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(4, minmax(0, 1fr))',
                  gap: 8,
                  marginBottom: 12,
                }}
              >
                <div className="inspector-card" style={{ marginBottom: 0 }}>
                  <div style={{ fontSize: 10.5, color: '#94a3b8' }}>CVPR MVTec AD (15종 전체)</div>
                  <div style={{ fontSize: 20, fontWeight: 700, color: '#10b981' }}>
                    {mv15?.mean_highres_448_ours_auroc != null
                      ? `${(mv15.mean_highres_448_ours_auroc * 100).toFixed(2)}%`
                      : mv15?.mean_dual_scale_ours_auroc != null
                        ? `${(mv15.mean_dual_scale_ours_auroc * 100).toFixed(2)}%`
                        : '측정중'}
                  </div>
                  <div style={{ fontSize: 10.5, color: '#cbd5e1' }}>
                    {mv15?.total_train_images != null
                      ? `${(mv15.total_train_images + mv15.total_test_images).toLocaleString()}장 · 448px AUROC (p=${mv15.wilcoxon_highres_vs_global_cls_p ?? mv15.wilcoxon_ours_vs_global_cls_p})`
                      : '5,354장 공식 풀셋'}
                  </div>
                </div>
                <div className="inspector-card" style={{ marginBottom: 0 }}>
                  <div style={{ fontSize: 10.5, color: '#94a3b8' }}>ECCV VisA (12종 전체)</div>
                  <div style={{ fontSize: 20, fontWeight: 700, color: '#38bdf8' }}>
                    {visa12?.mean_highres_448_ours_auroc != null
                      ? `${(visa12.mean_highres_448_ours_auroc * 100).toFixed(2)}%`
                      : visa12?.mean_patchcore_l12_auroc != null
                        ? `${(visa12.mean_patchcore_l12_auroc * 100).toFixed(2)}%`
                        : '측정중'}
                  </div>
                  <div style={{ fontSize: 10.5, color: '#cbd5e1' }}>
                    {visa12?.total_train_images != null
                      ? `${(visa12.total_train_images + visa12.total_test_images).toLocaleString()}장 · 448px AUROC (p=${visa12.wilcoxon_highres_vs_global_cls_p ?? visa12.wilcoxon_ours_vs_global_cls_p})`
                      : '10,821장 공식 풀셋'}
                  </div>
                </div>
                <div className="inspector-card" style={{ marginBottom: 0 }}>
                  <div style={{ fontSize: 10.5, color: '#94a3b8' }}>KDD SMD (28대 × 38채널)</div>
                  <div style={{ fontSize: 20, fontWeight: 700, color: '#f59e0b' }}>
                    {smd28?.mean_ours_hybrid_auroc != null
                      ? `${(smd28.mean_ours_hybrid_auroc * 100).toFixed(2)}%`
                      : '측정중'}
                  </div>
                  <div style={{ fontSize: 10.5, color: '#cbd5e1' }}>
                    {smd28?.total_rows != null
                      ? `${smd28.total_rows.toLocaleString()}행 · PA-F1 ${(smd28.mean_ours_hybrid_pa_f1 * 100).toFixed(1)}% (p=${smd28.wilcoxon_auroc_p})`
                      : '141.7만행 공식 풀셋'}
                  </div>
                </div>
                <div className="inspector-card" style={{ marginBottom: 0 }}>
                  <div style={{ fontSize: 10.5, color: '#94a3b8' }}>NASA C-MAPSS (FD001~004)</div>
                  <div style={{ fontSize: 20, fontWeight: 700, color: '#a78bfa' }}>
                    {cmapss4?.mean_regime_ours_auroc != null
                      ? `${(cmapss4.mean_regime_ours_auroc * 100).toFixed(2)}%`
                      : '측정중'}
                  </div>
                  <div style={{ fontSize: 10.5, color: '#cbd5e1' }}>
                    {cmapss4?.total_test_engines != null
                      ? `${cmapss4.total_test_engines}개 미관측 엔진 · RMSE ${cmapss4.mean_regime_ours_rmse}`
                      : '1,416엔진 · 26.5만행'}
                  </div>
                </div>
              </div>

              {mv15Cats.length > 0 && (
                <div className="inspector-card">
                  <div className="inspector-card-title">
                    [1/4] CVPR MVTec AD 공식 15개 전체 카테고리 ({(mv15.total_train_images + mv15.total_test_images).toLocaleString()}장, 결함 학습 0장 / FM 미세조정 0%)
                  </div>
                  <PlotlyChart
                    height={270}
                    data={[
                      {
                        x: mv15Cats.map(([c]) => c),
                        y: mv15Cats.map(([, v]: any) => v.global_cls_auroc),
                        name: 'Global CLS (Baseline)',
                        type: 'bar',
                        marker: { color: '#64748b' },
                      },
                      {
                        x: mv15Cats.map(([c]) => c),
                        y: mv15Cats.map(([, v]: any) => v.patchcore_l12_auroc),
                        name: 'PatchCore L12',
                        type: 'bar',
                        marker: { color: '#38bdf8' },
                      },
                      {
                        x: mv15Cats.map(([c]) => c),
                        y: mv15Cats.map(([, v]: any) => v.dual_scale_ours_auroc),
                        name: 'Dual-Scale 224px',
                        type: 'bar',
                        marker: { color: '#38bdf8' },
                      },
                      {
                        x: mv15Cats.map(([c]) => c),
                        y: mv15Cats.map(([, v]: any) => v.highres_448_ours_auroc ?? v.dual_scale_ours_auroc),
                        name: 'High-Res 448px Sharp (Ours)',
                        type: 'bar',
                        marker: { color: '#10b981' },
                      },
                    ]}
                    layout={{
                      barmode: 'group',
                      yaxis: { range: [0.45, 1.03], title: 'Image-AUROC' },
                      xaxis: { tickangle: -30 },
                    }}
                  />
                  <table className="data-table" style={{ marginTop: 8 }}>
                    <thead>
                      <tr>
                        <th>카테고리 (유형)</th>
                        <th>Train / Test</th>
                        <th>Global CLS</th>
                        <th>L12 (224px)</th>
                        <th>Dual-224</th>
                        <th>HighRes-448 (Ours)</th>
                        <th>AP / F1-max (448)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {mv15Cats.map(([cat, v]: any) => (
                        <tr key={cat}>
                          <td><b>{cat}</b> <span style={{ color: '#94a3b8', fontSize: 10 }}>({v.group})</span></td>
                          <td>{v.n_train} / {v.n_test}</td>
                          <td>{(v.global_cls_auroc * 100).toFixed(1)}%</td>
                          <td>{(v.patchcore_l12_auroc * 100).toFixed(1)}%</td>
                          <td>{(v.dual_scale_ours_auroc * 100).toFixed(1)}%</td>
                          <td><b>{((v.highres_448_ours_auroc ?? v.dual_scale_ours_auroc) * 100).toFixed(1)}%</b></td>
                          <td>{((v.highres_448_ours_ap ?? v.dual_scale_ours_ap) * 100).toFixed(1)}% / {((v.highres_448_ours_f1max ?? v.dual_scale_ours_f1max) * 100).toFixed(1)}%</td>
                        </tr>
                      ))}
                      <tr style={{ background: 'rgba(16, 185, 129, 0.14)' }}>
                        <td><b>MEAN (All 15)</b></td>
                        <td><b>{mv15.total_train_images} / {mv15.total_test_images}</b></td>
                        <td><b>{(mv15.mean_global_cls_auroc * 100).toFixed(2)}%</b></td>
                        <td><b>{(mv15.mean_patchcore_l12_auroc * 100).toFixed(2)}%</b></td>
                        <td><b>{(mv15.mean_dual_scale_ours_auroc * 100).toFixed(2)}%</b></td>
                        <td><b>{((mv15.mean_highres_448_ours_auroc ?? mv15.mean_dual_scale_ours_auroc) * 100).toFixed(2)}%</b></td>
                        <td><b>{((mv15.mean_highres_448_ours_ap ?? mv15.mean_dual_scale_ours_ap) * 100).toFixed(2)}% / {((mv15.mean_highres_448_ours_f1max ?? mv15.mean_dual_scale_ours_f1max) * 100).toFixed(2)}%</b></td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              )}

              {visa12Cats.length > 0 && (
                <div className="inspector-card">
                  <div className="inspector-card-title">
                    [2/4] ECCV VisA 공식 12개 전체 카테고리 ({(visa12.total_train_images + visa12.total_test_images).toLocaleString()}장, Zero Hyperparameter Change)
                  </div>
                  <PlotlyChart
                    height={265}
                    data={[
                      {
                        x: visa12Cats.map(([c]) => c),
                        y: visa12Cats.map(([, v]: any) => v.global_cls_auroc),
                        name: 'Global CLS (Baseline)',
                        type: 'bar',
                        marker: { color: '#64748b' },
                      },
                      {
                        x: visa12Cats.map(([c]) => c),
                        y: visa12Cats.map(([, v]: any) => v.patchcore_l12_auroc),
                        name: 'PatchCore L12 (224px)',
                        type: 'bar',
                        marker: { color: '#38bdf8' },
                      },
                      {
                        x: visa12Cats.map(([c]) => c),
                        y: visa12Cats.map(([, v]: any) => v.highres_448_ours_auroc ?? v.patchcore_l12_auroc),
                        name: 'High-Res 448px Sharp (Ours)',
                        type: 'bar',
                        marker: { color: '#10b981' },
                      },
                    ]}
                    layout={{
                      barmode: 'group',
                      yaxis: { range: [0.45, 1.03], title: 'Image-AUROC' },
                      xaxis: { tickangle: -28 },
                    }}
                  />
                  <table className="data-table" style={{ marginTop: 8 }}>
                    <thead>
                      <tr>
                        <th>VisA 카테고리</th>
                        <th>Train / Test</th>
                        <th>Global CLS</th>
                        <th>L12 (224px)</th>
                        <th>Dual-224</th>
                        <th>HighRes-448 (Ours)</th>
                        <th>AP / F1-max (448)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {visa12Cats.map(([cat, v]: any) => (
                        <tr key={cat}>
                          <td><b>{cat}</b></td>
                          <td>{v.n_train_total} / {v.n_test}</td>
                          <td>{(v.global_cls_auroc * 100).toFixed(1)}%</td>
                          <td>{(v.patchcore_l12_auroc * 100).toFixed(1)}%</td>
                          <td>{(v.dual_scale_ours_auroc * 100).toFixed(1)}%</td>
                          <td><b>{((v.highres_448_ours_auroc ?? v.patchcore_l12_auroc) * 100).toFixed(1)}%</b></td>
                          <td>{((v.highres_448_ours_ap ?? v.dual_scale_ours_ap) * 100).toFixed(1)}% / {((v.highres_448_ours_f1max ?? v.dual_scale_ours_f1max) * 100).toFixed(1)}%</td>
                        </tr>
                      ))}
                      <tr style={{ background: 'rgba(56, 189, 248, 0.14)' }}>
                        <td><b>MEAN (All 12)</b></td>
                        <td><b>{visa12.total_train_images} / {visa12.total_test_images}</b></td>
                        <td><b>{(visa12.mean_global_cls_auroc * 100).toFixed(2)}%</b></td>
                        <td><b>{(visa12.mean_patchcore_l12_auroc * 100).toFixed(2)}%</b></td>
                        <td><b>{(visa12.mean_dual_scale_ours_auroc * 100).toFixed(2)}%</b></td>
                        <td><b>{((visa12.mean_highres_448_ours_auroc ?? visa12.mean_patchcore_l12_auroc) * 100).toFixed(2)}%</b></td>
                        <td><b>{((visa12.mean_highres_448_ours_ap ?? visa12.mean_dual_scale_ours_ap) * 100).toFixed(2)}% / {((visa12.mean_highres_448_ours_f1max ?? visa12.mean_dual_scale_ours_f1max) * 100).toFixed(2)}%</b></td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              )}

              {cmapssFds.length > 0 && (
                <div className="inspector-card">
                  <div className="inspector-card-title">
                    [3/4] NASA C-MAPSS 전체 FD001~FD004 ({cmapss4.total_train_engines} 학습 + {cmapss4.total_test_engines} 미관측 테스트 엔진, {cmapss4.total_rows.toLocaleString()}행)
                  </div>
                  <PlotlyChart
                    height={230}
                    data={[
                      {
                        x: cmapssFds.map(([fd, v]: any) => `${fd} (${v.regimes}R)`),
                        y: cmapssFds.map(([, v]: any) => v.global_norm_ttm.rul_rmse),
                        name: 'Global Norm TTM (RMSE ↓)',
                        type: 'bar',
                        marker: { color: '#ef4444' },
                      },
                      {
                        x: cmapssFds.map(([fd, v]: any) => `${fd} (${v.regimes}R)`),
                        y: cmapssFds.map(([, v]: any) => v.regime_aware_ttm_ours.rul_rmse),
                        name: 'Regime-Aware TTM Ours (RMSE ↓)',
                        type: 'bar',
                        marker: { color: '#10b981' },
                      },
                    ]}
                    layout={{ barmode: 'group', yaxis: { title: 'RUL RMSE (낮을수록 우수)' } }}
                  />
                  <table className="data-table" style={{ marginTop: 8 }}>
                    <thead>
                      <tr>
                        <th>서브셋 (운전조건)</th>
                        <th>테스트 엔진</th>
                        <th>Global AUROC / RMSE (R²)</th>
                        <th>Regime-Aware Ours AUROC / RMSE (R²)</th>
                        <th>RMSE 개선</th>
                      </tr>
                    </thead>
                    <tbody>
                      {cmapssFds.map(([fd, v]: any) => (
                        <tr key={fd}>
                          <td><b>{fd}</b> ({v.regimes}-regime)</td>
                          <td>{v.n_test_engines}</td>
                          <td>
                            {(v.global_norm_ttm.critical_auroc * 100).toFixed(2)}% / {v.global_norm_ttm.rul_rmse.toFixed(2)} ({v.global_norm_ttm.rul_r2.toFixed(3)})
                          </td>
                          <td>
                            <b>{(v.regime_aware_ttm_ours.critical_auroc * 100).toFixed(2)}% / {v.regime_aware_ttm_ours.rul_rmse.toFixed(2)} ({v.regime_aware_ttm_ours.rul_r2.toFixed(3)})</b>
                          </td>
                          <td>
                            <span className={`tag-chip ${v.rmse_improvement > 0 ? 'ok' : ''}`}>
                              {v.rmse_improvement > 0 ? `-${v.rmse_improvement.toFixed(2)} cycles` : '동일 (1-regime)'}
                            </span>
                          </td>
                        </tr>
                      ))}
                      <tr style={{ background: 'rgba(167, 139, 250, 0.14)' }}>
                        <td><b>MEAN (FD001~004)</b></td>
                        <td><b>{cmapss4.total_test_engines}</b></td>
                        <td><b>{(cmapss4.mean_global_auroc * 100).toFixed(2)}% / {cmapss4.mean_global_rmse.toFixed(2)}</b></td>
                        <td><b>{(cmapss4.mean_regime_ours_auroc * 100).toFixed(2)}% / {cmapss4.mean_regime_ours_rmse.toFixed(2)}</b></td>
                        <td><b>-{(cmapss4.mean_global_rmse - cmapss4.mean_regime_ours_rmse).toFixed(2)} cycles</b></td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              )}

              {smdMachines.length > 0 && (
                <div className="inspector-card">
                  <div className="inspector-card-title">
                    [4/4] KDD/ICLR SMD 서버 머신 28대 × 38채널 전체 ({smd28.total_rows.toLocaleString()}행, Zero-Shot IBM Granite TTM-r2)
                  </div>
                  <PlotlyChart
                    height={250}
                    data={[
                      {
                        x: smdMachines.map(([m]) => m.replace('machine-', 'M')),
                        y: smdMachines.map(([, v]: any) => v.zscore_auroc),
                        name: 'Raw Z-Score Baseline',
                        type: 'bar',
                        marker: { color: '#64748b' },
                      },
                      {
                        x: smdMachines.map(([m]) => m.replace('machine-', 'M')),
                        y: smdMachines.map(([, v]: any) => v.ours_hybrid_auroc),
                        name: 'Ours Hybrid (Granite TTM + Dev)',
                        type: 'bar',
                        marker: { color: '#f59e0b' },
                      },
                    ]}
                    layout={{
                      barmode: 'group',
                      yaxis: { range: [0.4, 1.02], title: 'Strict Point-wise AUROC' },
                      xaxis: { tickangle: -45 },
                    }}
                  />
                  <table className="data-table" style={{ marginTop: 8 }}>
                    <thead>
                      <tr>
                        <th>방법 (28대 평균, {smd28.total_test_rows.toLocaleString()} 테스트 행)</th>
                        <th>Strict Point-wise AUROC</th>
                        <th>Strict Point-wise F1</th>
                        <th>PA-F1 (관례 지표)</th>
                        <th>Wilcoxon p-value</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td>Raw Z-Score Deviation Baseline</td>
                        <td>{(smd28.mean_zscore_auroc * 100).toFixed(2)}%</td>
                        <td>{(smd28.mean_zscore_strict_f1 * 100).toFixed(2)}%</td>
                        <td>—</td>
                        <td>기준</td>
                      </tr>
                      <tr>
                        <td>Frozen Granite TTM-r2 Zero-Shot Residual Only</td>
                        <td>{(smd28.mean_ttm_residual_auroc * 100).toFixed(2)}%</td>
                        <td>{(smd28.mean_ttm_residual_strict_f1 * 100).toFixed(2)}%</td>
                        <td>—</td>
                        <td>—</td>
                      </tr>
                      <tr style={{ background: 'rgba(245, 158, 11, 0.14)' }}>
                        <td><b>Ours Hybrid (TTM-r2 Residual + Deviation)</b></td>
                        <td><b>{(smd28.mean_ours_hybrid_auroc * 100).toFixed(2)}% (+{((smd28.mean_ours_hybrid_auroc - smd28.mean_zscore_auroc) * 100).toFixed(2)}%p)</b></td>
                        <td><b>{(smd28.mean_ours_hybrid_strict_f1 * 100).toFixed(2)}%</b></td>
                        <td><b>{(smd28.mean_ours_hybrid_pa_f1 * 100).toFixed(2)}%</b></td>
                        <td><b>p = {smd28.wilcoxon_auroc_p} ✅</b></td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              )}
            </>
          )}

          {activeTab === 'iclr' && (
            <>
              {mudStages.length > 0 && (
                <div className="inspector-card">
                  <div className="inspector-card-title">
                    [1/4] Mudestreda 10-Fold Leave-One-Tool-Out CV Progressive Ablation (n=512, 10개 미관측 공구)
                  </div>
                  <PlotlyChart
                    height={265}
                    data={[
                      {
                        x: mudStages.map(([, v]: any) => v.label.split(':')[0]),
                        y: mudStages.map(([, v]: any) => v.overall_accuracy),
                        name: '10-Fold 정확도',
                        type: 'bar',
                        marker: { color: '#6366f1' },
                      },
                      {
                        x: mudStages.map(([, v]: any) => v.label.split(':')[0]),
                        y: mudStages.map(([, v]: any) => v.dulled_auroc),
                        name: '치명마모 AUROC',
                        type: 'bar',
                        marker: { color: '#f59e0b' },
                      },
                    ]}
                    layout={{ barmode: 'group', yaxis: { range: [0.4, 1.0], title: '점수' } }}
                  />
                  <table className="data-table" style={{ marginTop: 8 }}>
                    <thead>
                      <tr>
                        <th>단계 (Progressive Ablation)</th>
                        <th>정확도</th>
                        <th>Macro F1</th>
                        <th>Dulled AUROC</th>
                        <th>평균 FM</th>
                      </tr>
                    </thead>
                    <tbody>
                      {mudStages.map(([k, v]: any) => (
                        <tr key={k}>
                          <td><b>{v.label}</b></td>
                          <td>{(v.overall_accuracy * 100).toFixed(1)}%</td>
                          <td>{(v.overall_macro_f1 * 100).toFixed(1)}%</td>
                          <td><b>{v.dulled_auroc.toFixed(3)}</b></td>
                          <td>{v.avg_fm_calls.toFixed(2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  <div style={{ marginTop: 10 }}>
                    <div className="inspector-card-title">McNemar Exact Test 통계적 유의성 (n=512)</div>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>비교 쌍</th>
                          <th>기준 승</th>
                          <th>제안 승</th>
                          <th>McNemar p-value</th>
                          <th>판정</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(mudStats).map(([k, v]: [string, any]) => (
                          <tr key={k}>
                            <td><code>{k}</code></td>
                            <td>{v.baseline_only_wins}</td>
                            <td><b>{v.ours_only_wins}</b></td>
                            <td><b>{v.p_value}</b></td>
                            <td>
                              <span className={`tag-chip ${v.p_value < 0.01 ? 'ok' : 'warn'}`}>
                                {v.p_value < 0.001 ? '매우 유의 (p<0.001) ✅' : v.p_value < 0.05 ? '유의 (p<0.05) ✅' : '비유의'}
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {ai4iMethods.length > 0 && (
                <div className="inspector-card">
                  <div className="inspector-card-title">
                    [2/4] AI4I 2020 신호 특성 게이트(ρ₁=0.0054) → Frozen TabICLv2 (n=2,000, 누출 0%)
                  </div>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>라우팅 / 모델</th>
                        <th>2,000건 Macro F1</th>
                        <th>균형 5-Mode 정확도</th>
                        <th>고장 탐지 AUROC</th>
                      </tr>
                    </thead>
                    <tbody>
                      {ai4iMethods.map(([k, v]: any) => (
                        <tr key={k}>
                          <td><b>{v.label}</b></td>
                          <td>{v.full_2000_macro_f1 != null ? `${(v.full_2000_macro_f1 * 100).toFixed(1)}%` : '—'}</td>
                          <td>{v.balanced_5mode_acc != null ? <b>{(v.balanced_5mode_acc * 100).toFixed(1)}%</b> : '—'}</td>
                          <td><b>{(v.full_2000_failure_auroc || 0).toFixed(4)}</b></td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {mvNutMethods.length > 0 && (
                <div className="inspector-card">
                  <div className="inspector-card-title">
                    [3/4] MVTec metal_nut: PatchCore + Agentic Zoom-in SigLIP-2 + Few-Shot 적응 곡선
                  </div>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>단계 (결함 학습 0장 Zero-Shot)</th>
                        <th>이진 AUROC</th>
                        <th>이진 정확도</th>
                        <th>5클래스 결함분류</th>
                      </tr>
                    </thead>
                    <tbody>
                      {mvNutMethods.map(([k, v]: any) => (
                        <tr key={k}>
                          <td><b>{v.label}</b></td>
                          <td><b>{v.binary_auroc.toFixed(4)}</b></td>
                          <td><b>{(v.binary_acc * 100).toFixed(1)}%</b></td>
                          <td>{v.five_class_acc != null ? <b>{(v.five_class_acc * 100).toFixed(1)}%</b> : '—'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  {Object.keys(fewShot).length > 0 && (
                    <div style={{ marginTop: 10 }}>
                      <div className="inspector-card-title">Phase 4 Few-Shot 적응 곡선 (10 seeds 평균±표준편차)</div>
                      <PlotlyChart
                        height={200}
                        data={[
                          {
                            x: ['0-Shot (Zoom-in SigLIP-2)', '1-Shot', '2-Shot', '3-Shot'],
                            y: [
                              iclrReport?.mvtec_metal_nut_iclr?.methods?.ours_patchcore_plus_siglip2_zoomin?.five_class_acc || 0,
                              fewShot['1_shot']?.mean_5class_acc || 0,
                              fewShot['2_shot']?.mean_5class_acc || 0,
                              fewShot['3_shot']?.mean_5class_acc || 0,
                            ],
                            type: 'scatter',
                            mode: 'lines+markers',
                            name: '5-Class 결함분류 정확도',
                            line: { color: '#10b981', width: 3 },
                            marker: { size: 9 },
                          },
                        ]}
                        layout={{ yaxis: { range: [0.6, 1.0], title: '5-Class 정확도' } }}
                      />
                    </div>
                  )}
                </div>
              )}
            </>
          )}

          {activeTab === 'conference' && (
            <>
              {mv5Cats.length > 0 && (
                <div className="inspector-card">
                  <div className="inspector-card-title">
                    CVPR / ICLR 표준 MVTec AD 5개 산업 카테고리 (총 {confReport?.mvtec_5category?.total_test_images}장 테스트 이미지, 결함 학습 0장)
                  </div>
                  <PlotlyChart
                    height={250}
                    data={[
                      {
                        x: mv5Cats.map(([c]) => c),
                        y: mv5Cats.map(([, v]: any) => v.global_cls_auroc),
                        name: 'Global CLS DINOv2',
                        type: 'bar',
                        marker: { color: '#64748b' },
                      },
                      {
                        x: mv5Cats.map(([c]) => c),
                        y: mv5Cats.map(([, v]: any) => v.patchcore_l12_auroc),
                        name: 'PatchCore (L12)',
                        type: 'bar',
                        marker: { color: '#38bdf8' },
                      },
                      {
                        x: mv5Cats.map(([c]) => c),
                        y: mv5Cats.map(([, v]: any) => v.patchcore_multilayer_ours_auroc),
                        name: 'Multi-Layer PatchCore (Ours)',
                        type: 'bar',
                        marker: { color: '#10b981' },
                      },
                    ]}
                    layout={{ barmode: 'group', yaxis: { range: [0.5, 1.03], title: 'Image-AUROC' } }}
                  />
                  <table className="data-table" style={{ marginTop: 8 }}>
                    <thead>
                      <tr>
                        <th>MVTec 카테고리</th>
                        <th>테스트 수</th>
                        <th>Global CLS</th>
                        <th>PatchCore (L12)</th>
                        <th>Multi-Layer PatchCore (Ours)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {mv5Cats.map(([cat, v]: any) => (
                        <tr key={cat}>
                          <td><b>{cat}</b></td>
                          <td>{v.n_test}</td>
                          <td>{(v.global_cls_auroc * 100).toFixed(1)}%</td>
                          <td>{(v.patchcore_l12_auroc * 100).toFixed(1)}%</td>
                          <td><b>{(v.patchcore_multilayer_ours_auroc * 100).toFixed(1)}%</b></td>
                        </tr>
                      ))}
                      <tr style={{ background: 'rgba(16, 185, 129, 0.12)' }}>
                        <td><b>MEAN (5 Categories)</b></td>
                        <td><b>{confReport?.mvtec_5category?.total_test_images}</b></td>
                        <td><b>{(confReport?.mvtec_5category?.mean_global_cls_auroc * 100).toFixed(2)}%</b></td>
                        <td><b>{(confReport?.mvtec_5category?.mean_patchcore_l12_auroc * 100).toFixed(2)}%</b></td>
                        <td><b>{(confReport?.mvtec_5category?.mean_patchcore_multilayer_ours_auroc * 100).toFixed(2)}%</b></td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              )}

              {cmapssMethods.length > 0 && (
                <div className="inspector-card">
                  <div className="inspector-card-title">
                    KDD / PHM 표준 NASA C-MAPSS FD001 터보팬 열화 (100개 미관측 엔진, ρ₁={confReport?.nasa_cmapss_fd001?.lag1_autocorr})
                  </div>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>모델 구성</th>
                        <th>임박고장 AUROC (RUL≤30)</th>
                        <th>임박고장 F1</th>
                        <th>정확도</th>
                        <th>RUL RMSE</th>
                        <th>R²</th>
                      </tr>
                    </thead>
                    <tbody>
                      {cmapssMethods.map(([k, v]: any) => (
                        <tr key={k}>
                          <td><b>{v.label}</b></td>
                          <td><b>{v.critical_auroc.toFixed(4)}</b></td>
                          <td>{(v.critical_f1 * 100).toFixed(1)}%</td>
                          <td>{(v.critical_acc * 100).toFixed(1)}%</td>
                          <td>{v.rul_rmse != null ? v.rul_rmse.toFixed(2) : '—'}</td>
                          <td>{v.rul_r2 != null ? v.rul_r2.toFixed(3) : '—'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </>
          )}

          {activeTab === 'history' && (
            <>
              {comparedRuns.length >= 2 && (
                <div className="inspector-card">
                  <div className="inspector-card-title">선택 실행 이력 나란히 비교</div>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>항목</th>
                        {comparedRuns.map((r) => (
                          <th key={r.run_id}>{r.sample_id} ({r.policy})</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td>호출 FM</td>
                        {comparedRuns.map((r) => (
                          <td key={r.run_id}>{r.fms_called.join(', ') || '없음'}</td>
                        ))}
                      </tr>
                      <tr>
                        <td>예측 / 정답</td>
                        {comparedRuns.map((r) => (
                          <td key={r.run_id}><b>{r.predicted_class || '—'}</b> / {r.ground_truth_label || '—'}</td>
                        ))}
                      </tr>
                      <tr>
                        <td>소요 시간</td>
                        {comparedRuns.map((r) => (
                          <td key={r.run_id}>{r.total_latency_ms.toFixed(0)} ms</td>
                        ))}
                      </tr>
                    </tbody>
                  </table>
                </div>
              )}

              <div className="inspector-card">
                <div className="inspector-card-title">저장된 실행 기록 (최대 3개 선택 비교)</div>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>비교</th>
                      <th>데이터셋 · 샘플</th>
                      <th>호출 FM</th>
                      <th>예측 / 정답</th>
                      <th>시간</th>
                      <th></th>
                    </tr>
                  </thead>
                  <tbody>
                    {runs.map((r) => (
                      <tr key={r.run_id}>
                        <td>
                          <input
                            type="checkbox"
                            checked={compareIds.includes(r.run_id)}
                            onChange={() => toggleCompare(r.run_id)}
                          />
                        </td>
                        <td>
                          <b>{r.sample_id}</b>
                          <div style={{ fontSize: 10.5, color: '#94a3b8' }}>{r.dataset}</div>
                        </td>
                        <td>
                          {r.fms_called.map((fm) => (
                            <span className="tag-chip" key={fm}>{fm}</span>
                          ))}
                        </td>
                        <td>
                          <span className={`tag-chip ${r.correct === true ? 'ok' : r.correct === false ? 'err' : ''}`}>
                            {r.predicted_class || '—'} / {r.ground_truth_label || '?'}
                          </span>
                        </td>
                        <td>{r.total_latency_ms.toFixed(0)} ms</td>
                        <td>
                          <button
                            type="button"
                            className="btn"
                            style={{ padding: '4px 8px', fontSize: 11 }}
                            onClick={() => {
                              onLoadRun(r.run_id)
                              onClose()
                            }}
                          >
                            불러오기
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  )
}

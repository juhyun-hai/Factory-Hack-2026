import React from 'react'
import { PlotlyChart } from './PlotlyChart'
import type { NodeExecutionRecord } from '../types/workflow'

const CLASS_COLORS = ['#22c55e', '#f59e0b', '#ef4444', '#38bdf8', '#a855f7']

export const Embedding2DChart: React.FC<{ mapData: any; height?: number }> = ({
  mapData,
  height = 230,
}) => {
  if (!mapData || !mapData.points_by_class) return null
  const entries = Object.entries(mapData.points_by_class)
  const traces: any[] = entries.map(([cls, pts]: [string, any], idx) => ({
    x: pts.x,
    y: pts.y,
    mode: 'markers',
    type: 'scatter',
    name: cls,
    marker: {
      size: 6,
      opacity: 0.55,
      color: CLASS_COLORS[idx % CLASS_COLORS.length],
    },
  }))

  if (mapData.current_sample) {
    traces.push({
      x: [mapData.current_sample.x],
      y: [mapData.current_sample.y],
      mode: 'markers+text',
      type: 'scatter',
      name: `★ 현재 샘플 (${mapData.current_sample.label || 'Now'})`,
      text: ['★'],
      textposition: 'top center',
      textfont: { color: '#fde047', size: 13 },
      marker: {
        size: 14,
        symbol: 'star',
        color: '#facc15',
        line: { color: '#ffffff', width: 1.5 },
      },
    })
  }

  return (
    <div className="viz-box">
      <div className="viz-title">{mapData.title || '2D 임베딩 공간 (PCA) — 현재 샘플 위치 ★'}</div>
      <PlotlyChart
        height={height}
        data={traces}
        layout={{
          xaxis: { title: 'PCA 1' },
          yaxis: { title: 'PCA 2' },
        }}
      />
    </div>
  )
}

export const NodeVisualBlocks: React.FC<{ node: NodeExecutionRecord }> = ({ node }) => {
  const viz = node.visualization || {}
  const out = node.outputs_summary || {}

  if (node.status === 'skipped') {
    return (
      <div className="viz-skipped-note">
        이 단계는 현재 데이터셋/작업에서 불필요하여 <b>자동 스킵</b>되었습니다 (연산 비용 0 ms).
      </div>
    )
  }

  // 1. Dataset Node
  if (node.node_id === 'dataset') {
    return (
      <div className="viz-stack">
        {viz.tool_image_url && (
          <div className="viz-box">
            <div className="viz-title">입력 이미지 데이터 (실제 촬영 원본)</div>
            <div className={viz.spec_x_url ? 'media-grid' : ''}>
              <div>
                <div className="media-caption">공구/부품 RGB 이미지</div>
                <img src={viz.tool_image_url} alt="Input" className="media-thumb" />
              </div>
              {viz.spec_x_url && (
                <>
                  <div>
                    <div className="media-caption">Fx 절삭력 스펙트로그램</div>
                    <img src={viz.spec_x_url} alt="Spec X" className="media-thumb" />
                  </div>
                  <div>
                    <div className="media-caption">Fy 절삭력 스펙트로그램</div>
                    <img src={viz.spec_y_url} alt="Spec Y" className="media-thumb" />
                  </div>
                  <div>
                    <div className="media-caption">Fz 절삭력 스펙트로그램</div>
                    <img src={viz.spec_z_url} alt="Spec Z" className="media-thumb" />
                  </div>
                </>
              )}
            </div>
          </div>
        )}

        {viz.temporal_profiles && Array.isArray(viz.temporal_profiles.series) && (
          <div className="viz-box">
            <div className="viz-title">{viz.temporal_profiles.title}</div>
            <PlotlyChart
              height={215}
              data={viz.temporal_profiles.series.map((s: any) => ({
                y: s.y,
                type: 'scatter',
                mode: 'lines',
                name: s.name,
                line: { color: s.color, width: 1.8 },
              }))}
              layout={{ xaxis: { title: '시간 스텝' }, yaxis: { title: '측정값' } }}
            />
          </div>
        )}

        {viz.log_text && (
          <div className="viz-box">
            <div className="viz-title">입력 공정 / 설비 로그 원문</div>
            <div className="log-snippet">{viz.log_text}</div>
          </div>
        )}
      </div>
    )
  }

  // 2. Retrieval Agent
  if (node.node_id === 'retrieval' && viz.process_similarity_bar) {
    return (
      <div className="viz-stack">
        <div className="viz-box">
          <div className="viz-title">공정 유사도 검색 점수 (BGE-Small 임베딩 코사인 유사도)</div>
          <PlotlyChart
            height={175}
            data={[
              {
                y: viz.process_similarity_bar.labels,
                x: viz.process_similarity_bar.scores,
                type: 'bar',
                orientation: 'h',
                marker: { color: ['#14b8a6', '#38bdf8', '#a855f7'] },
              },
            ]}
            layout={{
              margin: { l: 175, r: 16, t: 16, b: 30 },
              xaxis: { range: [0, 1.05], title: '유사도' },
            }}
          />
        </div>
      </div>
    )
  }

  // 3. Planner
  if (node.node_id === 'planner' && Array.isArray(viz.fm_selection_matrix)) {
    return (
      <div className="viz-box">
        <div className="viz-title">5개 전문 Foundation Model 선택 계획</div>
        <div className="fm-matrix">
          {viz.fm_selection_matrix.map((row: any) => {
            const isAct = String(row.status).includes('ACTIVE')
            const isEsc = String(row.status).includes('ESCALATION')
            return (
              <div
                key={row.fm_id}
                className={`fm-matrix-row ${isAct ? 'active' : isEsc ? 'esc' : 'skip'}`}
              >
                <span className="fm-matrix-name">{row.fm_id}</span>
                <span className="fm-matrix-badge">{row.status}</span>
              </div>
            )
          })}
        </div>
      </div>
    )
  }

  // 4a. Vision DINOv2
  if (node.node_id === 'vision_dinov2') {
    return (
      <div className="viz-stack">
        {viz.patch_salience_grid && (
          <div className="viz-box">
            <div className="viz-title">DINOv2 16×16 공간 패치 주목도 히트맵 (어디를 보고 판단했는가)</div>
            <PlotlyChart
              height={220}
              data={[{ z: viz.patch_salience_grid, type: 'heatmap', colorscale: 'Magma' }]}
              layout={{ xaxis: { title: '패치 X' }, yaxis: { title: '패치 Y', autorange: 'reversed' } }}
            />
          </div>
        )}
        <Embedding2DChart mapData={viz.embedding_2d_map} />
        {viz.class_probabilities && (
          <div className="viz-box">
            <div className="viz-title">DINOv2 클래스별 예측 확률</div>
            <PlotlyChart
              height={175}
              data={[
                {
                  x: Object.keys(viz.class_probabilities),
                  y: Object.values(viz.class_probabilities),
                  type: 'bar',
                  marker: { color: CLASS_COLORS },
                },
              ]}
              layout={{ yaxis: { range: [0, 1.05], title: '확률' } }}
            />
          </div>
        )}
      </div>
    )
  }

  // 4b. Vision CLIP
  if (node.node_id === 'vision_clip') {
    return (
      <div className="viz-stack">
        {viz.class_probabilities && (
          <div className="viz-box">
            <div className="viz-title">CLIP Zero-Shot 결함 텍스트 매칭 확률 (학습 데이터 0건)</div>
            <PlotlyChart
              height={190}
              data={[
                {
                  x: Object.keys(viz.class_probabilities),
                  y: Object.values(viz.class_probabilities),
                  type: 'bar',
                  marker: { color: '#c084fc' },
                },
              ]}
              layout={{ yaxis: { range: [0, 1.05], title: '제로샷 확률' } }}
            />
          </div>
        )}
      </div>
    )
  }

  // 4c. TS Granite TTM
  if (node.node_id === 'ts_ttm') {
    return (
      <div className="viz-stack">
        {viz.forecast_plot && (
          <div className="viz-box">
            <div className="viz-title">
              IBM Granite TTM-r2 Zero-Shot 예측 vs 실제 ({viz.forecast_plot.channel_name || 'Primary'})
            </div>
            <PlotlyChart
              height={215}
              data={[
                {
                  x: viz.forecast_plot.context_x,
                  y: viz.forecast_plot.context_y,
                  type: 'scatter',
                  mode: 'lines',
                  name: '입력 컨텍스트(512)',
                  line: { color: '#64748b', width: 1.5 },
                },
                {
                  x: viz.forecast_plot.future_x,
                  y: viz.forecast_plot.actual_future,
                  type: 'scatter',
                  mode: 'lines',
                  name: '실제 신호',
                  line: { color: '#38bdf8', width: 2 },
                },
                {
                  x: viz.forecast_plot.future_x,
                  y: viz.forecast_plot.predicted_future,
                  type: 'scatter',
                  mode: 'lines',
                  name: 'Granite TTM 예측',
                  line: { color: '#f59e0b', width: 2, dash: 'dot' },
                },
              ]}
              layout={{ xaxis: { title: '시간 스텝' }, yaxis: { title: '신호 값' } }}
            />
          </div>
        )}
        <Embedding2DChart mapData={viz.embedding_2d_map} />
        {viz.channel_rmse && (
          <div className="viz-box">
            <div className="viz-title">채널별 예측 잔차 오차 (RMSE)</div>
            <PlotlyChart
              height={175}
              data={[
                {
                  x: Object.keys(viz.channel_rmse),
                  y: Object.values(viz.channel_rmse),
                  type: 'bar',
                  marker: { color: '#06b6d4' },
                },
              ]}
              layout={{ yaxis: { title: 'RMSE' } }}
            />
          </div>
        )}
      </div>
    )
  }

  // 4d. TS Chronos-Bolt
  if (node.node_id === 'ts_chronos' && viz.chronos_fan) {
    const f = viz.chronos_fan
    return (
      <div className="viz-box">
        <div className="viz-title">
          Amazon Chronos-Bolt 확률 신뢰구간 (P10~P90 밴드) vs 실제 신호
        </div>
        <PlotlyChart
          height={225}
          data={[
            {
              x: f.context_x,
              y: f.context_y,
              type: 'scatter',
              mode: 'lines',
              name: '과거 구간',
              line: { color: '#64748b', width: 1.4 },
            },
            {
              x: f.future_x,
              y: f.p90,
              type: 'scatter',
              mode: 'lines',
              name: 'P90 상한',
              line: { width: 0 },
              showlegend: false,
            },
            {
              x: f.future_x,
              y: f.p10,
              type: 'scatter',
              mode: 'lines',
              fill: 'tonexty',
              fillcolor: 'rgba(6, 182, 212, 0.22)',
              name: '10%~90% 신뢰구간',
              line: { width: 0 },
            },
            {
              x: f.future_x,
              y: f.p50,
              type: 'scatter',
              mode: 'lines',
              name: 'Chronos 중앙값(P50)',
              line: { color: '#22d3ee', width: 2, dash: 'dot' },
            },
            {
              x: f.future_x,
              y: f.actual_y,
              type: 'scatter',
              mode: 'lines',
              name: '실제 관측값',
              line: { color: '#f97316', width: 2.2 },
            },
          ]}
          layout={{ xaxis: { title: '시간 스텝' }, yaxis: { title: '센서 값' } }}
        />
      </div>
    )
  }

  // 4e. Log BGE
  if (node.node_id === 'log_bge') {
    return (
      <div className="viz-stack">
        <Embedding2DChart mapData={viz.embedding_2d_map} />
        {Array.isArray(viz.top_similar_logs) && viz.top_similar_logs.length > 0 && (
          <div className="viz-box">
            <div className="viz-title">BGE-Small 유사 과거 공정/고장 로그 Top-3 검색 결과</div>
            <div className="similar-logs">
              {viz.top_similar_logs.slice(0, 3).map((m: any) => (
                <div className="similar-log-item" key={m.id}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 3 }}>
                    <b>
                      {m.id} · <span className="tag-chip warn">{m.label}</span>
                    </b>
                    <span style={{ fontSize: 11, color: '#38bdf8' }}>
                      유사도 {(m.similarity * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div style={{ fontSize: 11, color: '#94a3b8' }}>{m.text}</div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    )
  }

  // 5. Fusion
  if (node.node_id === 'fusion') {
    return (
      <div className="viz-stack">
        {Array.isArray(viz.modality_comparison) && viz.modality_comparison.length > 0 && (
          <div className="viz-box">
            <div className="viz-title">활성 FM별 예측 확률 비교 vs 최종 융합 결과</div>
            <PlotlyChart
              height={225}
              data={viz.modality_comparison.map((s: any) => ({
                x: s.classes,
                y: s.probs,
                name: s.name,
                type: 'bar',
              }))}
              layout={{ barmode: 'group', yaxis: { range: [0, 1.05], title: '확률' } }}
            />
          </div>
        )}
        {viz.modality_weights && Object.keys(viz.modality_weights).length > 0 && (
          <div className="viz-box">
            <div className="viz-title">불확실성 기반 모달리티 기여 가중치</div>
            <PlotlyChart
              height={165}
              data={[
                {
                  y: Object.keys(viz.modality_weights),
                  x: Object.values(viz.modality_weights),
                  type: 'bar',
                  orientation: 'h',
                  marker: { color: '#ec4899' },
                },
              ]}
              layout={{
                margin: { l: 120, r: 16, t: 12, b: 28 },
                xaxis: { range: [0, 1.0], title: '기여 가중치' },
              }}
            />
          </div>
        )}
      </div>
    )
  }

  // 6. Reasoning & Final Diagnosis
  if (node.node_id === 'reasoning') {
    const dc = viz.diagnosis_card
    return (
      <div className="viz-stack">
        {dc && (
          <div className={`diagnosis-banner ${dc.matches_gt ? 'match' : 'mismatch'}`}>
            <div style={{ fontSize: 11, color: '#94a3b8', marginBottom: 4 }}>최종 AI 멀티모달 진단</div>
            <div style={{ fontSize: 18, fontWeight: 800, display: 'flex', alignItems: 'center', gap: 8 }}>
              <span>{dc.predicted_kr}</span>
              <span className={`tag-chip ${dc.matches_gt ? 'ok' : 'err'}`}>
                {dc.matches_gt ? '✅ 실제 정답 일치' : `❌ 실제 정답: ${dc.gt_kr}`}
              </span>
            </div>
            <div style={{ fontSize: 12, color: '#cbd5e1', marginTop: 6 }}>
              확신도 <b>{(dc.confidence * 100).toFixed(1)}%</b> · 이상점수 <b>{dc.anomaly_score.toFixed(2)}</b> ·
              불확실성 <b>{dc.uncertainty_level}</b> · 호출된 FM <b>{dc.fms_called.length}개</b>
            </div>
          </div>
        )}

        {Array.isArray(out.observed_evidence) && out.observed_evidence.length > 0 && (
          <div className="viz-box">
            <div className="viz-title">🔵 관측된 멀티모달 증거 (FM 직접 측정치)</div>
            <ul className="evidence-list">
              {(out.observed_evidence as string[]).map((e, i) => (
                <li key={i}>{e}</li>
              ))}
            </ul>
          </div>
        )}

        {Array.isArray(out.root_cause_candidates) && out.root_cause_candidates.length > 0 && (
          <div className="viz-box">
            <div className="viz-title">🟡 판단 원인 후보 (근거 기반 분석)</div>
            <ul className="evidence-list">
              {(out.root_cause_candidates as any[]).map((c, i) => (
                <li key={i}>
                  <b>{c.hypothesis}</b>{' '}
                  <span className="tag-chip warn">신뢰도: {c.confidence}</span>
                  <div style={{ fontSize: 11.5, color: '#94a3b8' }}>근거: {c.evidence}</div>
                </li>
              ))}
            </ul>
            {out.causal_disclaimer && (
              <div style={{ fontSize: 11, color: '#94a3b8', marginTop: 6, fontStyle: 'italic' }}>
                ※ {out.causal_disclaimer}
              </div>
            )}
          </div>
        )}

        {Array.isArray(out.recommended_actions) && out.recommended_actions.length > 0 && (
          <div className="viz-box">
            <div className="viz-title">🟢 권장 현장 조치 & 후속 액션</div>
            <ul className="evidence-list">
              {(out.recommended_actions as string[]).map((a, i) => (
                <li key={i}>{a}</li>
              ))}
            </ul>
          </div>
        )}
      </div>
    )
  }

  return null
}

import React, { useEffect, useRef } from 'react'
import Plotly from 'plotly.js-dist-min'

interface PlotlyChartProps {
  data: any[]
  layout?: Record<string, any>
  height?: number
}

const FONT_STACK =
  "'Noto Sans KR', 'Apple SD Gothic Neo', 'Malgun Gothic', 'Inter', system-ui, sans-serif"

export const PlotlyChart: React.FC<PlotlyChartProps> = ({
  data,
  layout = {},
  height = 235,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    const el = containerRef.current
    if (!el) return

    const mergedLayout = {
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: '#131722',
      font: { color: '#cbd5e1', size: 11.5, family: FONT_STACK },
      margin: { l: 56, r: 18, t: 36, b: 44, ...(layout.margin || {}) },
      height,
      xaxis: {
        gridcolor: '#232a3b',
        zerolinecolor: '#334155',
        automargin: true,
        tickfont: { size: 10.5 },
        ...(layout.xaxis || {}),
      },
      yaxis: {
        gridcolor: '#232a3b',
        zerolinecolor: '#334155',
        automargin: true,
        tickfont: { size: 10.5 },
        ...(layout.yaxis || {}),
      },
      legend: {
        orientation: 'h',
        x: 0,
        y: 1.15,
        font: { size: 10.5, color: '#cbd5e1', family: FONT_STACK },
        ...(layout.legend || {}),
      },
      ...layout,
    }

    Plotly.newPlot(el, data, mergedLayout, {
      displayModeBar: false,
      responsive: true,
    })

    return () => {
      Plotly.purge(el)
    }
  }, [data, layout, height])

  return <div ref={containerRef} style={{ width: '100%', minHeight: height }} />
}

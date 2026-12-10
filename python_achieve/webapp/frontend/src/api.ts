import axios from 'axios'

export const api = axios.create({
  baseURL: '',
  timeout: 60000,
})

export const demoRequest = { params: { demo: true } }

export const faultNames: Record<string, string> = {
  B: '滚动体故障', IR: '内圈故障', N: '正常', OR: '外圈故障',
}

export type DemoPrediction = {
  group: string
  predicted_label: string
  n_segments: number
  confidence: number
}

export type Q5File = {
  file: string
  initial: string
  entropy: number
  entropy_norm: number
  margin: number
  selected: boolean
  candidates: string[]
  counts: Record<string, number>
  total: number
}

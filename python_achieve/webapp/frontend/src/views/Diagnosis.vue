<template>
  <div class="page">
    <h2 class="page-title">模型评估</h2>
    <p class="page-sub">Q2 源域分类对比与 Q3 跨载荷迁移证据；供模型复核、报告引用和答辩说明。</p>

    <el-tabs v-model="tab" class="card">
      <el-tab-pane label="源域诊断 Q2" name="q2">
        <div class="split">
          <div>
            <h3>模型指标</h3>
            <el-table :data="q2" size="small" stripe>
              <el-table-column prop="model" label="模型" min-width="120" />
              <el-table-column label="准确率" width="90">
                <template #default="{ row }">{{ pct(row.accuracy) }}</template>
              </el-table-column>
              <el-table-column label="精确率" width="90">
                <template #default="{ row }">{{ pct(row.precision) }}</template>
              </el-table-column>
              <el-table-column label="召回率" width="90">
                <template #default="{ row }">{{ pct(row.recall) }}</template>
              </el-table-column>
              <el-table-column label="F1" width="90">
                <template #default="{ row }">{{ pct(row.f1) }}</template>
              </el-table-column>
            </el-table>
          </div>
          <div>
            <h3>准确率对比</h3>
            <Chart v-if="q2Option" :option="q2Option" height="300px" />
          </div>
        </div>
      </el-tab-pane>

      <el-tab-pane label="迁移诊断 Q3" name="q3">
        <div class="split">
          <div>
            <h3>历史训练分位选样曲线</h3>
            <Chart v-if="percentileOption" :option="percentileOption" height="300px" />
          </div>
          <div>
            <h3>示例文件分组投票（A–E）</h3>
            <el-table :data="q3" size="small" stripe height="360">
              <el-table-column prop="group" label="文件" width="60" />
              <el-table-column prop="predicted_label" label="预测" width="60" />
              <el-table-column label="置信度" width="80">
                <template #default="{ row }">{{ row.confidence.toFixed(1) }}%</template>
              </el-table-column>
              <el-table-column label="归一化熵" width="90">
                <template #default="{ row }">{{ row.entropy_norm.toFixed(4) }}</template>
              </el-table-column>
              <el-table-column label="margin" width="80">
                <template #default="{ row }">{{ row.margin.toFixed(4) }}</template>
              </el-table-column>
              <el-table-column label="复核" width="70">
                <template #default="{ row }">
                  <span v-if="row.selected" class="tag-warn">高熵</span>
                  <span v-else class="muted">—</span>
                </template>
              </el-table-column>
            </el-table>
          </div>
        </div>
      </el-tab-pane>
    </el-tabs>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { ElMessage } from 'element-plus'
import { api, demoRequest } from '../api'
import Chart from '../components/Chart.vue'

const tab = ref('q2')
const q2 = ref<any[]>([])
const q3 = ref<any[]>([])
const percentiles = ref<any[]>([])

const pct = (value: number) => (Number(value) * 100).toFixed(2) + '%'

const q2Option = computed(() => {
  if (!q2.value.length) return null
  return {
    grid: { left: 44, right: 18, top: 24, bottom: 46 },
    tooltip: { trigger: 'axis', valueFormatter: (v: number) => v + '%' },
    xAxis: {
      type: 'category',
      data: q2.value.map((item) => item.model),
      axisLabel: { fontSize: 10, rotate: 12 },
    },
    yAxis: { type: 'value', min: 90, max: 100, axisLabel: { formatter: '{value}%' } },
    series: [{
      type: 'bar',
      data: q2.value.map((item) => +(item.accuracy * 100).toFixed(2)),
      itemStyle: { color: '#1f6feb', borderRadius: [6, 6, 0, 0] },
      barWidth: 26,
    }],
  }
})

const percentileOption = computed(() => {
  if (!percentiles.value.length) return null
  return {
    grid: { left: 48, right: 48, top: 30, bottom: 36 },
    tooltip: { trigger: 'axis' },
    legend: { data: ['平均置信度', '选样数'], top: 0, textStyle: { fontSize: 11 } },
    xAxis: {
      type: 'category',
      data: percentiles.value.map((item) => item.percentile + '%'),
    },
    yAxis: [
      { type: 'value', min: 0, max: 1, axisLabel: { formatter: '{value}' } },
      { type: 'value', axisLabel: { formatter: '{value}' } },
    ],
    series: [
      {
        name: '平均置信度',
        type: 'line',
        smooth: true,
        symbolSize: 7,
        data: percentiles.value.map((item) => item.confidence),
        itemStyle: { color: '#1f6feb' },
      },
      {
        name: '选样数',
        type: 'bar',
        yAxisIndex: 1,
        data: percentiles.value.map((item) => item.n_selected),
        itemStyle: { color: '#c7d9ff' },
        barWidth: 18,
      },
    ],
  }
})

onMounted(async () => {
  try {
    const [a, b, c] = await Promise.all([
      api.get('/api/q2/metrics'),
      api.get('/api/q3/groups', demoRequest),
      api.get('/api/q3/percentiles'),
    ])
    q2.value = a.data
    q3.value = b.data
    percentiles.value = c.data
  } catch (err: any) {
    ElMessage.error('加载诊断数据失败：' + (err?.message || err))
  }
})
</script>

<style scoped>
.split { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; padding-top: 6px; }
h3 { margin: 0 0 10px; font-size: 14px; }
@media (max-width: 1100px) {
  .split { grid-template-columns: 1fr; }
}
</style>

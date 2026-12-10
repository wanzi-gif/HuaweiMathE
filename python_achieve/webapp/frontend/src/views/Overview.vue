<template>
  <div class="page">
    <h2 class="page-title">工作台</h2>
    <p class="page-sub">源域诊断、跨载荷迁移与高熵文件复核的统一入口。</p>

    <div class="grid cards">
      <div class="metric-card">
        <div class="label">源域窗口</div>
        <div class="value">{{ overview.source_segments }}</div>
        <div class="hint">{{ overview.source_files }} 个源域文件</div>
      </div>
      <div class="metric-card">
        <div class="label">示例文件窗口</div>
        <div class="value">{{ overview.target_segments }}</div>
        <div class="hint">{{ overview.target_files }} 个示例文件</div>
      </div>
      <div class="metric-card">
        <div class="label">Q2 最佳模型</div>
        <div class="value">{{ overview.q2_best?.model || '—' }}</div>
        <div class="hint">准确率 {{ percent(overview.q2_best?.accuracy) }}</div>
      </div>
      <div class="metric-card">
        <div class="label">高熵复核</div>
        <div class="value">{{ overview.high_entropy }}</div>
        <div class="hint">Q3 最优分位 {{ overview.q3_best_percentile ?? '—' }}%</div>
      </div>
    </div>

    <div class="grid main-grid">
      <div class="card">
        <div class="card-head">
          <div>
            <h3>源域模型对比</h3>
            <p class="muted">五折/留出评估，准确率越接近 100% 越好。</p>
          </div>
          <router-link to="/diagnosis"><el-button size="small" type="primary" plain>查看详情</el-button></router-link>
        </div>
        <Chart v-if="q2Option" :option="q2Option" height="280px" />
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <h3>高熵复核队列</h3>
            <p class="muted">仅展示示例中的高熵记录。</p>
          </div>
          <router-link to="/q5"><el-button size="small" plain>打开诊断助手</el-button></router-link>
        </div>
        <div v-if="highEntropy.length" class="queue">
          <div v-for="item in highEntropy" :key="item.file" class="queue-row">
            <div class="file-badge">{{ item.file }}</div>
            <div class="queue-meta">
              <div class="queue-line">
                <b>文件 {{ item.file }}</b>
                <span class="tag-warn">高熵</span>
              </div>
              <div class="muted">
                熵 {{ num(item.entropy_norm, 4) }} · 初判 {{ item.initial }} ·
                候选 {{ item.candidates.join(' / ') }}
              </div>
            </div>
            <router-link :to="`/q5?file=${item.file}`">
              <el-button size="small" text type="primary">查看</el-button>
            </router-link>
          </div>
        </div>
        <el-empty v-else description="暂无高熵文件" :image-size="70" />
      </div>
    </div>

    <div class="card quick">
      <h3>快速开始</h3>
      <div class="quick-links">
        <router-link to="/upload"><el-button type="primary">上传数据文件</el-button></router-link>
        <router-link to="/diagnosis"><el-button plain>模型评估</el-button></router-link>
        <router-link to="/q5"><el-button plain>进入诊断助手</el-button></router-link>
        <router-link to="/reports"><el-button plain>导出诊断报告</el-button></router-link>
        <router-link to="/jobs"><el-button plain>发起重训</el-button></router-link>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { ElMessage } from 'element-plus'
import { api, demoRequest, type Q5File } from '../api'
import Chart from '../components/Chart.vue'

const overview = ref<any>({})
const files = ref<Q5File[]>([])

const highEntropy = computed(() => files.value.filter((item) => item.selected))
const q2Option = computed(() => {
  const rows = overview.value.q2_metrics || []
  if (!rows.length) return null
  return {
    grid: { left: 44, right: 18, top: 24, bottom: 46 },
    tooltip: { trigger: 'axis', valueFormatter: (v: number) => v + '%' },
    xAxis: {
      type: 'category',
      data: rows.map((item: any) => item.model),
      axisLabel: { fontSize: 10, rotate: 12 },
    },
    yAxis: { type: 'value', min: 90, max: 100, axisLabel: { formatter: '{value}%' } },
    series: [{
      type: 'bar',
      data: rows.map((item: any) => +(item.accuracy * 100).toFixed(2)),
      itemStyle: { color: '#1f6feb', borderRadius: [6, 6, 0, 0] },
      barWidth: 26,
    }],
  }
})

function percent(value: any) {
  if (value == null) return '—'
  return (Number(value) * 100).toFixed(2) + '%'
}

function num(value: any, digits = 2) {
  if (value == null) return '—'
  return Number(value).toFixed(digits)
}

onMounted(async () => {
  try {
    const [ov, f] = await Promise.all([api.get('/api/overview', demoRequest), api.get('/api/q5/files', demoRequest)])
    overview.value = ov.data
    files.value = f.data
  } catch (err: any) {
    ElMessage.error('加载工作台失败：' + (err?.message || err))
  }
})
</script>

<style scoped>
.cards { grid-template-columns: repeat(4, minmax(0, 1fr)); margin-bottom: 14px; }
.main-grid { grid-template-columns: 1.15fr 1fr; margin-bottom: 14px; }
.card-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; margin-bottom: 8px; }
.card-head h3, .quick h3 { margin: 0 0 4px; font-size: 14px; }
.card-head p { margin: 0; font-size: 11px; }
.queue { display: flex; flex-direction: column; gap: 8px; }
.queue-row { display: flex; align-items: center; gap: 10px; padding: 8px 10px; border: 1px solid var(--line); border-radius: 10px; }
.file-badge {
  width: 32px; height: 32px; border-radius: 8px; display: grid; place-items: center;
  background: var(--brand-soft); color: #1f5bb5; font-weight: 700; font-size: 13px;
}
.queue-meta { flex: 1; min-width: 0; }
.queue-line { display: flex; align-items: center; gap: 8px; font-size: 12px; }
.queue-line + div { font-size: 11px; margin-top: 3px; }
.quick { margin-bottom: 16px; }
.quick-links { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
@media (max-width: 1100px) {
  .cards { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .main-grid { grid-template-columns: 1fr; }
}
</style>

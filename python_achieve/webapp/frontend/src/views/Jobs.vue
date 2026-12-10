<template>
  <div class="page">
    <h2 class="page-title">任务中心</h2>
    <p class="page-sub">触发 Q2/Q3 重训并查看日志。任务使用脚本默认参数，单 worker 串行执行。</p>

    <div class="card">
      <div class="actions">
        <el-button type="primary" :loading="creating === 'q2'" @click="create('q2')">重新训练 Q2</el-button>
        <el-button type="primary" plain :loading="creating === 'q3'" @click="create('q3')">重新训练 Q3</el-button>
        <el-button text @click="load">刷新</el-button>
        <span class="muted">重训会覆盖 output 下的同名结果。</span>
      </div>
      <el-divider />
      <el-table :data="jobs" size="small" stripe>
        <el-table-column prop="id" label="任务 ID" width="130" />
        <el-table-column prop="task" label="任务" width="80" />
        <el-table-column label="状态" width="100">
          <template #default="{ row }">
            <el-tag size="small" :type="tagType(row.status)">{{ statusText(row.status) }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="created_at" label="创建时间" width="170" />
        <el-table-column prop="finished_at" label="完成时间" width="170" />
        <el-table-column label="操作" width="100">
          <template #default="{ row }">
            <el-button size="small" text type="primary" @click="showLog(row)">日志</el-button>
          </template>
        </el-table-column>
      </el-table>
    </div>

    <el-dialog v-model="logVisible" title="任务日志" width="760px">
      <pre class="log">{{ logText || '暂无日志' }}</pre>
    </el-dialog>
  </div>
</template>

<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref } from 'vue'
import { ElMessage } from 'element-plus'
import { api } from '../api'

const jobs = ref<any[]>([])
const creating = ref('')
const logVisible = ref(false)
const logText = ref('')
let timer: number | undefined

const statusText = (status: string) => ({
  queued: '排队中', running: '运行中', succeeded: '成功', failed: '失败',
}[status] || status)

const tagType = (status: string) => ({
  queued: 'info', running: 'warning', succeeded: 'success', failed: 'danger',
}[status] || 'info') as any

async function load() {
  try {
    const { data } = await api.get('/api/jobs')
    jobs.value = data
  } catch (err: any) {
    ElMessage.error('加载任务失败：' + (err?.message || err))
  }
}

async function create(task: string) {
  creating.value = task
  try {
    await api.post('/api/jobs', { task, params: {} })
    ElMessage.success('任务已提交')
    await load()
  } catch (err: any) {
    ElMessage.error('提交失败：' + (err?.message || err))
  } finally {
    creating.value = ''
  }
}

async function showLog(row: any) {
  try {
    const { data } = await api.get(`/api/jobs/${row.id}/log`)
    logText.value = data.log
    logVisible.value = true
  } catch (err: any) {
    ElMessage.error('读取日志失败：' + (err?.message || err))
  }
}

onMounted(() => {
  load()
  timer = window.setInterval(load, 3000)
})

onBeforeUnmount(() => {
  if (timer) window.clearInterval(timer)
})
</script>

<style scoped>
.actions { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.log {
  margin: 0;
  max-height: 480px;
  overflow: auto;
  padding: 12px;
  background: #0f1b2d;
  color: #d6e2f5;
  border-radius: 8px;
  font-family: Consolas, "Courier New", monospace;
  font-size: 12px;
  line-height: 1.6;
  white-space: pre-wrap;
}
</style>

<template>
  <div class="page">
    <h2 class="page-title">报告中心</h2>
    <p class="page-sub">查看示例文件的诊断报告，并导出 Markdown。</p>

    <div class="card">
      <div class="toolbar">
        <span class="muted">选择文件</span>
        <el-select v-model="current" style="width: 140px" @change="loadReport">
          <el-option v-for="item in files" :key="item.file" :label="'文件 ' + item.file" :value="item.file" />
        </el-select>
        <el-button v-if="current" type="primary" plain @click="download">导出 Markdown</el-button>
      </div>
      <el-divider />
      <div v-if="content" class="report-wrap">
        <pre class="report">{{ content }}</pre>
      </div>
      <el-empty v-else description="暂无报告" :image-size="70" />
    </div>
  </div>
</template>

<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { ElMessage } from 'element-plus'
import { api, demoRequest, type Q5File } from '../api'

const files = ref<Q5File[]>([])
const current = ref('')
const content = ref('')

async function loadReport() {
  if (!current.value) return
  try {
    const { data } = await api.get(`/api/reports/${current.value}`)
    content.value = data.content
  } catch (err: any) {
    content.value = ''
    ElMessage.error('加载报告失败：' + (err?.message || err))
  }
}

function download() {
  if (!current.value) return
  window.open(`/api/reports/${current.value}/download`, '_blank')
}

onMounted(async () => {
  try {
    const { data } = await api.get('/api/q5/files', demoRequest)
    files.value = data
    if (files.value.length) {
      current.value = files.value[0].file
      await loadReport()
    }
  } catch (err: any) {
    ElMessage.error('加载文件列表失败：' + (err?.message || err))
  }
})
</script>

<style scoped>
.toolbar { display: flex; align-items: center; gap: 10px; }
.report-wrap { max-height: calc(100vh - 280px); overflow: auto; }
.report {
  margin: 0;
  padding: 14px;
  background: #f8fafc;
  border: 1px solid var(--line);
  border-radius: 10px;
  font-family: Consolas, "Courier New", monospace;
  font-size: 12px;
  line-height: 1.7;
  white-space: pre-wrap;
  word-break: break-word;
}
</style>

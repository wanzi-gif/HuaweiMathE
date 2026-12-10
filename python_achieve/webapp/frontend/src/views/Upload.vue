<template>
  <div class="page workbench">
    <header class="intro">
      <h1>轴承故障诊断工作台</h1>
      <p>查看五个示例文件的预测结果，或上传自己的振动数据进行诊断。</p>
    </header>

    <div class="start-grid">
      <section class="card examples" aria-labelledby="examples-heading">
        <div class="section-head">
          <div>
            <h2 id="examples-heading">示例预测结果</h2>
            <p class="muted">目标域前五个文件 · A.mat 至 E.mat</p>
          </div>
          <span class="tag-soft">预计算结果</span>
        </div>
        <div class="table-wrap">
          <table v-if="examples.length">
            <thead>
              <tr><th scope="col">文件</th><th scope="col">模型初判</th><th scope="col">窗口数</th><th scope="col">最高得票占比</th><th scope="col">详情</th></tr>
            </thead>
            <tbody>
              <tr v-for="item in examples" :key="item.group">
                <th scope="row" class="mono">{{ item.group }}.mat</th>
                <td>{{ faultName(item.predicted_label) }}</td>
                <td>{{ item.n_segments }}</td>
                <td>{{ item.confidence.toFixed(1) }}%</td>
                <td><router-link :to="{ path: '/q5', query: { file: item.group } }" :aria-label="`查看 ${item.group}.mat 的诊断证据`">查看证据</router-link></td>
              </tr>
            </tbody>
          </table>
          <p v-else-if="examplesLoading" class="muted" role="status">正在加载示例…</p>
          <p v-else class="muted">{{ examplesError || '暂无示例结果' }}</p>
        </div>
      </section>

      <section class="card upload-card" aria-labelledby="upload-heading">
        <div class="section-head">
          <div>
            <h2 id="upload-heading">分析自己的数据</h2>
            <p class="muted">选择本地文件，例如 F.mat 至 P.mat。</p>
          </div>
        </div>
        <input ref="fileInput" type="file" accept=".mat" hidden @change="chooseFile" />
        <div class="dropzone" :class="{ dragging }" @dragover.prevent="dragging = !busy" @dragleave.self="dragging = false" @drop.prevent="dropFile">
          <el-button type="primary" size="large" :loading="operation === 'upload'" :disabled="busy" @click="fileInput?.click()">
            {{ upload ? '重新上传并预测' : '上传数据文件并预测' }}
          </el-button>
          <p class="muted">也可拖拽文件到此处 · .mat · 最大 8 MB</p>
        </div>
        <p class="format-note muted">单通道振动信号，4,096–512,000 个采样点。模型按 32 kHz、约 600 rpm 的工况处理。</p>
        <div v-if="upload" class="file-ready">
          <span class="tag-soft">已上传</span><b>{{ upload.name }}</b>
          <span v-if="summary" class="tag-soft">预测完成</span>
        </div>
        <p v-if="operation === 'upload'" class="muted" role="status">正在提取特征并运行模型…</p>
        <p v-if="fileError" class="error" role="alert">{{ fileError }}</p>
      </section>
    </div>

    <section v-if="summary && upload" class="card results" aria-labelledby="result-heading">
      <div class="section-head">
        <div>
          <h2 id="result-heading" ref="resultHeading" tabindex="-1">{{ upload.name }} 的预测结果</h2>
          <p class="muted">{{ summary.model_source }} · {{ summary.total }} 个窗口</p>
        </div>
      </div>
      <div class="result-grid">
        <dl class="result-details">
          <div><dt>模型初判</dt><dd>{{ faultName(summary.initial) }}</dd></div>
          <div><dt>最高得票占比</dt><dd>{{ voteShare(summary.initial) }}%</dd></div>
          <div><dt>归一化熵</dt><dd>{{ summary.entropy_normalized.toFixed(4) }}</dd></div>
        </dl>
        <div class="votes">
          <div v-for="(count, label) in summary.counts" :key="label" class="vote">
            <span>{{ faultName(label) }}</span>
            <progress :aria-label="`${faultName(label)}的窗口得票`" :value="count" :max="summary.total" />
            <span>{{ count }}</span>
          </div>
        </div>
      </div>
    </section>

    <section v-if="summary && upload" class="card agent" aria-labelledby="agent-heading">
      <div class="section-head">
        <div>
          <h2 id="agent-heading">向 Agent 提问</h2>
          <p class="muted">当前分析文件 · {{ upload.name }}</p>
        </div>
        <el-switch v-model="online" active-text="在线 Qwen" :disabled="busy" aria-label="使用在线 Qwen" title="开启后，问题与查询到的证据会发送至配置的模型服务" />
      </div>
      <div class="suggestions">
        <el-button v-for="prompt in prompts" :key="prompt" size="small" plain :disabled="busy" @click="ask(prompt)">{{ prompt }}</el-button>
      </div>
      <div v-if="messages.length" ref="transcript" class="transcript" role="log" aria-label="Agent 对话记录">
        <div v-for="(message, index) in messages" :key="index" class="message" :class="message.role">
          <b>{{ message.role === 'user' ? '我' : '诊断助手' }}</b>
          <p>{{ message.content }}</p>
          <small v-if="message.meta">{{ message.meta }}</small>
        </div>
      </div>
      <p v-if="operation === 'chat'" class="muted" role="status">正在检索当前文件的证据…</p>
      <form @submit.prevent="ask(question)">
        <input v-model="question" aria-label="输入诊断问题" placeholder="例如：哪些特征支持这个预测？" maxlength="500" :disabled="busy" />
        <el-button native-type="submit" type="primary" :disabled="busy || !question.trim()">发送</el-button>
      </form>
      <p v-if="chatError" class="error" role="alert">{{ chatError }}</p>
    </section>
  </div>
</template>

<script setup lang="ts">
import { computed, nextTick, onMounted, ref } from 'vue'
import { isAxiosError } from 'axios'
import { api, demoRequest, faultNames, type DemoPrediction } from '../api'

type Prediction = {
  initial: string
  counts: Record<string, number>
  total: number
  entropy_normalized: number
  model_source: string
}
type Message = { role: 'user' | 'assistant'; content: string; meta?: string }

const examples = ref<DemoPrediction[]>([])
const examplesLoading = ref(true)
const examplesError = ref('')
const upload = ref<{ id: string; name: string } | null>(null)
const summary = ref<Prediction | null>(null)
const fileInput = ref<HTMLInputElement>()
const resultHeading = ref<HTMLElement>()
const transcript = ref<HTMLElement>()
const dragging = ref(false)
const fileError = ref('')
const chatError = ref('')
const question = ref('')
const online = ref(false)
const messages = ref<Message[]>([])
const operation = ref<'upload' | 'predict' | 'train' | 'chat' | null>(null)
const busy = computed(() => operation.value !== null)
const prompts = ['有哪些相似案例？', '哪些指标支持预测？', 'SHAP 依据是什么？']

const faultName = (label: string) => faultNames[label] || label

function errorMessage(error: unknown, fallback: string) {
  if (isAxiosError(error)) {
    const detail = error.response?.data?.detail
    if (typeof detail === 'string') return detail
  }
  return fallback
}

onMounted(async () => {
  try {
    const { data } = await api.get<DemoPrediction[]>('/api/q3/groups', demoRequest)
    examples.value = data
  } catch {
    examplesError.value = '示例加载失败，请刷新页面重试。'
  } finally {
    examplesLoading.value = false
  }
})

function chooseFile(event: Event) {
  const input = event.target as HTMLInputElement
  const file = input.files?.[0]
  input.value = ''
  if (file) void uploadFile(file)
}

function dropFile(event: DragEvent) {
  dragging.value = false
  if (busy.value) return
  const files = event.dataTransfer?.files
  if (files?.length !== 1) {
    fileError.value = '请一次上传一个 MAT 文件。'
    return
  }
  void uploadFile(files[0])
}

function resetConversation() {
  messages.value = []
  question.value = ''
  chatError.value = ''
}

async function uploadFile(file: File) {
  if (busy.value) return
  fileError.value = ''
  if (!file.name.toLowerCase().endsWith('.mat') || !file.size) {
    fileError.value = '请选择有效的 .mat 振动数据文件。'
    return
  }
  if (file.size > 8 * 1024 * 1024) {
    fileError.value = '文件超过 8 MB，请选择较小的文件。'
    return
  }

  operation.value = 'upload'
  try {
    const form = new FormData()
    form.append('file', file)
    form.append('sr', '32000')
    form.append('rpm', '600')
    const { data } = await api.post('/api/uploads', form, { timeout: 220000 })
    upload.value = { id: data.id, name: file.name }
    summary.value = {
      initial: data.prediction,
      counts: data.counts,
      total: data.segments,
      entropy_normalized: data.entropy_norm,
      model_source: data.model_source || '已保存的 DANN',
    }
    resetConversation()
    await nextTick()
    resultHeading.value?.focus()
  } catch (error) {
    fileError.value = errorMessage(error, '上传或预测失败，请重试。')
  } finally {
    operation.value = null
  }
}

function voteShare(label: string) {
  const result = summary.value
  return result?.total ? ((result.counts[label] ?? 0) / result.total * 100).toFixed(1) : '—'
}

async function scrollChat() {
  await nextTick()
  if (transcript.value) transcript.value.scrollTop = transcript.value.scrollHeight
}

async function ask(text: string) {
  const content = text.trim()
  if (busy.value || !upload.value || !summary.value || !content) return
  const history = messages.value.slice(-6).map(({ role, content }) => ({ role, content }))
  operation.value = 'chat'
  question.value = ''
  chatError.value = ''
  messages.value.push({ role: 'user', content })
  void scrollChat()
  try {
    const { data } = await api.post<{
      answer: string; mode: string; model: string; notice: string; tool_calls: { tool: string }[]
    }>(`/api/uploads/${upload.value.id}/chat`, {
      question: content, history, use_llm: online.value, use_existing_result: true,
    }, { timeout: 660000 })
    const mode = data.mode === 'llm'
      ? data.model
      : data.mode === 'refuse' ? '域外问题 · 已拒答' : '本地证据查询'
    const meta = [mode, ...data.tool_calls.map(({ tool }) => tool), data.notice].filter(Boolean).join(' · ')
    messages.value.push({ role: 'assistant', content: data.answer, meta })
    void scrollChat()
  } catch (error) {
    messages.value.pop()
    question.value = content
    chatError.value = errorMessage(error, '发送失败，请重试。')
  } finally {
    operation.value = null
  }
}
</script>

<style scoped>
.workbench { max-width: 1240px; }
.intro { margin: 12px 0 24px; }
.intro h1 { margin: 0 0 8px; font-size: clamp(22px, 4vw, 32px); }
.intro p, .section-head p { margin: 0; color: var(--muted); line-height: 1.6; }
.start-grid { display: grid; grid-template-columns: minmax(0, 1.4fr) minmax(0, 1fr); gap: 16px; }
.examples, .upload-card, .results, .agent { padding: 20px; }
.section-head { display: flex; align-items: start; justify-content: space-between; gap: 12px; margin-bottom: 16px; }
.section-head h2 { margin: 0 0 4px; font-size: 17px; overflow-wrap: anywhere; }
.section-head p, .format-note, .dropzone p { font-size: 13px; }
.section-head .tag-soft { flex-shrink: 0; padding: 4px 8px; }
.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 13px; white-space: nowrap; }
thead { background: #f4f7fc; color: var(--muted); }
th, td { padding: 11px 9px; text-align: left; border-bottom: 1px solid var(--line); }
tbody tr:last-child > * { border-bottom: 0; }
tbody a { color: var(--brand); text-underline-offset: 3px; }
.dropzone { min-height: 124px; padding: 16px; border: 1px dashed #9fb8d9; border-radius: 10px; background: #f5f9ff; display: grid; justify-items: center; align-content: center; gap: 10px; text-align: center; }
.dropzone.dragging { background: var(--brand-soft); border-color: var(--brand); }
.dropzone p { margin: 0; }
.format-note { line-height: 1.6; }
.file-ready { display: flex; align-items: baseline; gap: 8px; margin: 12px 0; font-size: 13px; overflow-wrap: anywhere; }
.file-ready .tag-soft { flex-shrink: 0; }
.actions, .suggestions, form { display: flex; gap: 8px; flex-wrap: wrap; }
.actions :deep(.el-button), .suggestions :deep(.el-button) { margin-left: 0; }
.results, .agent { margin-top: 16px; }
.result-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
.result-details { display: flex; flex-wrap: wrap; gap: 16px 24px; margin: 0; }
.result-details dt { font-size: 12px; color: var(--muted); }
.result-details dd { margin: 4px 0 0; font-weight: 700; }
.votes { display: grid; gap: 6px; }
.vote { display: grid; align-items: center; grid-template-columns: 80px minmax(0, 1fr) 34px; gap: 8px; font-size: 13px; }
.vote progress { width: 100%; accent-color: var(--brand); }
.vote span:last-child { text-align: right; }
.suggestions { margin-bottom: 14px; }
.transcript { max-height: 340px; overflow: auto; padding: 4px; margin-bottom: 14px; }
.message { padding: 10px 12px; margin: 6px 0; border-radius: 8px; background: #f5f7fb; font-size: 13px; overflow-wrap: anywhere; }
.message.user { background: var(--brand-soft); }
.message p { margin: 6px 0 0; white-space: pre-wrap; }
.message small { color: var(--muted); }
form input { flex: 1; min-width: 12em; border: 1px solid #c9d3e1; border-radius: 6px; padding: 7px 9px; font: inherit; font-size: 13px; }
[role="status"], .error { font-size: 13px; }
.error { color: #a72d25; }
@media (max-width: 1050px) {
  .start-grid, .result-grid { grid-template-columns: minmax(0, 1fr); }
}
</style>

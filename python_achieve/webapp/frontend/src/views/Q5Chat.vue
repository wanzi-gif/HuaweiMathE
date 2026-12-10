<template>
  <div class="page">
    <h2 class="page-title">Q5 诊断对话</h2>
    <p class="page-sub">先看 5 个示例文件；也可以上传自己的数据做预测，再让 Agent 解释结果。</p>

    <div class="q5-layout card">
      <aside class="file-pane">
        <div class="pane-head">
          <div>
            <b>文件</b>
            <div class="muted tiny">示例仅展示前 5 个</div>
          </div>
          <el-upload
            :show-file-list="false"
            :http-request="handleUpload"
            accept=".mat,.npy,.csv"
          >
            <el-button size="small" type="primary" :loading="uploading">上传数据</el-button>
          </el-upload>
        </div>
        <div class="upload-settings">
          <el-select v-model="sr" size="small" style="width: 105px">
            <el-option label="32 kHz" :value="32000" />
            <el-option label="12 kHz" :value="12000" />
            <el-option label="48 kHz" :value="48000" />
          </el-select>
          <el-input-number v-model="rpm" size="small" :min="100" :max="3000" :step="1" controls-position="right" style="width: 105px" />
          <span class="muted tiny">rpm</span>
        </div>

        <div class="file-list">
          <div v-if="uploads.length" class="group-label">我的上传</div>
          <div
            v-for="item in uploads"
            :key="'u-' + item.id"
            class="file-item"
            :class="{ active: isActive('upload', item.id) }"
            @click="selectUpload(item)"
          >
            <div class="badge upload-badge">U</div>
            <div class="meta">
              <div class="line">
                <span class="ellipsis">{{ item.name }}</span>
                <span class="tag-soft">{{ item.prediction }}</span>
              </div>
              <div class="bar"><i :style="{ width: Math.max(3, (item.entropy_norm || 0) * 100) + '%' }" /></div>
            </div>
          </div>

          <div class="group-label">示例文件</div>
          <div
            v-for="item in examples"
            :key="'e-' + item.file"
            class="file-item"
            :class="{ active: isActive('example', item.file) }"
            @click="selectExample(item.file)"
          >
            <div class="badge">{{ item.file }}</div>
            <div class="meta">
              <div class="line">
                <span>文件 {{ item.file }}</span>
                <span v-if="item.selected" class="tag-warn">高熵</span>
              </div>
              <div class="bar"><i :style="{ width: Math.max(3, (item.entropy_norm || 0) * 100) + '%' }" /></div>
            </div>
          </div>
        </div>
      </aside>

      <section class="chat-pane">
        <div v-if="detail" class="summary">
          <div>
            <h3>{{ displayTitle }}</h3>
            <div class="kv">
              <span>初判：<b>{{ detail.prediction.label }}</b></span>
              <span>置信度：<b>{{ detail.prediction.confidence }}%</b></span>
              <span>归一化熵：<b>{{ Number(detail.screening.entropy_norm).toFixed(4) }}</b></span>
              <span>margin：<b>{{ Number(detail.screening.margin).toFixed(4) }}</b></span>
              <span>候选：<b>{{ (detail.screening.candidates || []).join(' / ') }}</b></span>
            </div>
            <div class="chips">
              <button v-for="q in quick" :key="q" class="chip" @click="send(q)">{{ q }}</button>
            </div>
          </div>
          <div class="dist">
            <div v-for="c in ['B', 'IR', 'N', 'OR']" :key="c" class="dist-row">
              <span>{{ c }}</span>
              <div class="track"><i :style="{ width: ((detail.screening.counts[c] || 0) / (detail.screening.total || 1) * 100) + '%' }" /></div>
              <span class="val">{{ detail.screening.counts[c] || 0 }}</span>
            </div>
          </div>
        </div>

        <div ref="chatEl" class="chat">
          <div v-for="(msg, idx) in messages" :key="idx" class="msg" :class="msg.role">
            <div class="avatar">{{ msg.role === 'user' ? '我' : 'AI' }}</div>
            <div class="bubble">
              {{ msg.content }}
              <span v-if="msg.meta" class="meta">{{ msg.meta }}</span>
            </div>
          </div>
          <div v-if="busy" class="msg assistant">
            <div class="avatar">AI</div>
            <div class="bubble">正在检索证据…</div>
          </div>
        </div>

        <div class="composer">
          <textarea
            v-model="question"
            rows="1"
            placeholder="问：为什么这个文件是高熵？"
            @keydown.enter.exact.prevent="send()"
          />
          <el-button type="primary" :disabled="busy || !current" @click="send()">发送</el-button>
        </div>
      </section>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, nextTick, onMounted, ref } from 'vue'
import { ElMessage } from 'element-plus'
import { useRoute } from 'vue-router'
import { api, type Q5File } from '../api'

type Current = { type: 'example' | 'upload'; id: string }

const route = useRoute()
const examples = ref<Q5File[]>([])
const uploads = ref<any[]>([])
const current = ref<Current | null>(null)
const detail = ref<any>(null)
const messages = ref<Array<{ role: 'user' | 'assistant'; content: string; meta?: string }>>([])
const history = ref<Array<{ role: string; content: string }>>([])
const question = ref('')
const busy = ref(false)
const uploading = ref(false)
const sr = ref(32000)
const rpm = ref(600)
const chatEl = ref<HTMLElement>()
const quick = ['为什么是这个结果？', '有哪些相似案例？', 'SHAP 依据是什么？', '生成一段复核意见']

const label = (value: string) => ({
  B: '滚动体故障', IR: '内圈故障', N: '正常', OR: '外圈故障',
}[value] || value)

const displayTitle = computed(() => {
  if (!detail.value) return ''
  if (detail.value.name) return `上传 ${detail.value.name} · ${label(detail.value.prediction.label)}`
  return `文件 ${detail.value.file} · ${label(detail.value.prediction.label)}`
})

const isActive = (type: 'example' | 'upload', id: string) =>
  current.value?.type === type && current.value?.id === id

function scrollBottom() {
  nextTick(() => {
    if (chatEl.value) chatEl.value.scrollTop = chatEl.value.scrollHeight
  })
}

function welcome(text: string) {
  messages.value = [{ role: 'assistant', content: text, meta: '模板 · 证据 E1–E6' }]
  scrollBottom()
}

async function selectExample(file: string) {
  current.value = { type: 'example', id: file }
  history.value = []
  detail.value = null
  messages.value = []
  try {
    const { data } = await api.get(`/api/q5/files/${file}`)
    detail.value = data
    welcome(`已加载文件 ${file}。可以问“为什么它是高熵”“有哪些相似案例”或“SHAP 依据是什么”。`)
  } catch (err: any) {
    ElMessage.error('加载文件失败：' + (err?.message || err))
  }
}

function selectUpload(item: any) {
  current.value = { type: 'upload', id: item.id }
  history.value = []
  messages.value = []
  detail.value = {
    file: item.id,
    name: item.name,
    prediction: { label: item.prediction, confidence: item.confidence },
    screening: {
      counts: item.counts,
      total: item.segments,
      entropy_norm: item.entropy_norm,
      margin: item.margin,
      candidates: item.candidates,
    },
    shap: [],
    cases: (item.similar_cases || [])
      .map((c: any) => `${c.file}（${c.label}，${c.sensor}）距离 ${Number(c.distance).toFixed(4)}`)
      .join('\n'),
    report_excerpt: '',
  }
  welcome(`已上传 ${item.name}，预测 ${item.prediction}（${label(item.prediction)}），置信度 ${item.confidence}%。可以问“为什么”“有哪些相似案例”或“生成复核意见”。`)
}

async function handleUpload(options: any) {
  uploading.value = true
  const form = new FormData()
  form.append('file', options.file)
  form.append('sr', String(sr.value))
  form.append('rpm', String(rpm.value))
  try {
    const { data } = await api.post('/api/uploads', form, {
      timeout: 220000,
    })
    uploads.value.unshift(data)
    selectUpload(data)
    ElMessage.success(`预测完成：${data.prediction}（${data.confidence}%）`)
  } catch (err: any) {
    ElMessage.error('上传预测失败：' + (err?.message || err))
  } finally {
    uploading.value = false
  }
}

async function send(text?: string) {
  if (busy.value || !current.value) return
  const content = (text ?? question.value).trim()
  if (!content) return
  question.value = ''
  busy.value = true
  messages.value.push({ role: 'user', content })
  history.value.push({ role: 'user', content })
  scrollBottom()
  try {
    const url = current.value.type === 'upload'
      ? `/api/uploads/${current.value.id}/chat`
      : '/api/q5/chat'
    const { data } = await api.post(url, {
      file: current.value.id,
      question: content,
      history: history.value.slice(-6),
      use_llm: true,
    })
    const tools = (data.tool_calls || []).map((item: any) => item.tool).join(' → ')
    const meta = data.mode === 'llm'
      ? `Qwen · ${tools || '直接回答'} · ${data.citations.join(' ')}`
      : data.mode === 'refuse'
        ? '域外问题 · 已拒答'
        : `模板回退 · ${data.citations.join(' ')}`
    messages.value.push({ role: 'assistant', content: data.answer, meta })
    history.value.push({ role: 'assistant', content: data.answer })
  } catch (err: any) {
    messages.value.push({ role: 'assistant', content: '请求失败：' + (err?.message || err), meta: '系统' })
  } finally {
    busy.value = false
    scrollBottom()
  }
}

onMounted(async () => {
  try {
    const [ex, up] = await Promise.all([
      api.get('/api/q5/files', { params: { demo: true } }),
      api.get('/api/uploads'),
    ])
    examples.value = (ex.data as Q5File[]).slice(0, 5)
    uploads.value = up.data
    const wanted = String(route.query.file || '')
    const target = examples.value.find((item) => item.file === wanted) || examples.value[0]
    if (target) await selectExample(target.file)
  } catch (err: any) {
    ElMessage.error('加载文件列表失败：' + (err?.message || err))
  }
})
</script>

<style scoped>
.q5-layout { display: grid; grid-template-columns: 270px minmax(0, 1fr); padding: 0; overflow: hidden; height: calc(100vh - 140px); }
.file-pane { border-right: 1px solid var(--line); display: flex; flex-direction: column; min-height: 0; }
.pane-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; padding: 12px 12px 6px; font-size: 12px; }
.tiny { font-size: 10px; }
.upload-settings { display: flex; align-items: center; gap: 6px; padding: 0 12px 8px; }
.file-list { overflow-y: auto; padding: 6px 8px 10px; }
.group-label { font-size: 10px; color: var(--muted); padding: 8px 6px 4px; letter-spacing: .5px; }
.file-item { display: flex; gap: 9px; align-items: center; padding: 7px 8px; border-radius: 9px; cursor: pointer; border: 1px solid transparent; }
.file-item:hover { background: #f5f8ff; }
.file-item.active { background: var(--brand-soft); border-color: #b9d2ff; }
.badge { width: 30px; height: 30px; border-radius: 8px; display: grid; place-items: center; background: #edf1f7; font-weight: 700; font-size: 12px; flex: 0 0 auto; }
.upload-badge { background: #e6f4ec; color: #1f8a5b; }
.file-item.active .badge { background: var(--brand); color: #fff; }
.meta { flex: 1; min-width: 0; }
.line { display: flex; justify-content: space-between; gap: 6px; font-size: 11px; align-items: center; }
.ellipsis { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 150px; }
.bar { height: 4px; background: #edf1f7; border-radius: 999px; margin-top: 5px; overflow: hidden; }
.bar i { display: block; height: 100%; background: #7aa7ff; }
.file-item.active .bar i { background: var(--brand); }
.chat-pane { display: flex; flex-direction: column; min-height: 0; }
.summary { display: grid; grid-template-columns: 1.1fr 1fr; gap: 14px; padding: 12px 16px; border-bottom: 1px solid var(--line); }
.summary h3 { margin: 0 0 6px; font-size: 14px; }
.kv { display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 11px; color: var(--muted); }
.kv b { color: var(--ink); }
.chips { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px; }
.chip { border: 1px solid #cfe0ff; background: #f4f8ff; color: #1f5bb5; border-radius: 999px; padding: 3px 8px; font-size: 11px; cursor: pointer; }
.chip:hover { background: #e8f0fe; }
.dist { display: grid; gap: 4px; }
.dist-row { display: grid; grid-template-columns: 30px 1fr 36px; gap: 6px; align-items: center; font-size: 11px; }
.track { height: 6px; background: #edf1f7; border-radius: 999px; overflow: hidden; }
.track i { display: block; height: 100%; background: #5b8def; }
.val { text-align: right; color: var(--muted); }
.chat { flex: 1; overflow-y: auto; padding: 14px 16px; display: flex; flex-direction: column; gap: 10px; }
.msg { display: flex; gap: 8px; max-width: 88%; }
.msg.user { align-self: flex-end; flex-direction: row-reverse; }
.avatar { width: 26px; height: 26px; border-radius: 8px; display: grid; place-items: center; background: #e8eef8; color: #35507a; font-size: 11px; font-weight: 700; flex: 0 0 auto; }
.msg.user .avatar { background: #dcecff; color: #1f5bb5; }
.bubble { background: #f6f8fb; border: 1px solid var(--line); border-radius: 10px; padding: 8px 11px; font-size: 13px; line-height: 1.65; white-space: pre-wrap; word-break: break-word; }
.msg.user .bubble { background: var(--brand); border-color: var(--brand); color: #fff; }
.meta { display: block; margin-top: 5px; font-size: 10px; color: var(--muted); }
.msg.user .meta { color: #dbe9ff; }
.composer { border-top: 1px solid var(--line); padding: 10px 12px; display: flex; gap: 8px; align-items: flex-end; }
.composer textarea { flex: 1; resize: none; border: 1px solid var(--line); border-radius: 9px; padding: 9px 10px; font: inherit; font-size: 13px; min-height: 38px; max-height: 110px; outline: none; }
.composer textarea:focus { border-color: #9dc0ff; box-shadow: 0 0 0 3px #e8f0fe; }
@media (max-width: 1000px) {
  .q5-layout { grid-template-columns: 1fr; height: auto; }
  .file-pane { max-height: 260px; }
  .summary { grid-template-columns: 1fr; }
}
</style>

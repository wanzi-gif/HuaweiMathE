import { createRouter, createWebHashHistory } from 'vue-router'
import Upload from './views/Upload.vue'
import Overview from './views/Overview.vue'
import Diagnosis from './views/Diagnosis.vue'
import Q5Chat from './views/Q5Chat.vue'
import Reports from './views/Reports.vue'
import Jobs from './views/Jobs.vue'

const router = createRouter({
  history: createWebHashHistory(),
  routes: [
    { path: '/', redirect: '/upload' },
    { path: '/upload', component: Upload, meta: { title: '轴承故障诊断' } },
    { path: '/overview', component: Overview, meta: { title: '工作台' } },
    { path: '/diagnosis', component: Diagnosis, meta: { title: '模型评估' } },
    { path: '/q5', component: Q5Chat, meta: { title: '诊断助手' } },
    { path: '/reports', component: Reports, meta: { title: '报告中心' } },
    { path: '/jobs', component: Jobs, meta: { title: '任务中心' } },
  ],
})

export default router

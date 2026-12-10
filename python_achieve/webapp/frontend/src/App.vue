<template>
  <el-container class="shell">
    <el-aside width="220px" class="aside">
      <div class="brand">轴承诊断<span>工作台</span></div>
      <el-menu :default-active="active" router class="menu">
        <el-menu-item index="/upload">工作台</el-menu-item>
        <el-menu-item index="/overview">分析总览</el-menu-item>
        <el-menu-item index="/q5">诊断助手</el-menu-item>
        <el-menu-item index="/reports">报告中心</el-menu-item>
        <el-menu-item index="/jobs">任务中心</el-menu-item>
      </el-menu>
      <div class="aside-secondary">
        <div class="secondary-label">更多</div>
        <router-link
          to="/diagnosis"
          class="secondary-link"
          :class="{ active: route.path === '/diagnosis' }"
        >模型评估</router-link>
      </div>
      <div class="aside-foot">上传分析 · 模型预测 · 证据复核</div>
    </el-aside>
    <el-container>
      <el-header class="header">
        <div class="header-title">{{ title }}</div>
      </el-header>
      <el-main class="main"><router-view /></el-main>
    </el-container>
  </el-container>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import { useRoute } from 'vue-router'

const route = useRoute()
const active = computed(() => route.path)
const title = computed(() => (route.meta.title as string) || '工作台')
</script>

<style scoped>
.shell { height: 100%; }
.aside {
  background: #0f1b2d;
  color: #fff;
  display: flex;
  flex-direction: column;
  padding: 14px 10px;
}
.brand {
  font-size: 16px;
  font-weight: 700;
  letter-spacing: .5px;
  padding: 6px 10px 16px;
}
.brand span { color: #8fb6ff; margin-left: 4px; }
.menu { border-right: 0; background: transparent; }
.menu :deep(.el-menu-item) {
  color: #b9c7da;
  border-radius: 8px;
  margin: 2px 0;
  height: 42px;
}
.menu :deep(.el-menu-item:hover) { background: #172842; color: #fff; }
.menu :deep(.el-menu-item.is-active) { background: #1f6feb; color: #fff; }
.aside-secondary {
  margin-top: 10px;
  padding: 8px 10px;
  border-top: 1px solid #1c2b44;
}
.secondary-label {
  font-size: 10px;
  color: #5f7290;
  letter-spacing: .5px;
  margin-bottom: 4px;
}
.secondary-link {
  display: block;
  padding: 7px 10px;
  border-radius: 7px;
  color: #93a6c0;
  font-size: 12px;
  text-decoration: none;
}
.secondary-link:hover { background: #172842; color: #fff; }
.secondary-link.active { color: #8fb6ff; background: #13233a; }
.aside-foot {
  margin-top: auto;
  padding: 12px 10px;
  font-size: 11px;
  color: #7186a3;
}
.header {
  height: 58px;
  background: #fff;
  border-bottom: 1px solid var(--line);
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0 20px;
}
.header-title { font-size: 15px; font-weight: 600; }
@media (max-width: 680px) {
  .shell { flex-direction: column; }
  .shell > .el-container { min-height: 0; min-width: 0; }
  .aside { width: 100%; padding: 8px; }
  .brand { padding: 4px 8px; }
  .menu { display: flex; overflow-x: auto; }
  .menu :deep(.el-menu-item) { padding: 0 10px; }
  .aside-foot { display: none; }
}
.main { padding: 0; overflow-y: auto; background: var(--bg); }
</style>

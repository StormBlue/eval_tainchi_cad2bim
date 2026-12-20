<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import { date, message, pending, score, useSession, type Submission, type User } from '@/api'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Textarea } from '@/components/ui/textarea'
import { Progress } from '@/components/ui/progress'
import StatusBadge from '@/components/StatusBadge.vue'
import ScoreMatrix from '@/components/ScoreMatrix.vue'
import SubmissionTable from '@/components/SubmissionTable.vue'

const session = useSession()
const ready = ref(false)
const username = ref('')
const loginBusy = ref(false)
const error = ref('')
const info = ref('')
const page = ref('ranking')
const entryId = ref<number | null>(null)
const ranking = ref<Submission[]>([])
const history = ref<Submission[]>([])
const users = ref<User[]>([])
const entry = ref<Submission | null>(null)
const loading = ref(false)
const newUser = ref('')
const file = ref<File | null>(null)
const note = ref('')
const drag = ref(false)
const fileInput = ref<HTMLInputElement | null>(null)
const uploading = ref(false)
const uploaded = ref(0)
let timer: ReturnType<typeof setTimeout> | undefined
let viewGeneration = 0

const nav = computed(() => [
  { id: 'ranking', label: '排行榜', icon: 'chart' },
  { id: 'submit', label: '提交评测', icon: 'upload' },
  { id: 'history', label: '我的提交', icon: 'history' },
  ...(session.user?.admin ? [{ id: 'users', label: '用户管理', icon: 'users' }] : []),
])
const heading = computed(() => page.value === 'detail' ? '评测详情' : nav.value.find(n => n.id === page.value)?.label || '排行榜')
const top = computed(() => ranking.value[0])
const average = computed(() => ranking.value.length ? ranking.value.reduce((sum,x)=>sum+(x.total||0),0)/ranking.value.length : null)

function syncRoute() {
  const route = location.hash.slice(1) || 'ranking'
  const match = /^submission\/(\d+)$/.exec(route)
  if (match) {
    entryId.value = Number(match[1])
    page.value = 'detail'
  } else {
    page.value = ['ranking', 'submit', 'history', 'users'].includes(route) && (route !== 'users' || session.user?.admin) ? route : 'ranking'
    entryId.value = null
  }
  void load()
}
function go(target: string) {
  void session.activity()
  if (location.hash === '#' + target) syncRoute()
  else location.hash = target
}
function open(id: number) { go('submission/' + id) }

async function load() {
  clearTimeout(timer)
  const generation = ++viewGeneration
  error.value = ''
  info.value = ''
  if (!session.user) return
  loading.value = true
  if (page.value === 'detail') entry.value = null
  const selected = page.value
  const id = entryId.value
  const refresh = async (initial: boolean) => {
    if (generation !== viewGeneration || !session.user) return
    let keepPolling = false
    try {
      if (selected === 'ranking') {
        const result = await session.request<Submission[]>('/leaderboard')
        if (generation === viewGeneration) ranking.value = result
      } else if (selected === 'history') {
        const result = await session.request<Submission[]>('/submissions')
        if (generation === viewGeneration) history.value = result
        keepPolling = result.some(pending)
      } else if (selected === 'detail' && id != null) {
        const result = await session.request<Submission>('/submissions/' + id)
        if (generation === viewGeneration) entry.value = result
        keepPolling = pending(result)
      } else if (selected === 'users') {
        const result = await session.request<User[]>('/users')
        if (generation === viewGeneration) users.value = result
      }
      if (generation === viewGeneration) error.value = ''
    } catch (err) {
      if (generation === viewGeneration) error.value = message(err)
      keepPolling = selected === 'detail' && (!entry.value || pending(entry.value)) || selected === 'history' && history.value.some(pending)
    } finally {
      if (generation === viewGeneration) {
        if (initial) loading.value = false
        if (keepPolling && session.user) timer = setTimeout(() => void refresh(false), error.value ? 5000 : 2000)
      }
    }
  }
  await refresh(true)
}
async function login() {
  if (!username.value.trim() || loginBusy.value) return
  loginBusy.value = true
  error.value = ''
  try {
    await session.login(username.value)
    username.value = ''
    syncRoute()
  } catch (err) { error.value = message(err) }
  finally { loginBusy.value = false }
}
async function logout() {
  try { await session.logout() } catch (err) { error.value = message(err) }
}
watch(() => session.user, (user) => {
  if (!user) {
    viewGeneration++
    clearTimeout(timer)
    ranking.value = []; history.value = []; users.value = []; entry.value = null
    file.value = null; note.value = ''; error.value = ''; info.value = ''
  }
})

function selectFile(candidate?: File) {
  error.value = ''
  if (!candidate) return
  if (!candidate.name.toLowerCase().endsWith('.zip')) { error.value = '请选择 ZIP 压缩包'; return }
  if (candidate.size > 100_000_000) { error.value = 'ZIP 文件超过 100 MB'; return }
  file.value = candidate
}
function drop(e: DragEvent) {
  drag.value = false
  if (!e.dataTransfer) return
  if (e.dataTransfer.files.length !== 1) { error.value = '每次只能上传一个 ZIP 文件'; return }
  selectFile(e.dataTransfer.files[0])
}
async function submit() {
  if (!file.value || uploading.value) return
  uploading.value = true
  uploaded.value = 0
  error.value = ''
  try {
    const result = await session.upload(file.value, note.value, n => uploaded.value = n)
    file.value = null
    note.value = ''
    open(result.id)
  } catch (err) { error.value = message(err) }
  finally { uploading.value = false }
}
async function retry() {
  if (!entry.value) return
  try {
    await session.request('/submissions/' + entry.value.id + '/retry', {method:'POST'})
    await load()
  } catch (err) { error.value = message(err) }
}
async function download(item: Submission) {
  error.value = ''
  try {
    const response = await fetch('/api/submissions/' + item.id + '/download', { credentials:'same-origin' })
    if (response.status === 401) { await session.request('/session'); return }
    if (!response.ok) throw new Error('原包不可用或没有下载权限')
    const blob = await response.blob()
    const href = URL.createObjectURL(blob)
    const anchor = document.createElement('a')
    anchor.href = href
    anchor.download = item.filename
    anchor.click()
    setTimeout(()=>URL.revokeObjectURL(href), 1000)
  } catch (err) { error.value = message(err) }
}
async function createUser() {
  if (!newUser.value.trim()) return
  try {
    await session.request('/users', {method:'POST', body: JSON.stringify({username:newUser.value})})
    newUser.value = ''
    await load()
    info.value = '用户已开通'
  } catch (err) { error.value = message(err) }
}
async function toggleUser(user: User) {
  try {
    await session.request('/users/' + user.id, {method:'PATCH',body: JSON.stringify({enabled:!user.enabled})})
    await load()
  } catch (err) { error.value = message(err) }
}
const onActivity = () => { void session.activity() }
onMounted(async () => {
  window.addEventListener('hashchange', syncRoute)
  window.addEventListener('pointerdown', onActivity)
  window.addEventListener('keydown', onActivity)
  await session.restore()
  ready.value = true
  if (session.user) syncRoute()
})
onUnmounted(() => {
  clearTimeout(timer)
  window.removeEventListener('hashchange', syncRoute)
  window.removeEventListener('pointerdown', onActivity)
  window.removeEventListener('keydown', onActivity)
})
</script>

<template>
  <div v-if="!ready" class="launch">CAD2BIM · 正在连接…</div>
  <main v-else-if="!session.user" class="login-layout">
    <section class="login-brand">
      <div class="brand brand-light"><span class="brand-mark"><svg viewBox="0 0 24 24" fill="none"><path d="M4 8 12 3l8 5v8l-8 5-8-5V8Z M4 8l8 5 8-5 M12 13v8" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/></svg></span><div>CAD2BIM <small>TEAM EVALUATION</small></div></div>
      <div class="login-intro"><span class="login-kicker">公开样题 · 团队内部评分</span><h1>CAD2BIM<br>团队在线评分</h1><p>将五道样题的 IFC 模型提交进行独立几何评测，比较四套评分算法，追踪每一次实验的表现。</p><div class="login-metrics"><div><b>05</b><span>公开样题</span></div><div><b>04</b><span>独立算法</span></div><div><b>20</b><span>评分单元</span></div></div></div>
      <span class="login-foot">GHT · KY · ZHJZ · GY</span>
      <div class="brand-grid"></div>
    </section>
    <section class="login-form-wrap">
      <form class="login-form" @submit.prevent="login">
        <div class="mobile-brand">CAD2BIM · 团队评分</div>
        <h2>登录工作台</h2><p>使用团队管理员已开通的用户名。</p>
        <div v-if="session.notice" class="notice-box">{{ session.notice }}</div>
        <div v-if="error" class="error-box">{{ error }}</div>
        <label for="username">用户名</label>
        <Input id="username" v-model="username" placeholder="请输入用户名" autocomplete="username" :disabled="loginBusy" />
        <Button type="submit" class="primary-button" :disabled="!username.trim() || loginBusy">{{ loginBusy ? '登录中…' : '进入工作台' }} <span>→</span></Button>
        <small>如需开通账号，请联系团队管理员。</small>
      </form>
    </section>
  </main>
  <div v-else class="app-shell">
    <aside class="sidebar">
      <div class="brand"><span class="brand-mark"><svg viewBox="0 0 24 24" fill="none"><path d="M4 8 12 3l8 5v8l-8 5-8-5V8Z M4 8l8 5 8-5 M12 13v8" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/></svg></span><div>CAD2BIM <small>团队评分</small></div></div>
      <div class="workspace-label">工作台</div>
      <nav>
        <button v-for="item in nav" :key="item.id" :class="{ active: page===item.id || (page==='detail' && item.id==='history') }" @click="go(item.id)">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">
            <path v-if="item.icon==='chart'" d="M4 19h16M6 15v-4h3v4m2 0V5h3v10m2 0V8h3v7"/>
            <path v-else-if="item.icon==='upload'" d="M12 16V4m-5 5 5-5 5 5M4 16v4h16v-4"/>
            <path v-else-if="item.icon==='history'" d="M4 5h16v15H4zM8 9h8m-8 4h8m-8 4h5"/>
            <path v-else d="M16 20v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2m6-9a3 3 0 1 0 0-6 3 3 0 0 0 0 6m7 3a4 4 0 0 1 3 4v2m-3-14a3 3 0 0 1 0 5"/>
          </svg>{{ item.label }}
        </button>
      </nav>
      <div class="sidebar-footer"><div class="sample-label"><span></span> 公开样题</div><p>5 题 · 4 套评分器<br>团队内部评分</p></div>
    </aside>
    <div class="workspace">
      <header class="topbar"><div class="breadcrumb">工作台 <span>/</span> {{ heading }}</div><div class="account"><span class="avatar">{{ session.user.username[0]?.toUpperCase() }}</span><div><b>{{ session.user.username }}</b><small>{{ session.user.admin ? '管理员' : '团队成员' }}</small></div><button class="text-button logout" @click="logout">退出</button></div></header>
      <main class="content">
        <div v-if="error" class="error-box" role="alert">{{ error }}</div><div v-if="info" class="notice-box">{{ info }}</div>
        <template v-if="page==='ranking'">
          <div class="page-heading"><div><h1>排行榜</h1><p>公开样题的综合评分排名，实时展示前 10 次已完成提交。</p></div><Button class="primary-button" @click="go('submit')">＋ 提交评测</Button></div>
          <div class="metrics-grid"><div class="metric"><span>最高综合分</span><strong>{{ score(top?.total) }}<small v-if="top"> / 100</small></strong><p>{{ top ? '领先提交 · '+top.username : '等待首个评测结果' }}</p></div><div class="metric"><span>榜单平均分</span><strong>{{ score(average) }}</strong><p>当前上榜提交的综合均分</p></div><div class="metric"><span>当前榜位</span><strong>{{ ranking.length }}<small> / 10</small></strong><p>同一成员可占多个榜位</p></div></div>
          <section class="panel"><div class="panel-heading"><div><h2>综合成绩榜</h2><p>20 个主分等权平均，同分按提交时间排序。</p></div><Button variant="outline" size="sm" @click="load">刷新</Button></div><div v-if="loading" class="empty-state">加载中…</div><SubmissionTable v-else :items="ranking" ranking @open="open" @download="download"/></section>
        </template>
        <template v-else-if="page==='history'">
          <div class="page-heading"><div><h1>我的提交</h1><p>最近 10 次已结束提交与额外保留的在榜记录。</p></div><Button class="primary-button" @click="go('submit')">＋ 新建评测</Button></div>
          <section class="panel"><div class="panel-heading"><div><h2>提交记录</h2><p>{{ history.length }} 条保留记录</p></div><Button variant="outline" size="sm" @click="load">刷新</Button></div><div v-if="loading" class="empty-state">加载中…</div><SubmissionTable v-else :items="history" @open="open" @download="download"/></section>
        </template>
        <template v-else-if="page==='submit'">
          <div class="page-heading"><div><h1>提交评测</h1><p>上传五道公开样题的 IFC 预测成果，一次运行四套评分器。</p></div></div>
          <div class="submit-grid">
            <form class="panel upload-panel" @submit.prevent="submit">
              <div class="panel-heading"><div><h2>上传压缩包</h2><p>单个 ZIP，最大 100 MB。</p></div></div>
              <div class="upload-zone" :class="{ dragging: drag, chosen: file }" @dragover.prevent="drag=true" @dragleave.prevent="drag=false" @drop.prevent="drop" @click="!uploading && fileInput?.click()" @keydown.enter.prevent="fileInput?.click()" tabindex="0" role="button" aria-label="选择 ZIP 压缩包">
                <input ref="fileInput" type="file" accept=".zip,application/zip" hidden :disabled="uploading" @change="selectFile(($event.target as HTMLInputElement).files?.[0]); ($event.target as HTMLInputElement).value=''"/>
                <span class="upload-icon">↑</span><b>{{ file ? file.name : '拖拽 ZIP 文件到此处' }}</b><span>{{ file ? (file.size/1e6).toFixed(2)+' MB · 点击更换' : '或点击选择文件' }}</span>
              </div>
              <label for="note">实验备注 <span class="muted">（可选）</span></label><Textarea id="note" v-model="note" maxlength="2000" rows="4" placeholder="例如：模型版本、提取策略、参数变更…" :disabled="uploading"/>
              <p class="field-help">提交上榜后，备注将对团队成员可见。{{ note.length }} / 2000</p>
              <div v-if="uploading" class="upload-progress"><Progress :model-value="uploaded"/><span>{{ uploaded===100 ? '正在校验压缩包…' : '上传中 '+uploaded+'%' }}</span></div>
              <Button type="submit" class="primary-button" :disabled="!file || uploading">{{ uploading ? '提交中…' : '提交并开始评测' }} <span>→</span></Button>
            </form>
            <section class="panel rules-panel"><div class="panel-heading"><div><h2>压缩包要求</h2><p>必须包含以下五个文件，直接位于 ZIP 根目录。</p></div></div>
              <div class="file-list"><div v-for="q in ['001','002','003','004','005']" :key="q"><span class="file-icon">▧</span><code>{{ q }}.ifc</code><span>必需</span></div></div>
              <div class="rules"><p>支持 IFC2X3 和 IFC4，可在同一个压缩包中混用。</p><p>提交后任务将进入持久队列，可关闭页面并从「我的提交」恢复进度。</p></div>
            </section>
          </div>
        </template>
        <template v-else-if="page==='detail'">
          <button class="text-button back-link" @click="go('history')">← 返回我的提交</button>
          <div v-if="loading && !entry" class="empty-state">正在加载评测详情…</div>
          <template v-else-if="entry">
            <div class="page-heading"><div><div class="detail-title"><h1>评测 #{{ entry.id }}</h1><StatusBadge :status="entry.status"/></div><p>{{ entry.username }} · {{ date(entry.created_at) }} · {{ entry.filename }}</p></div><Button variant="outline" @click="download(entry)">↓ 下载原包</Button></div>
            <div class="detail-overview"><div class="panel score-overview"><span>综合分</span><strong>{{ score(entry.total) }}<small> / 100</small></strong><p>{{ entry.total==null?'全部 20 个评分单元完成后结算':'20 个主分等权平均' }}</p></div><div class="panel progress-overview"><div><h2>评测进度</h2><b>{{ entry.progress }}/20（{{ entry.progress*5 }}%）</b></div><Progress :model-value="entry.progress*5"/><p>{{ entry.status==='running' ? (entry.current_question || '准备中')+' · '+(entry.current_algorithm || '等待评分器') : entry.status==='queued' ? '正在等待评分资源，可关闭当前页面。' : entry.status==='completed' ? '所有评分单元已完成' : '本次评测未完成，可在失败原因处重试。' }}</p></div></div>
            <div v-if="entry.note" class="panel note-panel"><b>实验备注</b><p>{{ entry.note }}</p></div>
            <div v-if="entry.error" class="error-box error-with-action"><span>{{ entry.error }}</span><Button v-if="entry.can_retry" variant="outline" size="sm" @click="retry">重试评测</Button></div>
            <ScoreMatrix :key="entry.id" :submission="entry"/>
          </template>
        </template>
        <template v-else-if="page==='users' && session.user.admin">
          <div class="page-heading"><div><h1>用户管理</h1><p>开通团队账号，管理成员登录权限。</p></div></div>
          <section class="panel"><div class="panel-heading"><div><h2>开通新账号</h2><p>成员凭用户名登录，用户名区分大小写。</p></div></div><form class="create-user-form" @submit.prevent="createUser"><Input v-model="newUser" placeholder="输入新用户名" maxlength="80"/><Button class="primary-button" type="submit" :disabled="!newUser.trim()">开通账号</Button></form></section>
          <section class="panel users-panel"><div class="panel-heading"><div><h2>团队成员</h2><p>{{ users.length }} 个账号</p></div></div><div class="table-scroll"><table class="data-table"><thead><tr><th>用户名</th><th>角色</th><th>状态</th><th>操作</th></tr></thead><tbody><tr v-for="user in users" :key="user.id"><td><b>{{ user.username }}</b></td><td>{{ user.admin?'管理员':'成员' }}</td><td><span class="status-badge" :data-status="user.enabled?'completed':'failed'"><i></i>{{ user.enabled?'已启用':'已停用' }}</span></td><td><Button v-if="!user.admin" variant="outline" size="sm" @click="toggleUser(user)">{{ user.enabled?'停用':'启用' }}</Button><span v-else class="muted">—</span></td></tr></tbody></table></div></section>
        </template>
      </main>
      <footer class="app-footer">CAD2BIM · 公开样题团队评分 <span>GHT / KY / ZHJZ / GY</span></footer>
    </div>
  </div>
</template>

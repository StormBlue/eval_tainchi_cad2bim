import { defineStore } from 'pinia'
import { ref } from 'vue'

export type User = { id: number; username: string; admin: boolean; enabled: boolean }
export type Category = {
  status: string; precision: number | null; recall: number | null; f1: number | null
  [key: string]: unknown
}
export type Mode = { score: number; categories: Record<string, Category>; diagnosis?: Record<string, unknown> }
export type Result = { question: string; algorithm: string; version: string; score: number; valid: boolean; reason?: string; parameters: Record<string, unknown>; modes: Record<string, Mode>; raw: Record<string, unknown>; elapsed_seconds?: number }
export type Submission = {
  id: number; username: string; filename: string; note: string; created_at: number
  status: 'queued' | 'running' | 'completed' | 'failed'; total: number | null
  progress: number; current_question: string | null; current_algorithm: string | null
  error: string | null; in_rank: boolean; extra_retained: boolean; can_retry?: boolean
  summary: { total: number | null; algorithms: Record<string, number | null>; questions: Record<string, number | null> }
  results?: Result[]
}
export const questions = ['001', '002', '003', '004', '005']
export const algorithms = ['GHT', 'KY', 'ZHJZ', 'GY']
export const statuses = { queued: '排队中', running: '评分中', completed: '已完成', failed: '失败' }
export const categoryNames: Record<string, string> = { beam: '梁', slab: '板 / 基础 / 屋面', column: '柱', wall: '墙', door: '门', window: '窗 / 幕墙', stair: '楼梯', railing: '栏杆' }
export const pending = (s: Submission) => s.status === 'queued' || s.status === 'running'
export const score = (x: number | null | undefined) => x == null ? '—' : x.toFixed(2)
export const percent = (x: number | null | undefined) => x == null ? '—' : (x * 100).toFixed(2) + '%'
export const date = (t: number) => new Date(t * 1000).toLocaleString('zh-CN', { hour12: false })
export const message = (error: unknown) => error instanceof Error ? error.message : '操作失败，请重试'

export const useSession = defineStore('session', () => {
  const user = ref<User | null>(null)
  const notice = ref('')
  let generation = 0
  let lastActivity = 0
  let refreshing = false

  function expire() {
    generation++
    if (user.value) notice.value = '会话已失效，请重新登录。'
    user.value = null
  }

  async function request<T>(path: string, options: RequestInit = {}, silent = false): Promise<T> {
    const current = generation
    let res: Response
    try {
      res = await fetch('/api' + path, {
        ...options,
        headers: { ...(options.body ? { 'Content-Type': 'application/json' } : {}), ...options.headers },
        credentials: 'same-origin',
      })
    } catch {
      throw new Error('网络连接失败，请稍后重试')
    }
    const data = await res.json().catch(() => ({}))
    if (res.status === 401 && !silent && current === generation) expire()
    if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : '请求失败，请重试')
    return data as T
  }

  async function restore() {
    try { user.value = await request<User>('/session', {}, true) } catch { user.value = null }
  }
  async function login(username: string) {
    const newUser = await request<User>('/login', { method: 'POST', body: JSON.stringify({ username }) }, true)
    generation++
    user.value = newUser
    notice.value = ''
    lastActivity = Date.now()
  }
  async function logout() {
    await request('/logout', { method: 'POST' })
    generation++
    user.value = null
    notice.value = ''
  }
  async function activity() {
    if (!user.value || refreshing || Date.now() - lastActivity < 60_000) return
    const current = generation
    refreshing = true
    try {
      await request<User>('/session/refresh', { method: 'POST' })
      if (generation === current) lastActivity = Date.now()
    } catch { /* 失效由统一接口处理，弱网时下一次活动继续尝试 */ }
    finally { refreshing = false }
  }

  async function upload(file: File, note: string, update: (n: number) => void): Promise<{ id: number }> {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest()
      const form = new FormData()
      form.append('file', file)
      form.append('note', note)
      const current = generation
      xhr.open('POST', '/api/submissions')
      xhr.upload.onprogress = e => { if (e.lengthComputable) update(Math.round(e.loaded / e.total * 100)) }
      xhr.onload = () => {
        let data: { id: number; detail?: string }
        try { data = JSON.parse(xhr.responseText) } catch { reject(new Error('上传失败，请重试')); return }
        if (xhr.status === 401 && current === generation) expire()
        if (xhr.status >= 200 && xhr.status < 300) resolve(data)
        else reject(new Error(data.detail || '上传失败，请重试'))
      }
      xhr.onerror = () => reject(new Error('连接中断，请重新选择文件上传'))
      xhr.send(form)
    })
  }

  return { user, notice, request, restore, login, logout, activity, upload }
})

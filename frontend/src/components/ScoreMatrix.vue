<script setup lang="ts">
import { computed, ref } from 'vue'
import { algorithms, categoryNames, percent, questions, score, type Submission, type Result } from '@/api'

const props = defineProps<{ submission: Submission }>()
const selected = ref('')
const index = computed(() => new Map((props.submission.results || []).map(x => [x.question + x.algorithm, x])))
const current = computed(() => index.value.get(selected.value))
function pick(q: string, a: string) {
  const key = q + a
  selected.value = selected.value === key ? '' : key
}
function state(r: Result) {
  return r.valid ? '' : '无效'
}
function categoryStatus(status: string) {
  return ({ not_applicable: '不参与', missing: '缺失', fabricated: '多出', hallucinated: '多出', scored: '已评分', evaluated: '已评分' } as Record<string, string>)[status] || status
}
</script>
<template>
  <div class="panel matrix-panel">
    <div class="panel-heading"><div><h2>成绩矩阵</h2><p>点击已完成的单元格，查看分类指标与对照模式。</p></div><span class="quiet-tag">{{ submission.progress }} / 20</span></div>
    <div class="table-scroll">
      <table class="data-table matrix">
        <thead><tr><th>题号</th><th v-for="a in algorithms" :key="a">{{ a }}</th><th>单题平均</th></tr></thead>
        <tbody>
          <tr v-for="q in questions" :key="q">
            <th>{{ q }}</th>
            <td v-for="a in algorithms" :key="a">
              <button v-if="index.has(q+a)" class="score-cell" :class="{ chosen: selected === q+a }" @click="pick(q,a)" :aria-expanded="selected===q+a">
                <b>{{ score(index.get(q+a)?.score) }}</b><small v-if="state(index.get(q+a)!)">{{ state(index.get(q+a)!) }}</small>
              </button>
              <span v-else-if="submission.current_question===q && submission.current_algorithm===a && submission.status==='running'" class="processing">评分中…</span>
              <span v-else class="muted">待评分</span>
            </td>
            <td class="average">{{ score(submission.summary.questions[q]) }}</td>
          </tr>
          <tr class="matrix-total"><th>五题均分</th><td v-for="a in algorithms" :key="a">{{ score(submission.summary.algorithms[a]) }}</td><td>{{ score(submission.total) }}</td></tr>
        </tbody>
      </table>
    </div>
    <div v-if="current" class="cell-detail">
      <div class="panel-heading"><div><h3>{{ current.question }} · {{ current.algorithm }} 明细</h3><p>主分 {{ score(current.score) }} · 版本 {{ current.version }}</p></div><button class="text-button" @click="selected=''">收起</button></div>
      <p v-if="!current.valid" class="error-box">{{ current.reason || '此评分器判定模型无效' }}</p>
      <div class="mode-cards">
        <div v-for="(mode, name) in current.modes" :key="name" class="mode-card"><span>{{ name }}</span><strong>{{ score(mode.score) }}</strong></div>
      </div>
      <div v-for="(mode, name) in current.modes" :key="name" class="mode-section">
        <template v-if="Object.keys(mode.categories).length">
          <h4>{{ name }} · 构件分类</h4>
          <div class="table-scroll">
            <table class="data-table category-table">
              <thead><tr><th>构件类别</th><th>状态</th><th>精确率</th><th>召回率</th><th>F1</th><th>预测 / 参考数量</th></tr></thead>
              <tbody><tr v-for="(cat, catKey) in mode.categories" :key="catKey">
                <td>{{ categoryNames[String(catKey)] || catKey }}</td>
                <td><span class="muted">{{ categoryStatus(cat.status) }}</span></td>
                <td>{{ percent(cat.precision) }}</td><td>{{ percent(cat.recall) }}</td><td>{{ percent(cat.f1) }}</td>
                <td>{{ cat.pred_points ?? cat.n_pred ?? cat.pred_pts ?? cat.pred_cnt ?? '—' }} / {{ cat.ref_points ?? cat.n_ref ?? cat.ref_pts ?? cat.ref_cnt ?? '—' }}</td>
              </tr></tbody>
            </table>
          </div>
          <details v-if="mode.diagnosis || Object.values(mode.categories).some(c=>c.diagnostics)" class="raw-detail">
            <summary>空间误差诊断</summary><pre>{{ JSON.stringify(mode.diagnosis || Object.fromEntries(Object.entries(mode.categories).map(([k,v])=>[categoryNames[k],v.diagnostics])), null, 2) }}</pre>
          </details>
        </template>
      </div>
      <details class="raw-detail"><summary>运行参数与原始结果</summary><pre>{{ JSON.stringify({ parameters: current.parameters, elapsed_seconds: current.elapsed_seconds, result: current.raw }, null, 2) }}</pre></details>
    </div>
  </div>
</template>

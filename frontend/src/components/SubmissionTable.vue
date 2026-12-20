<script setup lang="ts">
import { algorithms, date, score, type Submission } from '@/api'
import StatusBadge from './StatusBadge.vue'
defineProps<{ items: Submission[]; ranking?: boolean }>()
defineEmits<{ open: [id: number]; download: [entry: Submission] }>()
</script>
<template>
  <div v-if="!items.length" class="empty-state">
    <div class="empty-symbol">▤</div>
    <h3>{{ ranking ? '暂无已完成评测' : '暂无提交记录' }}</h3>
    <p>{{ ranking ? '完成一次五题评测后，成绩会自动参与排名。' : '提交 ZIP 后，可在此查看评分进度和历史结果。' }}</p>
  </div>
  <div v-else class="table-scroll">
    <table class="data-table submission-table">
      <thead><tr><th>{{ ranking ? '排名' : '编号' }}</th><th>{{ ranking ? '提交人 / 实验备注' : '文件 / 实验备注' }}</th><th v-if="!ranking">状态</th><th>综合分</th><th v-for="a in algorithms" :key="a">{{ a }}</th><th>提交时间</th><th>操作</th></tr></thead>
      <tbody>
        <tr v-for="(entry, i) in items" :key="entry.id">
          <td><span v-if="ranking" class="rank-number" :class="{ top: i<3 }">{{ i+1 }}</span><span v-else class="mono">#{{ entry.id }}</span></td>
          <td class="submission-name"><b>{{ ranking ? entry.username : entry.filename }}</b><span v-if="entry.note" class="note-text">{{ entry.note }}</span><span v-else class="muted note-text">暂无备注</span><span v-if="!ranking && entry.in_rank" class="rank-label">{{ entry.extra_retained ? '在榜 · 额外保留' : '在榜' }}</span></td>
          <td v-if="!ranking"><StatusBadge :status="entry.status" /><small v-if="entry.status==='running'" class="progress-inline">{{ entry.progress }}/20</small></td>
          <td class="total-cell">{{ score(entry.total) }}</td>
          <td v-for="a in algorithms" :key="a" class="numeric">{{ score(entry.summary.algorithms[a]) }}</td>
          <td class="date-cell">{{ date(entry.created_at) }}</td>
          <td><div class="row-actions"><button class="text-button" @click="$emit('open',entry.id)">详情</button><button class="text-button" @click="$emit('download',entry)">下载</button></div></td>
        </tr>
      </tbody>
    </table>
  </div>
</template>

<script setup lang="ts">
import { statuses, type Submission } from '@/api'
defineProps<{ status: Submission['status'] }>()
</script>
<template>
  <span class="status-badge" :data-status="status"><i></i>{{ statuses[status] }}</span>
</template>

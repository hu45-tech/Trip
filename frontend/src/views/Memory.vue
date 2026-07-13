<template>
  <main class="memory-page">
    <div class="memory-backdrop" aria-hidden="true"></div>

    <header class="memory-hero">
      <nav class="memory-topbar">
        <button class="memory-brand" type="button" @click="router.push('/')">
          <span>M</span>
          <div>
            <strong>MODERN JOURNEY</strong>
            <small>MEMORY JOURNAL</small>
          </div>
        </button>
        <button class="memory-back" type="button" @click="goBack">← 返回行程</button>
      </nav>

      <div class="memory-intro">
        <div>
          <span class="memory-kicker">YOUR TRAVEL MEMORY / PERSONAL</span>
          <h1>我的旅行记忆</h1>
          <p>查看系统记住了什么、为什么记住，并随时修正不准确的理解。</p>
        </div>
        <div class="profile-note">
          <span>系统目前这样了解你</span>
          <p>{{ overview?.profile_summary || '正在整理你的旅行偏好…' }}</p>
          <small v-if="overview?.profile_updated_at">更新于 {{ formatDate(overview.profile_updated_at) }}</small>
        </div>
      </div>

      <div class="memory-stats">
        <article>
          <strong>{{ overview?.counts.active || 0 }}</strong>
          <span>已记住</span>
        </article>
        <article>
          <strong>{{ overview?.counts.candidate || 0 }}</strong>
          <span>待你确认</span>
        </article>
        <article>
          <strong>{{ overview?.counts.route_experience || 0 }}</strong>
          <span>旅行经验</span>
        </article>
        <article>
          <strong>{{ overview?.counts.suppressed || 0 }}</strong>
          <span>已停用</span>
        </article>
      </div>
    </header>

    <section class="memory-shell">
      <div class="memory-toolbar">
        <div class="category-tabs" role="tablist" aria-label="记忆分类">
          <button
            v-for="option in categoryOptions"
            :key="option.value"
            type="button"
            :class="{ active: categoryFilter === option.value }"
            @click="setCategory(option.value)"
          >
            {{ option.label }}
          </button>
        </div>
        <a-select v-model:value="statusFilter" class="status-filter" @change="loadMemories">
          <a-select-option value="">全部状态</a-select-option>
          <a-select-option value="active">已记住</a-select-option>
          <a-select-option value="candidate">待确认</a-select-option>
          <a-select-option value="suppressed">已停用</a-select-option>
          <a-select-option value="expired">已过期</a-select-option>
        </a-select>
      </div>

      <div class="memory-workspace">
        <section class="memory-list-panel" aria-label="记忆列表">
          <a-spin :spinning="loading">
            <div v-if="memories.length" class="memory-list">
              <article
                v-for="item in memories"
                :key="item.id"
                class="memory-card"
                :class="[
                  `status-${item.lifecycle_status}`,
                  { selected: selectedMemory?.id === item.id }
                ]"
                tabindex="0"
                @click="selectMemory(item.id)"
                @keydown.enter="selectMemory(item.id)"
              >
                <div class="memory-card-heading">
                  <span class="memory-category">{{ item.category_label }}</span>
                  <span class="memory-status">{{ item.status_label }}</span>
                </div>
                <p>{{ item.content }}</p>
                <div class="memory-meta">
                  <span>{{ item.confidence_label }}</span>
                  <span>{{ item.evidence_count }} 条依据</span>
                  <span>{{ item.scope_label }}</span>
                </div>
                <div class="memory-card-actions" @click.stop>
                  <button v-if="item.can_confirm" type="button" @click="handleConfirm(item)">确认正确</button>
                  <button v-if="item.can_correct" type="button" @click="openCorrection(item)">修正</button>
                  <button v-if="item.can_restore" type="button" @click="handleRestore(item)">恢复</button>
                  <button v-if="item.can_delete" class="danger" type="button" @click="handleDelete(item)">不再使用</button>
                </div>
              </article>
            </div>
            <a-empty v-else-if="!loading" description="当前筛选下还没有记忆">
              <template #image><div class="memory-empty-mark">○</div></template>
            </a-empty>
          </a-spin>
        </section>

        <aside class="memory-detail-panel">
          <a-spin :spinning="detailLoading">
            <template v-if="selectedMemory">
              <div class="detail-heading">
                <span>{{ selectedMemory.category_label }}</span>
                <strong>{{ selectedMemory.status_label }}</strong>
              </div>
              <h2>{{ selectedMemory.content }}</h2>
              <div class="detail-facts">
                <span>{{ selectedMemory.source_label }}</span>
                <span>{{ selectedMemory.scope_label }}</span>
                <span>{{ selectedMemory.confidence_label }}</span>
              </div>

              <section class="evidence-section">
                <div class="section-title">
                  <span>WHY IT REMEMBERS</span>
                  <h3>为什么会记住这件事？</h3>
                </div>
                <div v-if="selectedMemory.evidence.length" class="evidence-timeline">
                  <article v-for="evidence in selectedMemory.evidence" :key="evidence.episode_id">
                    <time>{{ formatDate(evidence.occurred_at) }}</time>
                    <strong>{{ evidence.city || '旅行记录' }}</strong>
                    <p>{{ evidence.reason }}</p>
                  </article>
                </div>
                <p v-else class="muted-copy">这是一条旧记忆，暂时没有完整的来源说明。</p>
              </section>

              <section class="history-section">
                <div class="section-title">
                  <span>CHANGE LOG</span>
                  <h3>记录变化</h3>
                </div>
                <div v-if="selectedMemory.timeline.length" class="history-list">
                  <div v-for="event in selectedMemory.timeline" :key="event.event_id">
                    <span :class="`polarity-${event.polarity}`"></span>
                    <div>
                      <strong>{{ event.label }}</strong>
                      <small>{{ formatDateTime(event.occurred_at) }} · {{ event.source }}</small>
                    </div>
                  </div>
                </div>
                <p v-else class="muted-copy">暂无额外变化记录。</p>
              </section>
            </template>
            <div v-else class="detail-placeholder">
              <span>✦</span>
              <p>选择一条记忆，查看它的来源和变化。</p>
            </div>
          </a-spin>
        </aside>
      </div>
    </section>

    <a-modal
      v-model:open="correctionOpen"
      title="修正这条记忆"
      ok-text="保存修正"
      cancel-text="取消"
      :confirm-loading="operationLoading"
      @ok="submitCorrection"
    >
      <div class="correction-form">
        <label>系统当前认为</label>
        <p>{{ correctionTarget?.content }}</p>
        <label for="corrected-memory">实际情况</label>
        <a-textarea
          id="corrected-memory"
          v-model:value="correctionText"
          :rows="4"
          :maxlength="1000"
          show-count
          placeholder="例如：我更偏好舒适型酒店，而不是青年旅舍"
        />
        <label>适用场景</label>
        <a-select v-model:value="correctionScope">
          <a-select-option value="所有旅行">所有旅行</a-select-option>
          <a-select-option value="亲子旅行">亲子旅行</a-select-option>
          <a-select-option value="独自旅行">独自旅行</a-select-option>
          <a-select-option value="商务旅行">商务旅行</a-select-option>
        </a-select>
        <small>旧记录会被保留但停止使用，修正后的内容会作为你的明确偏好立即生效。</small>
      </div>
    </a-modal>
  </main>
</template>

<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { useRouter } from 'vue-router'
import { message, Modal } from 'ant-design-vue'
import {
  confirmMemory,
  correctMemory,
  deleteMemory,
  getMemories,
  getMemoryDetail,
  getMemoryOverview,
  restoreMemory
} from '@/services/api'
import type { MemoryCategory, MemoryDetail, MemoryOverview, UserMemory } from '@/types'

const router = useRouter()
const overview = ref<MemoryOverview | null>(null)
const memories = ref<UserMemory[]>([])
const selectedMemory = ref<MemoryDetail | null>(null)
const loading = ref(false)
const detailLoading = ref(false)
const operationLoading = ref(false)
const categoryFilter = ref<MemoryCategory | ''>('')
const statusFilter = ref('')
const correctionOpen = ref(false)
const correctionTarget = ref<UserMemory | null>(null)
const correctionText = ref('')
const correctionScope = ref('所有旅行')

const categoryOptions: Array<{ value: MemoryCategory | ''; label: string }> = [
  { value: '', label: '全部记忆' },
  { value: 'hard_constraint', label: '必须遵守' },
  { value: 'soft_preference', label: '我的偏好' },
  { value: 'contextual_experience', label: '旅行经验' }
]

onMounted(async () => {
  await loadAll()
})

const loadAll = async (preferredMemoryId?: string) => {
  loading.value = true
  try {
    const [overviewResponse, listResponse] = await Promise.all([
      getMemoryOverview(),
      getMemories({
        status: statusFilter.value || undefined,
        category: categoryFilter.value || undefined,
        limit: 100
      })
    ])
    overview.value = overviewResponse.data
    memories.value = listResponse.items
    const nextId = preferredMemoryId && memories.value.some(item => item.id === preferredMemoryId)
      ? preferredMemoryId
      : selectedMemory.value && memories.value.some(item => item.id === selectedMemory.value?.id)
        ? selectedMemory.value.id
        : memories.value[0]?.id
    if (nextId) {
      await selectMemory(nextId)
    } else {
      selectedMemory.value = null
    }
  } catch (error: any) {
    message.error(error.message || '记忆加载失败')
  } finally {
    loading.value = false
  }
}

const loadMemories = async () => {
  await loadAll()
}

const setCategory = async (category: MemoryCategory | '') => {
  categoryFilter.value = category
  await loadAll()
}

const selectMemory = async (memoryId: string) => {
  detailLoading.value = true
  try {
    const response = await getMemoryDetail(memoryId)
    selectedMemory.value = response.data
  } catch (error: any) {
    message.error(error.message || '记忆详情加载失败')
  } finally {
    detailLoading.value = false
  }
}

const handleConfirm = async (item: UserMemory) => {
  operationLoading.value = true
  try {
    const response = await confirmMemory(item.id)
    message.success(response.message)
    await loadAll(response.memory_id)
  } catch (error: any) {
    message.error(error.message || '确认失败')
  } finally {
    operationLoading.value = false
  }
}

const openCorrection = (item: UserMemory) => {
  correctionTarget.value = item
  correctionText.value = item.content
  correctionScope.value = item.scope_label === '所有旅行' ? '所有旅行' : item.scope_label
  correctionOpen.value = true
}

const submitCorrection = async () => {
  if (!correctionTarget.value || !correctionText.value.trim()) {
    message.warning('请填写正确的记忆内容')
    return
  }
  operationLoading.value = true
  try {
    const response = await correctMemory(correctionTarget.value.id, {
      content: correctionText.value.trim(),
      scope: correctionScope.value
    })
    correctionOpen.value = false
    message.success(response.message)
    await loadAll(response.memory_id)
  } catch (error: any) {
    message.error(error.message || '修正失败')
  } finally {
    operationLoading.value = false
  }
}

const handleDelete = (item: UserMemory) => {
  Modal.confirm({
    title: '不再使用这条记忆？',
    content: '它会停止参与后续规划，但历史来源仍会保留，并且之后可以恢复。',
    okText: '确认停用',
    cancelText: '取消',
    okType: 'danger',
    async onOk() {
      try {
        const response = await deleteMemory(item.id)
        message.success(response.message)
        await loadAll(item.id)
      } catch (error: any) {
        message.error(error.message || '停用失败')
      }
    }
  })
}

const handleRestore = async (item: UserMemory) => {
  operationLoading.value = true
  try {
    const response = await restoreMemory(item.id)
    message.success(response.message)
    await loadAll(response.memory_id)
  } catch (error: any) {
    message.error(error.message || '恢复失败')
  } finally {
    operationLoading.value = false
  }
}

const goBack = () => {
  router.back()
}

const formatDate = (value: string): string => {
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? value : date.toLocaleDateString('zh-CN')
}

const formatDateTime = (value: string): string => {
  const date = new Date(value)
  return Number.isNaN(date.getTime())
    ? value
    : date.toLocaleString('zh-CN', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' })
}
</script>

<style scoped>
@import '../styles/memory-refined.css';
</style>

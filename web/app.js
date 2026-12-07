import { createApiClient } from "./core/api-client.js";
import { showIndexFuturesPage } from "./core/index-futures.js?v=20261115-retained-v3";
import {
  escapeHtml,
  fmtMoney,
  fmtNumber,
  fmtPct,
  fmtPrice,
  fmtRange,
  fmtRate,
  fmtWeight,
  sortT1ScenarioRows,
} from "./core/formatters.js";

const DEFAULT_WORKSPACE_PAGE = "similar";
const WORKSPACE_PAGE_BY_HASH = {
  "#futures": "futures",
  "#reviews": "reviews",
  "#plans": "plans",
  "#similar": "similar",
  "#chan": "chan",
  "#long": "long",
  "#byd": "byd",
  "#transition": "byd",
  "#cb-allotment": "cbAllotment",
  "#cb": "cb",
  "#short": "short",
};
const workspacePageFromHash = (hash) => WORKSPACE_PAGE_BY_HASH[hash] || DEFAULT_WORKSPACE_PAGE;

const state = {
  payload: null,
  activePage: workspacePageFromHash(window.location.hash),
  selectedStrategies: new Set(),
  selectedSymbol: null,
  query: "",
  signalDate: "",
  userSelectedSignalDate: false,
  calendar: null,
  calendarOpen: false,
  calendarMonth: "",
  refreshPollId: null,
  latestRefreshStatus: null,
  longPayload: null,
  longVariant: "tea",
  longLoading: false,
  longError: "",
  longSort: { key: null, direction: "desc" },
  chanPayload: null,
  chanLoading: false,
  chanSelectedSymbol: null,
  bydPayload: null,
  bydLoading: false,
  transitionStrategy: "return",
  transitionDrafts: {},
  transitionError: "",
  cbPayload: null,
  cbLoading: false,
  selectedCbStrategy: null,
  selectedCbCode: null,
  cbAllotmentPayload: null,
  cbAllotmentLoading: false,
  cbAllotmentError: "",
  cbAllotmentSort: null,
  cbAllotmentStatusFilters: new Set(),
  similarPayload: null,
  similarLoading: false,
  similarError: "",
  similarSelectedSymbol: null,
  similarTriggeredAlertsOnly: false,
  similarRefreshPromise: null,
  similarScoreRefreshPromise: null,
  similarScoreRefreshPending: false,
  similarAutoRefreshTimer: null,
  similarAutoRefreshPending: false,
  similarPendingRemovals: new Set(),
  similarOrderSaving: false,
  workspaceRequestToken: 0,
  workspaceRequests: new Map(),
  workspaceGeneration: "",
  workspaceGenerationEpoch: 0,
  workspaceGenerationPromise: null,
  workspaceGenerationReloadPromise: null,
  workspaceGenerationRecoveries: new Set(),
  directRefreshPromises: new Map(),
  loading: false,
  operationPlans: [],
  reviewRecords: [],
  reviewsLoading: false,
  reviewsLoaded: false,
  reviewsError: "",
  reviewNoteDrafts: new Map(),
  reviewPendingAdds: new Set(),
  reviewQuery: "",
  reviewSource: "",
  reviewSort: "newest",
  reviewExpanded: new Set(),
  reviewBusyIds: new Set(),
  reviewNoteStatuses: new Map(),
  operationPlansLoading: false,
  operationPlansLoaded: false,
  operationPlanFilter: "active",
  shortSideFilter: "all",
  shortSort: { key: "model_score_normalized", direction: "desc" },
};

const API_BASE = "/api";
const fetchControlJson = createApiClient(API_BASE);
const WORKSPACE_CALENDAR_PATH = "/selector/calendar?start=2020-01-01";
const WORKSPACE_GENERATION_HEADER = "X-Quant-Generation";

function isWorkspaceRead(path, options = {}) {
  if ((options.method || "GET").toUpperCase() !== "GET") return false;
  const pathname = path.split("?")[0];
  return ["/selector/calendar", "/selector/stocks", "/similar-patterns/analysis", "/similar-patterns/watchlist", "/operation-plans"].includes(pathname)
    || ["/long/", "/chan/", "/byd/", "/transition/", "/convertible-bonds/"].some((prefix) => pathname.startsWith(prefix));
}

async function fetchWorkspaceResponse(path, options = {}, generation = "") {
  const { timeoutMs = 0, ...fetchOptions } = options;
  const controller = timeoutMs > 0 && !fetchOptions.signal ? new AbortController() : null;
  const timeoutId = controller ? window.setTimeout(() => controller.abort(), timeoutMs) : null;
  const headers = new Headers(fetchOptions.headers || {});
  if (generation) headers.set(WORKSPACE_GENERATION_HEADER, generation);
  else headers.delete(WORKSPACE_GENERATION_HEADER);
  try {
    const response = await fetch(`${API_BASE}${path}`, {
      cache: "no-store", ...fetchOptions, headers,
      ...(controller ? { signal: controller.signal } : {}),
    });
    const payload = await response.json().catch((error) => {
      if (response.ok) throw error;
      return {};
    });
    if (!response.ok) {
      const error = new Error(`${path} 加载失败: ${response.status}${payload?.detail ? ` · ${payload.detail}` : ""}`);
      error.status = response.status;
      throw error;
    }
    return { payload, generation: response.headers.get(WORKSPACE_GENERATION_HEADER) || "" };
  } catch (error) {
    if (controller?.signal.aborted) throw new Error(`${path} 加载超时，请稍后重试`);
    throw error;
  } finally {
    if (timeoutId !== null) window.clearTimeout(timeoutId);
  }
}

function initializeWorkspaceGeneration() {
  if (state.workspaceGenerationPromise) return state.workspaceGenerationPromise;
  const epoch = state.workspaceGenerationEpoch;
  const request = fetchWorkspaceResponse(WORKSPACE_CALENDAR_PATH, { timeoutMs: 15000 })
    .then((result) => {
      if (epoch !== state.workspaceGenerationEpoch) throw new Error("Workspace generation changed");
      if (!result.generation) throw new Error("工作区响应缺少 X-Quant-Generation，无法保证数据版本一致");
      state.workspaceGeneration = result.generation;
      return result.payload;
    });
  const sharedRequest = request.finally(() => {
    if (state.workspaceGenerationPromise === sharedRequest) state.workspaceGenerationPromise = null;
  });
  state.workspaceGenerationPromise = sharedRequest;
  return sharedRequest;
}

function resetWorkspaceGeneration() {
  state.workspaceGenerationEpoch += 1;
  state.workspaceGeneration = "";
  state.workspaceGenerationPromise = null;
  for (const scope of state.workspaceRequests.keys()) invalidateWorkspaceRequest(scope);
  for (const [, payload] of Object.values(WORKSPACE_REQUEST_FIELDS)) {
    if (payload) state[payload] = null;
  }
  state.calendar = null;
  state.operationPlans = [];
  state.operationPlansLoaded = false;
}

function reloadWorkspaceGeneration() {
  if (state.workspaceGenerationReloadPromise) return state.workspaceGenerationReloadPromise;
  resetWorkspaceGeneration();
  const epoch = state.workspaceGenerationEpoch;
  setRefreshMessage("数据版本已更新，正在重新加载工作区...");
  const request = loadCalendar({ loadPage: false }).then(() => {
    if (epoch === state.workspaceGenerationEpoch) loadActivePageData();
  }).catch((error) => {
    if (epoch === state.workspaceGenerationEpoch) showError(error);
  });
  const sharedRequest = request.finally(() => {
    if (state.workspaceGenerationReloadPromise === sharedRequest) state.workspaceGenerationReloadPromise = null;
  });
  state.workspaceGenerationReloadPromise = sharedRequest;
  return sharedRequest;
}

async function fetchJson(path, options = {}) {
  if (!isWorkspaceRead(path, options)) return fetchControlJson(path, options);
  const epoch = state.workspaceGenerationEpoch;
  if (!state.workspaceGeneration) {
    const calendar = await initializeWorkspaceGeneration();
    if (epoch !== state.workspaceGenerationEpoch) throw new Error("Workspace generation changed");
    if (path === WORKSPACE_CALENDAR_PATH) return calendar;
  }
  const generation = state.workspaceGeneration;
  const page = state.activePage;
  const selection = workspaceSelectionKey(page, generation);
  const activeRequest = state.workspaceRequests.get(page);
  try {
    const result = await fetchWorkspaceResponse(path, options, generation);
    if (epoch !== state.workspaceGenerationEpoch) throw new Error("Workspace generation changed");
    if (result.generation !== generation) {
      const error = new Error("工作区数据版本不一致，正在重新加载");
      error.status = 409;
      throw error;
    }
    return result.payload;
  } catch (error) {
    if (error.status === 409 && epoch === state.workspaceGenerationEpoch) {
      if (selection !== workspaceSelectionKey(state.activePage, generation)
          || (activeRequest && !isCurrentWorkspaceRequest(activeRequest))) throw error;
      // Recovery resets the epoch, but must not replenish this selection's budget.
      if (state.workspaceGenerationRecoveries.has(selection)) {
        throw new Error("工作区数据版本持续冲突，已停止自动重载，请稍后重试");
      }
      state.workspaceGenerationRecoveries.add(selection);
      await reloadWorkspaceGeneration();
    }
    throw error;
  }
}
const WATCHLIST_ALERT_INDICATORS = {
  ret_20d: { label: "20日涨跌幅", unit: "%", source: "snapshot" },
  drawdown_60d: { label: "60日回撤", unit: "%", source: "snapshot" },
  vol_ratio20: { label: "20日量比", unit: "倍", source: "snapshot" },
  dist_ma20: { label: "距20日均线", unit: "%", source: "snapshot" },
  dist_ma60: { label: "距60日均线", unit: "%", source: "snapshot" },
  kdj_daily_j: { label: "日线J", unit: "", source: "snapshot" },
  opportunity_score: { label: "买入评分", unit: "分", source: "watchlist" },
  holding_score: { label: "持有评分", unit: "分", source: "watchlist" },
};
const REFRESH_STATUS_STORAGE_KEY = "quant.selector.latestRefreshStatus";
const WORKSPACE_TAB_ORDER_STORAGE_KEY = "quant.workspaceTabOrder.v1";
const REFRESH_SCOPE_LABELS = {
  all: "全部",
  short: "短线",
  chan: "缠论",
  long: "长线",
  cb: "可转债",
  cbAllotment: "配债股",
  byd: "多状态右侧",
  similar: "自选池",
  reviews: "复盘",
  plans: "操作计划",
};
const SHORT_STRATEGY_SIDE_BY_GROUP = Object.freeze({
  B1: "left",
  SB1: "left",
  SUPER_B1: "left",
  LOW_PULLBACK: "left",
  B2: "right",
  B3: "right",
  STRONG_K: "right",
  DOUBLE_YANG: "right",
  CHANGAN: "right",
  KENGQI: "right",
  VEGAS: "right",
  TRIPLE_VOLUME_BREAKOUT: "right",
  SUPPORT_PULLBACK: "mixed",
  RHYTHM_PLATFORM: "mixed",
});
const SHORT_STRATEGY_SIDE_META = Object.freeze({
  left: { badge: "左", label: "左侧策略" },
  right: { badge: "右", label: "右侧策略" },
  mixed: { badge: "混", label: "混合策略（归右侧统一模型）" },
});
const SHORT_SCORE_SORT_FIELDS = new Set([
  "model_score_normalized",
  "buy_score_normalized",
  "hold_score_normalized",
]);
const REFRESH_BUTTON_LABELS = {
  refreshAllButton: "更新全部",
  refreshLatestButton: "更新本页",
  longRefreshLatestButton: "更新本页",
  chanRefreshLatestButton: "更新本页",
  cbRefreshLatestButton: "更新本页",
  cbAllotmentRefreshLatestButton: "更新本页",
  cbAllotmentRefreshButton: "更新行情与配债",
  bydRefreshLatestButton: "更新本页",
  similarRefreshButton: "刷新分析",
  similarRefreshLatestButton: "更新本页",
};
const LONG_SORT_LABELS = {
  good_stock_score: "股票分",
  price_score: "价格分",
  pe_ttm: "PE",
  pb: "PB",
  pr_from_pe: "PR-PE",
  pr_from_pb: "PR-PB",
};

const WORKSPACE_TABS = [
  { key: "short", label: "短线策略", description: "每日选股 / 交易计划", panelId: "shortPage" },
  { key: "chan", label: "缠论策略", description: "三买模型 / T+1 计划", panelId: "chanPage" },
  { key: "long", label: "长线策略", description: "好股票 / 好价格", panelId: "longPage" },
  { key: "cb", label: "可转债策略", description: "低位候选 / 分批计划", panelId: "cbPage" },
  { key: "cbAllotment", label: "配债股", description: "发行流程 / 关键日期", panelId: "cbAllotmentPage" },
  { key: "byd", label: "多状态右侧", description: "市场阶段 / 次日执行", panelId: "bydPage" },
  { key: "futures", label: "股指战法", description: "状态期限 / 研究验证", panelId: "futuresPage" },
  { key: "similar", label: "自选池", description: "相似走势 / 策略联动", panelId: "similarPage" },
  { key: "plans", label: "操作计划", description: "次日执行 / 长期跟踪", panelId: "plansPage" },
  { key: "reviews", label: "复盘", description: "加入依据 / 观察笔记", panelId: "reviewsPage" },
];
let focusWorkspaceTabAfterRender = false;
let workspaceTabDragKey = "";
let suppressWorkspaceTabClick = false;
let selectorFilterReloadTimer = null;

function normalizeWorkspaceTabOrder(value) {
  const knownKeys = WORKSPACE_TABS.map((tab) => tab.key);
  const supplied = Array.isArray(value) ? value.filter((key) => knownKeys.includes(key)) : [];
  return [...new Set([...supplied, ...knownKeys])];
}

function loadWorkspaceTabOrder() {
  try {
    return normalizeWorkspaceTabOrder(JSON.parse(localStorage.getItem(WORKSPACE_TAB_ORDER_STORAGE_KEY) || "[]"));
  } catch (_error) {
    return normalizeWorkspaceTabOrder([]);
  }
}

let workspaceTabOrder = loadWorkspaceTabOrder();

function orderedWorkspaceTabs() {
  const tabByKey = new Map(WORKSPACE_TABS.map((tab) => [tab.key, tab]));
  return workspaceTabOrder.map((key) => tabByKey.get(key)).filter(Boolean);
}

function syncWorkspaceTabDomOrder(focusKey = "") {
  document.querySelectorAll(".workspace-tabs").forEach((nav) => {
    workspaceTabOrder.forEach((key) => {
      const button = nav.querySelector(`.page-tab[data-page="${key}"]`);
      if (button) nav.appendChild(button);
    });
  });
  if (focusKey) {
    document.querySelector(`.page-view.active .page-tab[data-page="${focusKey}"]`)?.focus({ preventScroll: true });
  }
}

function saveWorkspaceTabOrder(order, focusKey = "") {
  workspaceTabOrder = normalizeWorkspaceTabOrder(order);
  try {
    localStorage.setItem(WORKSPACE_TAB_ORDER_STORAGE_KEY, JSON.stringify(workspaceTabOrder));
  } catch (_error) {
    // The current session still keeps the chosen order when storage is unavailable.
  }
  syncWorkspaceTabDomOrder(focusKey);
}

function reorderWorkspaceTab(sourceKey, targetKey, placeAfter = false) {
  if (!sourceKey || !targetKey || sourceKey === targetKey) return false;
  const nextOrder = workspaceTabOrder.filter((key) => key !== sourceKey);
  const targetIndex = nextOrder.indexOf(targetKey);
  if (targetIndex < 0) return false;
  nextOrder.splice(targetIndex + (placeAfter ? 1 : 0), 0, sourceKey);
  if (nextOrder.join("|") === workspaceTabOrder.join("|")) return false;
  saveWorkspaceTabOrder(nextOrder, sourceKey);
  return true;
}

function moveWorkspaceTabByOffset(key, offset) {
  const currentIndex = workspaceTabOrder.indexOf(key);
  const nextIndex = Math.max(0, Math.min(workspaceTabOrder.length - 1, currentIndex + offset));
  if (currentIndex < 0 || nextIndex === currentIndex) return false;
  const nextOrder = [...workspaceTabOrder];
  nextOrder.splice(currentIndex, 1);
  nextOrder.splice(nextIndex, 0, key);
  saveWorkspaceTabOrder(nextOrder, key);
  return true;
}

function clearWorkspaceTabDropTargets() {
  document.querySelectorAll(".page-tab.tab-drop-before, .page-tab.tab-drop-after").forEach((button) => {
    button.classList.remove("tab-drop-before", "tab-drop-after");
  });
}

const longStrategies = [
  {
    key: "tea",
    name: "茶大长线趋势网格",
    version: "core14_soft_plus",
    tag: "当前主推",
    summaryLabel: "主推荐",
    description: "独立于旧长线策略，使用茶大体系的年线趋势、核心底仓、行业上限、软刹车和日线做T。",
    note: "当前主推：不使用成长卫星仓，保留约 14 个核心候选，适合长线每日观察。",
    metrics: { annual: "7.14%", drawdown: "-32.02%", sharpe: "0.608", weight: "49.27%" },
    yearly: [
      { year: "2013", ret: "1.95%", dd: "-7.68%", weight: "30.0%" },
      { year: "2014", ret: "40.87%", dd: "-4.62%", weight: "44.0%" },
      { year: "2015", ret: "1.47%", dd: "-27.96%", weight: "46.2%" },
      { year: "2016", ret: "-6.16%", dd: "-9.83%", weight: "51.7%" },
      { year: "2017", ret: "30.02%", dd: "-6.44%", weight: "76.6%" },
      { year: "2018", ret: "-7.14%", dd: "-13.13%", weight: "30.2%" },
      { year: "2019", ret: "9.02%", dd: "-16.13%", weight: "61.5%" },
      { year: "2020", ret: "28.01%", dd: "-13.31%", weight: "62.1%" },
      { year: "2021", ret: "6.83%", dd: "-14.16%", weight: "39.9%" },
      { year: "2022", ret: "-12.54%", dd: "-14.53%", weight: "26.6%" },
      { year: "2023", ret: "11.45%", dd: "-7.23%", weight: "42.8%" },
      { year: "2024", ret: "3.56%", dd: "-10.20%", weight: "55.5%" },
      { year: "2025", ret: "4.99%", dd: "-7.77%", weight: "63.9%" },
      { year: "2026 YTD", ret: "-3.21%", dd: "-12.69%", weight: "69.8%" },
    ],
  },
  {
    key: "tea_safe",
    name: "茶大长线稳健网格",
    version: "core14_soft_spread",
    tag: "保守备选",
    summaryLabel: "稳健备选",
    description: "同样使用茶大独立逻辑，但 risk_on/neutral 仓位更保守，回撤略低。",
    note: "适合更看重回撤控制的账户；收益略低于主推版本。",
    metrics: { annual: "6.67%", drawdown: "-30.10%", sharpe: "0.607", weight: "45.84%" },
    yearly: [
      { year: "2013", ret: "1.84%", dd: "-7.22%", weight: "28.1%" },
      { year: "2014", ret: "37.53%", dd: "-4.27%", weight: "40.9%" },
      { year: "2015", ret: "1.53%", dd: "-26.23%", weight: "43.0%" },
      { year: "2016", ret: "-5.73%", dd: "-9.21%", weight: "48.0%" },
      { year: "2017", ret: "27.74%", dd: "-5.99%", weight: "71.2%" },
      { year: "2018", ret: "-6.62%", dd: "-12.23%", weight: "28.1%" },
      { year: "2019", ret: "8.48%", dd: "-15.04%", weight: "57.3%" },
      { year: "2020", ret: "25.89%", dd: "-12.40%", weight: "57.7%" },
      { year: "2021", ret: "6.27%", dd: "-13.24%", weight: "37.1%" },
      { year: "2022", ret: "-11.68%", dd: "-13.58%", weight: "24.6%" },
      { year: "2023", ret: "10.61%", dd: "-6.77%", weight: "39.8%" },
      { year: "2024", ret: "3.33%", dd: "-9.52%", weight: "51.7%" },
      { year: "2025", ret: "4.63%", dd: "-7.28%", weight: "59.4%" },
      { year: "2026 YTD", ret: "-2.91%", dd: "-11.83%", weight: "65.0%" },
    ],
  },
  {
    key: "v44",
    name: "旧防守中性长期组合",
    version: "v44",
    tag: "旧策略对照",
    summaryLabel: "旧策略",
    description: "旧长线策略分支，保留作为对照。",
    note: "后续茶大策略以 tea/tea_safe 为主。",
    metrics: { annual: "5.62%", drawdown: "-21.80%", sharpe: "0.616", weight: "42.11%" },
    yearly: [
      { year: 2013, ret: "-3.13%", dd: "-4.33%", weight: "12.4%" },
      { year: 2014, ret: "40.84%", dd: "-4.17%", weight: "31.7%" },
      { year: 2015, ret: "16.72%", dd: "-21.75%", weight: "47.3%" },
      { year: 2016, ret: "-0.97%", dd: "-6.02%", weight: "46.9%" },
      { year: 2017, ret: "14.39%", dd: "-4.26%", weight: "64.5%" },
      { year: 2018, ret: "-7.79%", dd: "-14.24%", weight: "38.1%" },
      { year: 2019, ret: "2.13%", dd: "-11.15%", weight: "54.3%" },
      { year: 2020, ret: "5.83%", dd: "-8.90%", weight: "48.9%" },
      { year: 2021, ret: "12.74%", dd: "-7.59%", weight: "46.8%" },
      { year: 2022, ret: "-6.52%", dd: "-8.43%", weight: "26.5%" },
      { year: 2023, ret: "3.58%", dd: "-5.67%", weight: "29.5%" },
      { year: 2024, ret: "10.02%", dd: "-11.71%", weight: "41.3%" },
      { year: 2025, ret: "0.67%", dd: "-7.24%", weight: "52.4%" },
      { year: "2026 YTD", ret: "-2.37%", dd: "-7.68%", weight: "55.9%" },
    ],
  },
  {
    key: "v43",
    name: "核心质量长期组合",
    version: "v43",
    tag: "收益候选",
    summaryLabel: "参考策略",
    description: "完全去掉自动成长仓，只在市场趋势框架下配置核心质量股票，牛市弹性更强。",
    note: "年化更高，但中性/弱市暴露高于 v44；适合风险承受能力稍高的账户参考。",
    metrics: { annual: "6.12%", drawdown: "-23.97%", sharpe: "0.607", weight: "48.76%" },
    yearly: [
      { year: 2013, ret: "-3.13%", dd: "-4.33%", weight: "12.4%" },
      { year: 2014, ret: "40.84%", dd: "-4.17%", weight: "31.7%" },
      { year: 2015, ret: "15.67%", dd: "-23.92%", weight: "50.5%" },
      { year: 2016, ret: "-0.85%", dd: "-6.02%", weight: "47.8%" },
      { year: 2017, ret: "20.11%", dd: "-4.44%", weight: "70.3%" },
      { year: 2018, ret: "-10.62%", dd: "-17.64%", weight: "47.3%" },
      { year: 2019, ret: "4.87%", dd: "-11.30%", weight: "60.5%" },
      { year: 2020, ret: "4.68%", dd: "-9.42%", weight: "52.3%" },
      { year: 2021, ret: "13.69%", dd: "-10.08%", weight: "61.3%" },
      { year: 2022, ret: "-8.96%", dd: "-11.03%", weight: "35.8%" },
      { year: 2023, ret: "4.10%", dd: "-7.61%", weight: "42.8%" },
      { year: 2024, ret: "11.77%", dd: "-10.48%", weight: "50.9%" },
      { year: 2025, ret: "3.35%", dd: "-8.22%", weight: "61.9%" },
      { year: "2026 YTD", ret: "-1.34%", dd: "-8.80%", weight: "65.7%" },
    ],
  },
  {
    key: "v34",
    name: "PIT 成长防守长期组合",
    version: "v34",
    tag: "成长对照",
    summaryLabel: "成长对照",
    description: "保留少量成长仓和 PIT 股票池约束，用于观察成长股进入机制对组合的影响。",
    note: "前复权下综合表现不如 v44/v43，但适合作为成长仓策略继续迭代的对照组。",
    metrics: { annual: "5.78%", drawdown: "-27.19%", sharpe: "0.554", weight: "47.86%" },
    yearly: [
      { year: 2013, ret: "-0.79%", dd: "-2.76%", weight: "13.4%" },
      { year: 2014, ret: "36.47%", dd: "-5.41%", weight: "32.9%" },
      { year: 2015, ret: "2.99%", dd: "-27.11%", weight: "43.4%" },
      { year: 2016, ret: "-1.84%", dd: "-4.71%", weight: "34.5%" },
      { year: 2017, ret: "9.24%", dd: "-4.33%", weight: "74.7%" },
      { year: 2018, ret: "-7.46%", dd: "-15.60%", weight: "39.4%" },
      { year: 2019, ret: "11.88%", dd: "-9.58%", weight: "62.9%" },
      { year: 2020, ret: "14.10%", dd: "-10.03%", weight: "58.1%" },
      { year: 2021, ret: "12.15%", dd: "-13.71%", weight: "57.4%" },
      { year: 2022, ret: "-8.96%", dd: "-11.03%", weight: "35.8%" },
      { year: 2023, ret: "4.29%", dd: "-7.15%", weight: "43.5%" },
      { year: 2024, ret: "13.79%", dd: "-10.48%", weight: "52.2%" },
      { year: 2025, ret: "4.44%", dd: "-8.36%", weight: "64.2%" },
      { year: "2026 YTD", ret: "-2.43%", dd: "-9.31%", weight: "68.6%" },
    ],
  },
];

const hashPage = () => workspacePageFromHash(window.location.hash);
const formatBuyPlanText = (text) => {
  if (!text) return "";
  let normalized = String(text)
    .replaceAll("开盘执行条件：", "T+1 开盘执行条件：")
    .replaceAll("符合信号后 T+1 开盘执行，不满足则空仓。", "不满足 T+1 开盘条件则空仓观察。");
  normalized = normalized.replace(/T\+1 T\+1 开盘执行条件：/g, "T+1 开盘执行条件：");
  return normalized.replace(/T\+1 开盘执行条件：([^。；]*信号日收盘位置[^。；]*)([。；])/g, (_match, conditions, suffix) => {
    const parts = conditions.split(/[，,]/).map((part) => part.trim()).filter(Boolean);
    const signalParts = parts.filter((part) => part.includes("信号日") || part.includes("收盘位置"));
    const openParts = parts.filter((part) => !signalParts.includes(part));
    const signalText = signalParts.length ? `信号确认条件（T日收盘后已确认）：${signalParts.join("；")}；` : "";
    const openText = `T+1 开盘执行条件：${openParts.join("；") || "T+1 开盘观察"}`;
    return `${signalText}${openText}${suffix}`;
  });
};
const pageHash = (page) => page === "futures" ? "#futures" : page === "reviews" ? "#reviews" : page === "plans" ? "#plans" : page === "similar" ? "#similar" : page === "chan" ? "#chan" : page === "long" ? "#long" : page === "byd" ? "#transition" : page === "cbAllotment" ? "#cb-allotment" : page === "cb" ? "#cb" : "#short";
const currentLongStrategy = () => longStrategies.find((item) => item.key === state.longVariant) || longStrategies[0];

function ensureWorkspaceTabs() {
  document.querySelectorAll(".workspace-tabs").forEach((nav, navIndex) => {
    if (nav.dataset.workspaceTabsReady === "true") return;
    nav.dataset.workspaceTabsReady = "true";
    nav.setAttribute("role", "tablist");
    nav.setAttribute("aria-orientation", "horizontal");
    nav.innerHTML = orderedWorkspaceTabs().map((tab) => `
      <button
        id="workspace-tab-${navIndex}-${tab.key}"
        class="page-tab"
        type="button"
        role="tab"
        data-page="${tab.key}"
        aria-controls="${tab.panelId}"
        aria-selected="false"
        aria-keyshortcuts="Alt+ArrowLeft Alt+ArrowRight"
        draggable="true"
        tabindex="-1"
        title="按住拖动排序；Alt + 左右方向键也可调整"
      >
        <strong>${tab.label}</strong>
        <span>${tab.description}</span>
      </button>
    `).join("");
  });
  if (!document.querySelector("#chanDateSlot")) {
    const actions = document.querySelector("#chanPage .toolbar-actions");
    if (actions) {
      const slot = document.createElement("div");
      slot.id = "chanDateSlot";
      actions.insertBefore(slot, actions.firstElementChild || null);
    }
  }
}

function revealActiveWorkspaceTab() {
  const activePage = document.querySelector(".page-view.active");
  const nav = activePage?.querySelector(".workspace-tabs");
  const activeTab = nav?.querySelector(".page-tab.active");
  if (!nav || !activeTab || nav.scrollWidth <= nav.clientWidth) return;
  const navRect = nav.getBoundingClientRect();
  const tabRect = activeTab.getBoundingClientRect();
  const behavior = window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth";
  if (tabRect.left < navRect.left) {
    nav.scrollBy({ left: tabRect.left - navRect.left - 8, behavior });
  } else if (tabRect.right > navRect.right) {
    nav.scrollBy({ left: tabRect.right - navRect.right + 8, behavior });
  }
}

function loadActivePageData() {
  if (state.activePage === "futures") {
    showIndexFuturesPage();
  } else if (state.activePage === "reviews") {
    renderReviewRecords();
    if (!state.reviewsLoaded && !state.reviewsLoading) loadReviewRecords();
  } else if (state.activePage === "long" && !state.longPayload && !state.longLoading) {
    loadLongStockPool().catch(showError);
  } else if (state.activePage === "chan" && !state.chanPayload && !state.chanLoading) {
    loadChanModelStrategy().catch(showError);
  } else if (state.activePage === "cb" && !state.cbPayload && !state.cbLoading) {
    loadConvertibleBondPlan().catch(showError);
  } else if (state.activePage === "cbAllotment" && !state.cbAllotmentPayload && !state.cbAllotmentLoading) {
    loadConvertibleBondAllotments().catch(showError);
  } else if (state.activePage === "byd" && !state.bydPayload && !state.bydLoading) {
    loadTransitionPlan().catch(showError);
  } else if (state.activePage === "similar" && !state.similarPayload && !state.similarLoading) {
    loadSimilarPatterns().catch(showError);
  } else if (state.activePage === "plans" && !state.operationPlansLoading && !state.operationPlansLoaded) {
    loadOperationPlans().catch(showError);
  } else if (state.activePage === "short" && !state.payload && !state.loading) {
    loadSelector().catch(showError);
  }
}

function longPositionPlan(item) {
  const target = Number(item.target_weight || 0);
  const first = Number(item.first_tranche_weight || 0);
  const { level } = recommendationLevel(item);
  if (level === "RECOMMENDED" && target > 0) {
    return `
      <strong>策略目标 ${fmtWeight(target)}</strong>
      <em>参考首批 ${fmtWeight(first)}</em>
      <em>不代表账户已持仓</em>
    `;
  }
  if (level === "CAUTION") {
    return `
      <strong>本期不推荐</strong>
      <em>风险条件正在转弱</em>
      <em>等待重新满足筛选条件</em>
    `;
  }
  if (level === "AVOID") {
    return `
      <strong>暂时回避</strong>
      <em>不提供建仓或清仓指令</em>
      <em>等待趋势恢复</em>
    `;
  }
  return `
    <strong>保留观察</strong>
    <em>尚未进入推荐池</em>
    <em>等待评分与趋势确认</em>
  `;
}

function recommendationLevel(item) {
  const level = item.recommendation_level || (
    ["CORE", "BUILDING", "T_ACTIVE"].includes(item.state) ? "RECOMMENDED"
      : item.state === "EXIT" ? "AVOID"
        : item.state === "REDUCE" ? "CAUTION"
          : "WATCH"
  );
  const labels = { RECOMMENDED: "推荐", WATCH: "观察", CAUTION: "谨慎", AVOID: "回避" };
  return { level, label: labels[level] || "观察" };
}

function recommendationBadge(item, includeDays = false) {
  const recommendation = recommendationLevel(item);
  const days = Number(item.recommendation_days || 0);
  const dayBadge = includeDays && recommendation.level === "RECOMMENDED" && days > 0
    ? `<span class="recommendation-days" aria-label="连续推荐 ${days} 天" title="连续推荐 ${days} 天">${days}</span>`
    : "";
  return `<span class="state-pill recommendation-pill ${recommendation.level}">${recommendation.label}${dayBadge}</span>`;
}

function priceScoreDetail(item) {
  const points = Number(item.valuation_history_points || 0);
  if (item.price_state === "WAIT_HISTORY") {
    return points > 0 ? `${points}个月样本，未达门槛` : "历史样本不足";
  }
  const structure = item.price_state === "WAIT_STABILITY" ? "结构未通过" : "结构已通过";
  return points > 0 ? `${points}个月样本 · ${structure}` : structure;
}

function sortedLongStocks(stocks) {
  const rows = [...(stocks || [])];
  const { key, direction } = state.longSort;
  if (!key) return rows;
  const numeric = (item, field) => {
    if (item?.[field] == null || item[field] === "") return null;
    const value = Number(item[field]);
    return Number.isFinite(value) ? value : null;
  };
  const multiplier = direction === "asc" ? 1 : -1;
  const secondaryKey = key === "good_stock_score" ? "price_score" : "good_stock_score";
  return rows.sort((left, right) => {
    const leftValue = numeric(left, key);
    const rightValue = numeric(right, key);
    if (leftValue == null && rightValue != null) return 1;
    if (leftValue != null && rightValue == null) return -1;
    if (leftValue != null && rightValue != null && leftValue !== rightValue) {
      return (leftValue - rightValue) * multiplier;
    }
    const leftSecondary = numeric(left, secondaryKey) ?? Number.NEGATIVE_INFINITY;
    const rightSecondary = numeric(right, secondaryKey) ?? Number.NEGATIVE_INFINITY;
    if (leftSecondary !== rightSecondary) return rightSecondary - leftSecondary;
    return String(left.ts_code || "").localeCompare(String(right.ts_code || ""));
  });
}

function toggleLongSort(key) {
  if (state.longSort.key !== key) {
    state.longSort = { key, direction: "desc" };
  } else if (state.longSort.direction === "desc") {
    state.longSort = { key, direction: "asc" };
  } else {
    state.longSort = { key: null, direction: "desc" };
  }
  renderLongStockPool();
}

function syncLongSortHeaders() {
  document.querySelectorAll("[data-long-sort-header]").forEach((header) => {
    const key = header.dataset.longSortHeader;
    const active = state.longSort.key === key;
    const direction = active ? state.longSort.direction : null;
    header.setAttribute("aria-sort", direction === "asc" ? "ascending" : direction === "desc" ? "descending" : "none");
    const indicator = header.querySelector("[data-long-sort-indicator]");
    if (indicator) indicator.textContent = direction === "asc" ? "↑" : direction === "desc" ? "↓" : "↕";
    const button = header.querySelector("[data-long-sort]");
    if (button) {
      const next = !active ? "从高到低" : direction === "desc" ? "从低到高" : "恢复默认顺序";
      button.title = `点击${next}排列`;
    }
  });
}

function renderLongPriceScoreBacktest() {
  const body = document.querySelector("#longPriceBandRows");
  const meta = document.querySelector("#longPriceBandMeta");
  const conclusion = document.querySelector("#longPriceBandConclusion");
  if (!body || !meta || !conclusion) return;
  if (state.longLoading) {
    meta.textContent = "正在读取严格历史回测";
    conclusion.textContent = "";
    body.innerHTML = `<tr><td colspan="9" class="empty-cell">正在加载价格分分档证据...</td></tr>`;
    return;
  }
  const backtest = state.longPayload?.price_score_backtest;
  if (!backtest?.available || !Array.isArray(backtest.bands) || !backtest.bands.length) {
    meta.textContent = state.longError ? "回测证据加载失败" : "等待加载";
    conclusion.textContent = "";
    body.innerHTML = `<tr><td colspan="9" class="empty-cell">暂无价格分分档回测</td></tr>`;
    return;
  }
  meta.textContent = `月末信号 · 最近${Number(backtest.history_window_months || 0) / 12}年 · 最少${backtest.minimum_history_months}个月 · 次日收盘执行`;
  body.innerHTML = backtest.bands.map((band) => {
    const validation = band.validation || {};
    const test = band.test || {};
    return `<tr>
      <td><strong>${escapeHtml(band.label || "-")}</strong><span>${escapeHtml(band.name || "")}</span></td>
      <td><strong>${escapeHtml(band.meaning || "-")}</strong><span>${escapeHtml(band.decision || "-")}</span></td>
      <td>${fmtRate(validation.mean_return)}</td>
      <td>${fmtRate(validation.positive_rate)}</td>
      <td>${fmtRate(test.mean_return)}</td>
      <td>${fmtRate(test.positive_rate)}</td>
      <td>${fmtRate(test.mean_excess)}</td>
      <td>${fmtRate(test.mean_mae)}</td>
      <td>${Number(test.signals || 0).toLocaleString("zh-CN")} / ${Number(test.periods || 0)}月</td>
    </tr>`;
  }).join("");
  conclusion.textContent = `${backtest.conclusion || ""} 验证期 ${backtest.validation_period || "-"}；样本外 ${backtest.test_period || "-"}。收益按信号月内好股票等权，持有期存在重叠。`;
}

function longPricePlan(item) {
  const levels = item.price_levels || {};
  const { level } = recommendationLevel(item);
  if (level === "AVOID") {
    return `<strong>${fmtPrice(item.close)}</strong><em>趋势恢复前不提供建仓参考</em><em>年线防守位 ${fmtPrice(levels.exit_ma120_price)}</em>`;
  }
  if (level === "CAUTION") {
    return `<strong>${fmtPrice(item.close)}</strong><em>风险参考 MA60 ${fmtPrice(levels.reduce_ma60_price)}</em><em>转强后再评估建仓</em>`;
  }
  if (level === "WATCH") {
    return `<strong>${fmtPrice(item.close)}</strong><em>建仓参考 ${fmtPrice(levels.entry_target_price)}</em><em>需先满足推荐条件</em>`;
  }
  if (item.price_state === "WAIT_PULLBACK") {
    return `<strong>${fmtPrice(item.close)}</strong><em>等待回落至 ${fmtPrice(levels.entry_target_price)} 附近</em><em>小仓上限 ${fmtPrice(levels.entry_small_position_price)}</em>`;
  }
  return `<strong>${fmtPrice(item.close)}</strong><em>积极参考 ${fmtPrice(levels.entry_aggressive_price)}</em><em>建仓参考 ${fmtPrice(levels.entry_target_price)}</em>`;
}

function analystCoverageText(item) {
  const dataPoints = Number(item.analyst_report_count_180d || 0);
  const institutions = Number(item.analyst_institution_count_180d || 0);
  const researchReports = Number(item.analyst_research_report_count_180d || 0);
  const consensusReports = Number(item.analyst_consensus_report_count_180d || 0);
  const forwardYears = Number(item.analyst_forward_years_180d || 0);
  if (!dataPoints) {
    return {
      main: "近180日无结构化预测",
      sub: "仅展示，不参与评分",
      title: "仅使用信号日可见的近180日预测；隐含股价由同一条估计的EPS×预测PE计算。",
    };
  }
  const coverageText = institutions && researchReports
    ? `${institutions}家机构 · ${researchReports}份研报`
    : consensusReports
      ? `一致预期 · 覆盖${consensusReports}份研报`
      : `${dataPoints}项预测数据`;
  const yearText = forwardYears ? `覆盖未来${forwardYears}年` : "无有效前瞻年度";
  const growth = item.analyst_forward_growth_score;
  const growthText = growth == null || !Number.isFinite(Number(growth))
    ? "成长评分 暂无"
    : `成长评分 ${Number(growth).toFixed(1)}`;
  return {
    main: coverageText,
    sub: `${yearText} · ${growthText} · 仅展示`,
    title: "当年E至后两年E分别统计；按来源、机构、作者和年度保留最新估计。EPS与EPS×预测PE隐含股价均展示样本均值和样本标准差，仅供补充阅读。",
  };
}

function analystForecastRows(item) {
  if (Array.isArray(item.analyst_forecast_3y) && item.analyst_forecast_3y.length === 3) {
    return item.analyst_forecast_3y;
  }
  return Array.from({ length: 3 }, (_, horizon) => {
    const prefix = `analyst_forward_y${horizon}`;
    return {
      horizon,
      forecast_year: item[`${prefix}_year`],
      eps_mean: item[`${prefix}_eps_mean_180d`],
      eps_std: item[`${prefix}_eps_std_180d`],
      eps_estimate_count: item[`${prefix}_eps_estimate_count_180d`],
      price_mean: item[`${prefix}_price_mean_180d`],
      price_std: item[`${prefix}_price_std_180d`],
      price_estimate_count: item[`${prefix}_price_estimate_count_180d`],
    };
  });
}

function analystForecastCell(item, horizon) {
  const coverage = analystCoverageText(item);
  const forecast = analystForecastRows(item)[horizon] || {};
  const year = Number(forecast.forecast_year);
  const yearText = Number.isFinite(year) ? `${year}E` : ["当年E", "次年E", "后年E"][horizon];
  const numberText = (value, digits, suffix = "") => (
    value == null || !Number.isFinite(Number(value))
      ? "暂无"
      : `${Number(value).toFixed(digits)}${suffix}`
  );
  const epsCount = Number(forecast.eps_estimate_count || 0);
  const priceCount = Number(forecast.price_estimate_count || 0);
  return `
    <td>
      <span class="score-stack forecast-year-stack" title="${escapeHtml(coverage.title)}">
        <strong>${escapeHtml(yearText)}</strong>
        <em>EPS均值 ${numberText(forecast.eps_mean, 3, "元")}</em>
        <em>EPS标准差 ${numberText(forecast.eps_std, 3, "元")}</em>
        <em>股价均值 ${numberText(forecast.price_mean, 2, "元")}</em>
        <em>股价标准差 ${numberText(forecast.price_std, 2, "元")}</em>
        <em>样本 EPS ${epsCount} · 股价 ${priceCount}</em>
        ${horizon === 0 ? `<em>${escapeHtml(coverage.main)} · ${escapeHtml(coverage.sub)}</em>` : ""}
      </span>
    </td>
  `;
}

function selectedStrategyParam() {
  return Array.from(state.selectedStrategies).join(",");
}

function calendarDay(date) {
  return (state.calendar?.days || []).find((item) => item.date === date) || null;
}

function applySelectableSignalDate(date) {
  if (!date) return "";
  const day = calendarDay(date);
  if (day?.disabled) {
    const fallback = day.effective_signal_date || state.calendar?.latest_signal_date || "";
    setRefreshMessage(`${date} 为休市日，已切换到最近可用交易日 ${fallback}`);
    return fallback;
  }
  return date;
}

function setRefreshMessage(message) {
  document.querySelectorAll(".refresh-status").forEach((el) => {
    el.textContent = message || "";
  });
}

function formatRefreshElapsed(value) {
  const totalSeconds = Math.max(0, Math.round(Number(value) || 0));
  if (totalSeconds < 60) return `${totalSeconds} 秒`;
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return seconds ? `${minutes} 分 ${seconds} 秒` : `${minutes} 分钟`;
}

function formatRefreshTime(value) {
  if (!value) return "";
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) return String(value);
  return parsed.toLocaleTimeString("zh-CN", {
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });
}

function formatRefreshStatusMessage(status, scopeLabel = "") {
  const rawMessage = String(status?.message || status?.status || "").trim();
  const thresholdScan = rawMessage.match(
    /threshold scan\s+([\d,]+)\/([\d,]+)\s+files.*?elapsed=([\d.]+)s/i,
  );
  if (thresholdScan) {
    return `正在扫描相似走势：${thresholdScan[1]} / ${thresholdScan[2]} 个文件 · 已用时 ${formatRefreshElapsed(thresholdScan[3])}`;
  }
  const vectorCache = rawMessage.match(
    /vector cache\s+([\d,]+)\/([\d,]+)\s+files\s+usable=([\d,]+).*?elapsed=([\d.]+)s/i,
  );
  if (vectorCache) {
    return `正在构建相似走势缓存：${vectorCache[1]} / ${vectorCache[2]} 个文件 · 可用 ${vectorCache[3]} · 已用时 ${formatRefreshElapsed(vectorCache[4])}`;
  }
  const libraryScan = rawMessage.match(
    /library scan\s+([\d,]+)\/([\d,]+)\s+files,\s*candidates=([\d,]+),\s*elapsed=([\d.]+)s/i,
  );
  if (libraryScan) {
    return `正在扫描相似走势库：${libraryScan[1]} / ${libraryScan[2]} 个文件 · 已用时 ${formatRefreshElapsed(libraryScan[4])}`;
  }
  if (scopeLabel && rawMessage.startsWith(scopeLabel)) {
    return rawMessage.slice(scopeLabel.length).replace(/^[·：:\s]+/, "") || rawMessage;
  }
  return rawMessage;
}

function workspaceRequestOptions(options = {}) {
  // Aborting a long refresh only detaches the browser; the server keeps
  // calculating and a retry can start duplicate work. Keep refresh requests
  // attached to the single-flight promise until the server responds.
  return { timeoutMs: options.refresh ? 0 : 15000 };
}

const WORKSPACE_REQUEST_FIELDS = {
  short: ["loading", "payload"],
  long: ["longLoading", "longPayload", "longError"],
  chan: ["chanLoading", "chanPayload"],
  cb: ["cbLoading", "cbPayload"],
  cbAllotment: ["cbAllotmentLoading", "cbAllotmentPayload", "cbAllotmentError"],
  byd: ["bydLoading", "bydPayload"],
  similar: ["similarLoading", "similarPayload", "similarError"],
  plans: ["operationPlansLoading"],
  reviews: ["reviewsLoading", null, "reviewsError"],
};

function workspaceSelectionKey(scope, generationIdentity = state.workspaceGenerationEpoch) {
  if (scope === "calendar") return JSON.stringify(["calendar", state.workspaceGenerationEpoch]);
  const selection = [state.activePage, state.signalDate, generationIdentity];
  if (scope === "long") selection.push(state.longVariant);
  if (scope === "short") {
    selection.push(state.shortSideFilter, [...state.selectedStrategies].sort());
  }
  if (scope === "byd") {
    selection.push(state.transitionStrategy);
  }
  return JSON.stringify(selection);
}

function beginWorkspaceRequest(scope, queryKey) {
  const request = Object.freeze({
    scope,
    queryKey,
    selectionKey: workspaceSelectionKey(scope),
    token: ++state.workspaceRequestToken,
  });
  state.workspaceRequests.set(scope, request);
  return request;
}

function isCurrentWorkspaceRequest(request) {
  return state.workspaceRequests.get(request.scope)?.token === request.token
    && workspaceSelectionKey(request.scope) === request.selectionKey;
}

function invalidateWorkspaceRequest(scope, { preservePayload = false } = {}) {
  state.workspaceRequests.delete(scope);
  const [loading, payload, error] = WORKSPACE_REQUEST_FIELDS[scope] || [];
  // A cancelled loader cannot clear its own spinner or partial payload later.
  if (loading && state[loading]) {
    state[loading] = false;
    if (payload && !preservePayload) state[payload] = null;
  }
  if (error) state[error] = "";
  if (scope === "similar") state.similarRefreshPromise = null;
  if (scope === "similarScores") {
    state.similarScoreRefreshPromise = null;
    state.similarScoreRefreshPending = false;
  }
}

function setWorkspaceSignalDate(date, sourceScope = "") {
  if (state.signalDate === date) return;
  state.signalDate = date;
  for (const scope of state.workspaceRequests.keys()) {
    if (scope !== sourceScope && scope !== "calendar") invalidateWorkspaceRequest(scope);
  }
  // Hidden date-sensitive pages must not reuse a previously selected day's cache.
  for (const scope of ["short", "long", "chan", "cb"]) {
    if (scope !== sourceScope) state[WORKSPACE_REQUEST_FIELDS[scope][1]] = null;
  }
}

function setActiveWorkspacePage(page) {
  if (state.activePage === page) return;
  for (const scope of state.workspaceRequests.keys()) {
    if (scope !== "calendar") invalidateWorkspaceRequest(scope);
  }
  state.activePage = page;
}

function runDirectWorkspaceRefresh(key, operation) {
  const active = state.directRefreshPromises.get(key);
  if (active) return active;
  const request = Promise.resolve().then(operation);
  const sharedRequest = request.finally(() => {
    if (state.directRefreshPromises.get(key) === sharedRequest) {
      state.directRefreshPromises.delete(key);
    }
  });
  state.directRefreshPromises.set(key, sharedRequest);
  return sharedRequest;
}

function renderShortPage() {
  renderHeader();
  renderApplicationPortfolio();
  renderShortEtfFlow();
  renderShortSideFilter();
  renderStrategyFilters();
  renderShortScoreSortHeaders();
  renderStockRows();
  renderStockDetail();
  renderNotes();
  renderScoreProbabilityBands();
  renderCalendar();
  renderDateStatus();
}

function renderApplicationPortfolio() {
  const panel = document.getElementById("applicationPortfolioPanel");
  const portfolio = state.payload?.application_portfolio;
  const ready = !state.loading && portfolio?.primary_application && (!state.signalDate || portfolio.signal_date === state.signalDate);
  panel.hidden = !ready;
  document.getElementById("shortStockPoolTitle").textContent = ready ? "候选明细 · 原模型分参考" : "股票池";
  const sleeves = document.getElementById("applicationPortfolioSleeves");
  if (!ready) { sleeves.replaceChildren(); return; }
  document.getElementById("applicationPortfolioStatus").textContent = `${portfolio.signal_date} · ${portfolio.release_id}`;
  document.getElementById("applicationPortfolioNote").textContent = `${portfolio.execution_note} 下个交易日收盘执行；下列为筛选视图，各路资金份额不随筛选改变。`;
  sleeves.innerHTML = portfolio.sleeves.map(sleeve => {
    const rows = sleeve.candidates || [];
    const count = sleeve.visible_eligible_count ?? sleeve.eligible_count;
    const body = rows.map(row => `<tr><td>${row.priority}</td><td><a href="${escapeHtml(xueqiuStockUrl(row.symbol))}" target="_blank" rel="noopener noreferrer">${escapeHtml(row.name || row.symbol)}</a><small>${escapeHtml(row.symbol)} · ${row.side === "left" ? "左侧" : "右侧"}</small></td><td>${fmtNumber(row.score * 100, 1)}</td></tr>`).join("");
    return `<article class="application-portfolio-sleeve"><div class="panel-head"><h4>${escapeHtml(sleeve.label)}</h4><strong>${fmtNumber(sleeve.initial_capital_weight * 100, 0)}% 初始资金</strong></div><p>${count} 只候选 · 显示前 ${rows.length} 只 · 保留全队列序号</p>${rows.length ? `<div class="table-wrap"><table><thead><tr><th>序号</th><th>股票</th><th>组合分</th></tr></thead><tbody>${body}</tbody></table></div>` : `<p class="application-portfolio-empty">${portfolio.view_filtered ? "当前筛选下无候选" : "本路暂停新开仓，已有持仓按原规则退出"}</p>`}</article>`;
  }).join("");
}

function renderShortEtfFlow() {
  const status = document.getElementById("shortEtfStatus");
  const content = document.getElementById("shortEtfContent");
  const rows = document.getElementById("shortEtfRows");
  const flow = state.payload?.etf_flow;
  const matchingDate = !state.signalDate || flow?.signal_date === state.signalDate;
  const ready = !state.loading && matchingDate && flow?.status === "success" && flow.baskets?.length;
  content.hidden = !ready;
  if (!ready) {
    rows.replaceChildren();
    status.textContent = state.loading ? "正在载入" : "当日快照暂未发布";
    return;
  }
  status.textContent = `${flow.signal_date} · Tushare · 估算净申购`;
  const flowCell = (amount, ratio, through, days, windowSize) => {
    if (amount == null) return "—";
    const amountText = `${amount > 0 ? "+" : ""}${fmtNumber(amount / 100000000)} 亿`;
    const ratioText = ratio == null ? "" : ` · ${fmtRate(ratio, 2)}`;
    const coverageText = days != null && days < windowSize ? ` · ${fmtNumber(days, 0)}/${windowSize} 日` : "";
    const dateText = through ? `<small>截至 ${escapeHtml(through)}${coverageText}</small>` : "";
    return `<span>${amountText}${ratioText}</span>${dateText}`;
  };
  rows.innerHTML = flow.baskets.map((basket) => `<tr>
    <th scope="row">${escapeHtml(basket.label)}</th>
    <td>${flowCell(basket.flow_yuan_5, basket.through_5 === basket.ratio_through_5 ? basket.flow_pct_5 : null, basket.through_5, basket.days_5, 5)}</td>
    <td>${flowCell(basket.flow_yuan_20, basket.through_20 === basket.ratio_through_20 ? basket.flow_pct_20 : null, basket.through_20, basket.days_20, 20)}</td>
    <td>${basket.turnover_multiple_20 == null ? "—" : `${fmtNumber(basket.turnover_multiple_20)}×`}</td>
    <td>${fmtRate(basket.coverage_d2, 0)}</td>
  </tr>`).join("");
}

async function loadSelector(options = {}) {
  if (options.latest && state.calendar?.latest_signal_date) {
    setWorkspaceSignalDate(state.calendar.latest_signal_date);
  }
  setWorkspaceSignalDate(applySelectableSignalDate(state.signalDate));
  const requestedSignalDate = state.signalDate;
  const query = new URLSearchParams();
  const params = selectedStrategyParam();
  if (params) query.set("strategies", params);
  if (!params) query.set("include_extended", "true");
  if (state.shortSideFilter !== "all") query.set("side", state.shortSideFilter);
  if (state.signalDate) query.set("signal_date", state.signalDate);
  if (options.refresh) query.set("refresh", "true");
  const suffix = query.toString();
  const path = suffix ? `/selector/stocks?${suffix}` : "/selector/stocks";
  const request = beginWorkspaceRequest("short", path);
  state.loading = true;
  renderShortPage();
  let resolvedSignalDate = requestedSignalDate;
  try {
    const payload = await fetchJson(path, workspaceRequestOptions(options));
    if (!isCurrentWorkspaceRequest(request)) return;
    state.payload = payload;
    resolvedSignalDate = requestedSignalDate || payload.signal_date || "";
    if (!state.selectedSymbol && state.payload.stocks.length) {
      state.selectedSymbol = state.payload.stocks[0].symbol;
    }
    if (state.selectedSymbol && !state.payload.stocks.some((item) => item.symbol === state.selectedSymbol)) {
      state.selectedSymbol = state.payload.stocks[0]?.symbol || null;
    }
  } catch (error) {
    if (!isCurrentWorkspaceRequest(request)) return;
    showError(error);
    throw error;
  } finally {
    if (!isCurrentWorkspaceRequest(request)) return;
    state.loading = false;
    setWorkspaceSignalDate(resolvedSignalDate, "short");
    renderShortPage();
  }
}

function mergeSimilarPayloadWithWatchlist(payload, watchlist) {
  const stocks = Array.isArray(watchlist) ? watchlist : [];
  const symbols = new Set(stocks.map((item) => item.symbol));
  return {
    ...(payload || {}),
    watchlist: stocks,
    results: (payload?.results || []).filter((item) => symbols.has(item.target?.symbol)),
    config: payload?.config || {},
  };
}

function mergeWatchlistProfiles(currentWatchlist, incomingWatchlist) {
  const currentBySymbol = new Map(
    (Array.isArray(currentWatchlist) ? currentWatchlist : []).map((item) => [item.symbol, item]),
  );
  return (Array.isArray(incomingWatchlist) ? incomingWatchlist : []).map((item) => ({
    ...(currentBySymbol.get(item.symbol) || {}),
    ...item,
  }));
}

function enrichWatchlistProfiles(currentWatchlist, enrichedWatchlist) {
  const enrichedBySymbol = new Map(
    (Array.isArray(enrichedWatchlist) ? enrichedWatchlist : []).map((item) => [item.symbol, item]),
  );
  const scoreFields = [
    "opportunity_score",
    "holding_score",
    "buy_score",
    "hold_score",
    "score_date",
    "score_target",
  ];
  return (Array.isArray(currentWatchlist) ? currentWatchlist : []).map((item) => {
    const enriched = enrichedBySymbol.get(item.symbol);
    if (!enriched) return item;
    const current = { ...item };
    scoreFields.forEach((field) => delete current[field]);
    return { ...current, ...enriched };
  });
}

function syncSimilarLoadingControls() {
  const refreshButton = document.querySelector("#similarRefreshButton");
  if (refreshButton) {
    const refreshRunning = ["running", "queued"].includes(state.latestRefreshStatus?.status);
    refreshButton.disabled = state.similarLoading || refreshRunning;
    refreshButton.textContent = state.similarLoading
      ? "加载中"
      : refreshRunning
        ? "分析中"
        : "刷新分析";
  }
}

async function loadSimilarPatternsOnce() {
  const request = beginWorkspaceRequest("similar", "/similar-patterns/analysis");
  invalidateWorkspaceRequest("similarScores");
  state.similarLoading = true;
  state.similarError = "";
  renderSimilarPatternsPage();
  try {
    const watchlistPayload = await fetchJson("/similar-patterns/watchlist?include_scores=false");
    if (!isCurrentWorkspaceRequest(request)) return;
    const currentWatchlist = state.similarPayload?.watchlist || [];
    const latestPersistedWatchlist = mergeWatchlistProfiles(
      currentWatchlist,
      watchlistPayload.stocks || [],
    );
    state.similarPayload = mergeSimilarPayloadWithWatchlist({
      ...(state.similarPayload || {}),
      generated_at: state.similarPayload?.generated_at || watchlistPayload.updated_at,
    }, latestPersistedWatchlist);
    renderSimilarPatternsPage();
    const analysisPayload = await fetchJson(
      "/similar-patterns/analysis",
      workspaceRequestOptions(),
    );
    if (!isCurrentWorkspaceRequest(request)) return;
    const latestWatchlist = enrichWatchlistProfiles(
      state.similarPayload?.watchlist || latestPersistedWatchlist,
      analysisPayload.watchlist || [],
    );
    state.similarPayload = mergeSimilarPayloadWithWatchlist(analysisPayload, latestWatchlist);
    const results = state.similarPayload.results || [];
    const watchlistSymbols = new Set(
      (state.similarPayload.watchlist || []).map((item) => item.symbol),
    );
    if (!state.similarSelectedSymbol) {
      state.similarSelectedSymbol = results[0]?.target?.symbol
        || state.similarPayload.watchlist?.[0]?.symbol
        || null;
    }
    if (state.similarSelectedSymbol && !watchlistSymbols.has(state.similarSelectedSymbol)) {
      state.similarSelectedSymbol = results[0]?.target?.symbol
        || state.similarPayload.watchlist?.[0]?.symbol
        || null;
    }
  } catch (error) {
    if (!isCurrentWorkspaceRequest(request)) return;
    state.similarError = error.message || "自选池分析加载失败";
    showError(error);
    throw error;
  } finally {
    if (!isCurrentWorkspaceRequest(request)) return;
    state.similarLoading = false;
    renderSimilarPatternsPage();
  }
}

function loadSimilarPatterns() {
  const active = state.workspaceRequests.get("similar");
  if (state.similarRefreshPromise && active && isCurrentWorkspaceRequest(active)) {
    return state.similarRefreshPromise;
  }
  const request = loadSimilarPatternsOnce();
  const identity = state.workspaceRequests.get("similar");
  const sharedRequest = request.finally(() => {
    if (isCurrentWorkspaceRequest(identity) && state.similarRefreshPromise === sharedRequest) {
      state.similarRefreshPromise = null;
    }
  });
  state.similarRefreshPromise = sharedRequest;
  return sharedRequest;
}

async function refreshSimilarWatchlistScores() {
  const active = state.workspaceRequests.get("similarScores");
  if (state.similarScoreRefreshPromise && active && isCurrentWorkspaceRequest(active)) {
    state.similarScoreRefreshPending = true;
    return state.similarScoreRefreshPromise;
  }
  const identity = beginWorkspaceRequest("similarScores", "/similar-patterns/watchlist?include_scores=true");
  state.similarScoreRefreshPending = false;
  const request = fetchJson("/similar-patterns/watchlist?include_scores=true")
    .then((payload) => {
      if (!isCurrentWorkspaceRequest(identity)) return;
      const scoredWatchlist = enrichWatchlistProfiles(
        state.similarPayload?.watchlist || [],
        payload.stocks || [],
      );
      state.similarPayload = mergeSimilarPayloadWithWatchlist({
        ...(state.similarPayload || {}),
        generated_at: state.similarPayload?.generated_at || payload.updated_at,
      }, scoredWatchlist);
      renderSimilarPatternsPage();
    })
    .catch((error) => {
      if (!isCurrentWorkspaceRequest(identity)) return;
      showWatchlistToast(`评分暂未更新：${error.message || "请稍后重试"}`, "error");
    });
  const sharedRequest = request.finally(() => {
    if (!isCurrentWorkspaceRequest(identity)) return;
    if (state.similarScoreRefreshPromise === sharedRequest) {
      state.similarScoreRefreshPromise = null;
    }
    if (state.similarScoreRefreshPending) {
      state.similarScoreRefreshPending = false;
      refreshSimilarWatchlistScores();
    }
  });
  state.similarScoreRefreshPromise = sharedRequest;
  return sharedRequest;
}

function runScheduledSimilarAnalysisRefresh() {
  state.similarAutoRefreshTimer = null;
  refreshSimilarWatchlistScores();
  const refreshRunning = ["running", "queued"].includes(state.latestRefreshStatus?.status);
  if (refreshRunning) {
    state.similarAutoRefreshPending = true;
    return;
  }
  state.similarAutoRefreshPending = false;
  startLatestDataRefresh("similar");
}

function scheduleSimilarAnalysisRefresh() {
  if (state.similarAutoRefreshTimer) window.clearTimeout(state.similarAutoRefreshTimer);
  state.similarAutoRefreshTimer = window.setTimeout(runScheduledSimilarAnalysisRefresh, 500);
}

async function addSimilarWatchSymbol(symbol, options = {}) {
  const payload = await fetchJson("/similar-patterns/watchlist", {
    method: "POST",
    body: JSON.stringify({ symbol, note: options.note || "" }),
  });
  applySimilarWatchlistPayload(payload, { analysisChanged: true });
  scheduleSimilarAnalysisRefresh();
  return payload;
}

async function removeSimilarWatchSymbol(symbol) {
  if (state.similarPendingRemovals.has(symbol)) return;
  const current = similarWatchItem(symbol);
  const displayName = current?.name || symbol;
  state.similarPendingRemovals.add(symbol);
  renderSimilarPatternsPage();
  try {
    const payload = await fetchJson(`/similar-patterns/watchlist/${encodeURIComponent(symbol)}`, { method: "DELETE" });
    if (state.similarSelectedSymbol === symbol) state.similarSelectedSymbol = null;
    applySimilarWatchlistPayload(payload, { analysisChanged: true });
    showWatchlistToast(`${displayName} 已从自选池删除`);
  } finally {
    state.similarPendingRemovals.delete(symbol);
    renderSimilarPatternsPage();
  }
}

async function saveSimilarWatchNote(symbol, content) {
  const payload = await fetchJson(`/similar-patterns/watchlist/${encodeURIComponent(symbol)}/note`, {
    method: "PUT",
    body: JSON.stringify({ content }),
  });
  invalidateWorkspaceRequest("similar", { preservePayload: true });
  invalidateWorkspaceRequest("similarScores");
  const saved = (payload.stocks || []).find((item) => item.symbol === symbol);
  const current = (state.similarPayload?.watchlist || []).find((item) => item.symbol === symbol);
  if (saved && current) Object.assign(current, saved);
  renderSimilarPatternsPage();
  return saved;
}

function applySimilarWatchlistPayload(payload, options = {}) {
  // Persisted edits supersede reads even when no new analysis starts immediately.
  invalidateWorkspaceRequest("similar", { preservePayload: true });
  invalidateWorkspaceRequest("similarScores");
  const currentPayload = {
    ...(state.similarPayload || {}),
    generated_at: state.similarPayload?.generated_at || payload.updated_at,
    cache: options.analysisChanged
      ? {
        ...(state.similarPayload?.cache || {}),
        stale: true,
        watchlist_changed: true,
      }
      : state.similarPayload?.cache,
  };
  const latestWatchlist = mergeWatchlistProfiles(
    state.similarPayload?.watchlist || [],
    payload.stocks || [],
  );
  state.similarPayload = mergeSimilarPayloadWithWatchlist(currentPayload, latestWatchlist);
  const symbols = new Set(state.similarPayload.watchlist.map((item) => item.symbol));
  if (state.similarSelectedSymbol && !symbols.has(state.similarSelectedSymbol)) {
    state.similarSelectedSymbol = null;
  }
  if (!state.similarSelectedSymbol) {
    state.similarSelectedSymbol = state.similarPayload.results?.[0]?.target?.symbol
      || state.similarPayload.watchlist[0]?.symbol
      || null;
  }
  renderSimilarPatternsPage();
}

async function saveSimilarWatchOrder(symbols) {
  const payload = await fetchJson("/similar-patterns/watchlist/order", {
    method: "PUT",
    body: JSON.stringify({ symbols }),
  });
  applySimilarWatchlistPayload(payload);
  return payload;
}

async function setSimilarWatchPinned(symbol, pinned) {
  const payload = await fetchJson(`/similar-patterns/watchlist/${encodeURIComponent(symbol)}/pin`, {
    method: "PUT",
    body: JSON.stringify({ pinned }),
  });
  applySimilarWatchlistPayload(payload);
  return payload;
}

async function saveSimilarWatchAlerts(symbol, alerts) {
  const payload = await fetchJson(`/similar-patterns/watchlist/${encodeURIComponent(symbol)}/alerts`, {
    method: "PUT",
    body: JSON.stringify(alerts),
  });
  applySimilarWatchlistPayload(payload);
  return payload;
}

function watchlistAlertConfig(item) {
  const alerts = item?.alerts || {};
  return {
    enabled: Boolean(alerts.enabled),
    reminders: Array.isArray(alerts.reminders) ? alerts.reminders : [],
    updated_at: alerts.updated_at || "",
  };
}

function watchlistAlertNumber(value) {
  if (value === null || value === undefined || value === "") return Number.NaN;
  return Number(value);
}

function watchlistAlertMetricValue(item, result, indicator) {
  const definition = WATCHLIST_ALERT_INDICATORS[indicator];
  if (!definition) return Number.NaN;
  const source = definition.source === "watchlist" ? item : (result?.latest_snapshot || {});
  return watchlistAlertNumber(source?.[indicator]);
}

function watchlistAlertConditionState(currentValue, condition) {
  const threshold = Number(condition?.value);
  const available = Number.isFinite(currentValue) && Number.isFinite(threshold);
  const triggered = available && (
    condition.operator === "lt"
      ? currentValue < threshold
      : condition.operator === "eq"
        ? Math.abs(currentValue - threshold) < 1e-8
        : currentValue > threshold
  );
  return { available, triggered };
}

function evaluateWatchlistReminder(item, result, reminder) {
  const conditions = (reminder.conditions || []).map((condition) => ({
    ...condition,
    currentValue: condition.kind === "indicator"
      ? watchlistAlertMetricValue(item, result, condition.indicator)
      : watchlistAlertNumber(result?.latest_snapshot?.close),
  })).map((condition) => ({
    ...condition,
    ...watchlistAlertConditionState(condition.currentValue, condition),
  }));
  const andGroups = [];
  conditions.forEach((condition, index) => {
    if (!andGroups.length || (index > 0 && condition.conjunction === "or")) {
      andGroups.push([]);
    }
    condition.groupIndex = andGroups.length - 1;
    andGroups[andGroups.length - 1].push(condition);
  });
  const matchedGroups = andGroups.map((group) => (
    group.length > 0 && group.every((condition) => condition.triggered)
  ));
  const evaluatedConditions = conditions.map((condition) => ({
    ...condition,
    matched: Boolean(matchedGroups[condition.groupIndex] && condition.triggered),
  }));
  return {
    ...reminder,
    configured: evaluatedConditions.length > 0,
    availableCount: evaluatedConditions.filter((condition) => condition.available).length,
    triggered: matchedGroups.some(Boolean),
    conditions: evaluatedConditions,
  };
}

function evaluateWatchlistAlert(item, result = similarResultForSymbol(item?.symbol)) {
  const config = watchlistAlertConfig(item);
  const reminders = config.reminders.map((reminder, reminderIndex) => ({
    ...evaluateWatchlistReminder(item, result, reminder),
    reminderIndex,
  }));
  const triggeredReminders = config.enabled
    ? reminders.filter((reminder) => reminder.triggered)
    : [];
  return {
    ...config,
    configured: reminders.length > 0,
    count: reminders.length,
    conditionCount: reminders.reduce((total, reminder) => total + reminder.conditions.length, 0),
    triggered: triggeredReminders.length > 0,
    triggeredReminders,
    reminders,
  };
}

function watchlistAlertBell(item, alertState) {
  const className = alertState.triggered
    ? "triggered"
    : alertState.configured
      ? (alertState.enabled ? "configured" : "disabled")
      : "empty";
  const status = alertState.triggered
    ? `${alertState.triggeredReminders.length} 个提醒已触发`
    : alertState.configured
      ? (alertState.enabled ? `已设置 ${alertState.count} 个提醒` : "提醒已停用")
      : "尚未设置提醒";
  const name = item?.name || item?.symbol || "股票";
  const action = alertState.triggered ? "点击查看命中策略行" : "点击设置提醒";
  return `
    <button
      type="button"
      class="watchlist-alert-bell ${className}"
      data-watchlist-alert-bell="${escapeHtml(item?.symbol || "")}"
      aria-label="${escapeHtml(`${name}：${status}，${action}`)}"
      title="${escapeHtml(`${status}，${action}`)}"
    >
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path class="watchlist-alert-bell-body" d="M6 9a6 6 0 0 1 12 0v3.5c0 1.8.7 3.5 2 4.8l.7.7H3.3l.7-.7c1.3-1.3 2-3 2-4.8V9Z"></path>
        <path d="M9.5 20a2.7 2.7 0 0 0 5 0"></path>
      </svg>
    </button>
  `;
}

const similarActionClass = (action) => {
  const text = String(action || "");
  if (text.includes("卖出") || text.includes("减仓")) return "similar-action-sell";
  if (text.includes("低吸") || text.includes("持有/可")) return "similar-action-buy";
  return "";
};

function similarForecastLabel(horizon) {
  if (horizon === "next_1d") return "次日";
  if (horizon === "next_1m") return "1个月";
  if (horizon === "next_3m") return "3个月";
  return horizon || "-";
}

function selectedSimilarResult() {
  const results = state.similarPayload?.results || [];
  if (!state.similarSelectedSymbol) return null;
  return results.find((item) => item.target?.symbol === state.similarSelectedSymbol) || null;
}

function similarResultForSymbol(symbol) {
  return (state.similarPayload?.results || []).find((item) => item.target?.symbol === symbol) || null;
}

function similarForecastRow(item, horizon) {
  const optimized = (item?.optimized_forecast || []).find((row) => row.horizon === horizon);
  return optimized || (item?.forecast || []).find((row) => row.horizon === horizon) || {};
}

function similarDecision(item, horizon) {
  return (item?.decisions || []).find((row) => row.horizon === horizon) || {};
}

function similarSignalLabel(signal) {
  if (signal === "bullish") return "看涨";
  if (signal === "bearish") return "看跌";
  return "观望";
}

function similarProbabilitySourceLabel(source) {
  const labels = {
    raw_baseline: "原始相似样本",
    event_dedupe: "事件去重",
    nonlinear: "非线性权重",
    regime_industry: "市场/行业状态权重",
    recency: "时间衰减",
    full_weighting: "个股优化样本",
    optimized: "个股优化样本",
    calibrated: "全池滚动校准",
  };
  return labels[source] || source || "统一策略";
}

function similarProbabilityPolicyLabel(row) {
  const reason = row?.probability_policy_reason;
  if (reason === "symbol_out_of_validation_scope") return "未跨股验证，已回退个股样本";
  if (reason === "calibration_information_collapse") return "校准失真，已回退个股样本";
  if (reason === "cached_variant_unavailable") return "缓存缺少模型分支，已回退个股样本";
  return similarProbabilitySourceLabel(row?.probability_source);
}

function watchlistStrategyHits(item) {
  return item?.strategy_hits || [];
}

function watchlistStrategyBadges(item, includeDetail = false) {
  const hits = watchlistStrategyHits(item);
  if (!hits.length) return `<span class="strategy-hit-empty">仅自选观察</span>`;
  return `<div class="strategy-hit-list">${hits.map((hit) => `
    <span class="strategy-hit-badge ${hit.strategy_key || ""}" title="${hit.detail || hit.strategy_label || ""}">
      <strong>${hit.strategy_label || hit.strategy_key || "策略"}</strong>
      ${includeDetail ? `<em>${hit.detail || "已命中"}</em>` : ""}
    </span>
  `).join("")}</div>`;
}

function strategyResonanceLabel(item) {
  const count = watchlistStrategyHits(item).length;
  if (count >= 2) return `${count} 策略共振`;
  if (count === 1) return "策略命中";
  return "观察中";
}

function compactWatchlistDate(value) {
  const digits = String(value || "").replaceAll("-", "").slice(0, 8);
  if (!/^\d{8}$/.test(digits)) return "";
  return `${Number(digits.slice(4, 6))}.${Number(digits.slice(6, 8))}`;
}

function watchlistSourceNote(dateValue, sourceText) {
  const dateLabel = compactWatchlistDate(dateValue);
  return [dateLabel, String(sourceText || "").trim()].filter(Boolean).join(" ");
}

function allotmentWatchlistSourceNote(item, payload) {
  const oneLotShares = item.shares_for_one_lot ?? item.shares_for_10_bonds;
  const oneLotNumeric = Number(oneLotShares);
  const oneLotText = Number.isFinite(oneLotNumeric) && oneLotNumeric > 0
    ? `${Math.round(oneLotNumeric)}股`
    : "待计算";
  const rightsValueText = fmtPct(item.rights_value_pct);
  const sourceText = [
    `配债股${item.status ? ` · ${item.status}` : ""}`,
    `一手股数 ${oneLotText}`,
    `含权量 ${rightsValueText === "-" ? "待计算" : rightsValueText}`,
  ].join(" · ");
  return watchlistSourceNote(
    item.stock_price_date || item.announce_date || payload?.asof,
    sourceText,
  );
}

function xueqiuStockUrl(symbol) {
  const normalized = String(symbol || "").trim().toUpperCase();
  const match = normalized.match(/^(\d{6})(?:\.(SH|SZ|BJ))?$/);
  if (!match) return "";
  const code = match[1];
  const market = match[2]
    || (/^(?:920|[48])/.test(code) ? "BJ" : /^[69]/.test(code) ? "SH" : "SZ");
  return `https://xueqiu.com/S/${market}${code}`;
}

function fallbackSimilarityScore(row, config) {
  const current = Number(row.forecast_weight);
  const ceiling = Number(config?.similarity_score_ceiling);
  const contrast = Number(config?.similarity_score_contrast);
  if (Number.isFinite(current) && Number.isFinite(ceiling) && ceiling > 0 && Number.isFinite(contrast) && contrast > 0) {
    const normalized = Math.max(0, Math.min(1, current / ceiling));
    return (Math.log1p(contrast * normalized) / Math.log1p(contrast) * 100).toFixed(1);
  }
  if (row.similarity_score != null && !Number.isNaN(Number(row.similarity_score))) {
    return Number(row.similarity_score).toFixed(1);
  }
  return "-";
}

function renderSimilarPatternsPage() {
  const payload = state.similarPayload;
  const meta = document.querySelector("#similarMeta");
  const watchCount = document.querySelector("#similarWatchCount");
  const watchlist = document.querySelector("#similarWatchlist");
  const alertFilter = document.querySelector("#similarTriggeredAlertsOnly");
  if (alertFilter) alertFilter.checked = state.similarTriggeredAlertsOnly;
  const overview = document.querySelector("#similarSelectedOverview");
  const scenarioRows = document.querySelector("#similarScenarioRows");
  const modelList = document.querySelector("#similarSellModel");
  const topRows = document.querySelector("#similarTopRows");
  const detailTitle = document.querySelector("#similarDetailTitle");
  const detailMeta = document.querySelector("#similarDetailMeta");
  const modelMeta = document.querySelector("#similarModelMeta");
  const signalSummary = document.querySelector("#similarSignalSummary");
  if (!meta || !watchlist || !overview || !scenarioRows || !modelList || !topRows) return;
  syncSimilarLoadingControls();

  if (state.similarLoading && !payload) {
    meta.textContent = "正在计算自选池相似走势";
    if (signalSummary) signalSummary.innerHTML = `<article class="similar-summary-card loading"><span>策略共振</span><strong>分析中</strong><em>正在汇总其他策略命中</em></article>`;
    overview.innerHTML = `<article class="panel"><p class="subline">正在扫描历史相似片段...</p></article>`;
    return;
  }
  if (state.similarError && !payload) {
    meta.textContent = "自选池加载失败";
    if (signalSummary) signalSummary.innerHTML = `
      <article class="similar-summary-card error">
        <span>数据状态</span>
        <strong>加载失败</strong>
        <em>${state.similarError}</em>
      </article>
    `;
    watchlist.innerHTML = `<tr><td colspan="10" class="empty-cell">${state.similarError} · <button type="button" data-similar-retry>重新加载</button></td></tr>`;
    overview.innerHTML = "";
    return;
  }
  if (!payload) {
    meta.textContent = "切到自选池后加载";
    if (signalSummary) signalSummary.innerHTML = "";
    watchlist.innerHTML = `<tr><td colspan="10" class="empty-cell">切到自选池后加载</td></tr>`;
    overview.innerHTML = "";
    return;
  }

  const watch = payload.watchlist || [];
  const results = payload.results || [];
  const resonantResults = results.filter((item) => watchlistStrategyHits(item).length > 0);
  const totalStrategyHits = resonantResults.reduce((total, item) => total + watchlistStrategyHits(item).length, 0);
  const bullishCount = results.filter((item) => similarDecision(item, "next_1d").signal === "bullish").length;
  const rankedWatch = [...watch];
  const alertEntries = rankedWatch.map((item) => ({
    item,
    alertState: evaluateWatchlistAlert(item),
  }));
  const alertStateBySymbol = new Map(alertEntries.map(({ item, alertState }) => [item.symbol, alertState]));
  const configuredAlertCount = alertEntries.reduce((total, { alertState }) => total + alertState.count, 0);
  const triggeredAlertEntries = alertEntries.filter(({ alertState }) => alertState.triggered);
  const visibleWatch = state.similarTriggeredAlertsOnly
    ? triggeredAlertEntries.map(({ item }) => item)
    : rankedWatch;
  const triggeredReminderCount = triggeredAlertEntries.reduce(
    (total, { alertState }) => total + alertState.triggeredReminders.length,
    0,
  );
  const similarAnalysisRefreshing = ["running", "queued"].includes(state.latestRefreshStatus?.status)
    && ["all", "similar"].includes(state.latestRefreshStatus?.scope);
  meta.textContent = state.similarError
    ? `分析加载失败，笔记仍可编辑 · 自选 ${watch.length} 只`
    : state.similarLoading
      ? results.length
        ? `自选 ${watch.length} 只 · 正在后台刷新，当前显示上次结果`
        : `自选 ${watch.length} 只 · 正在加载分析，笔记可先编辑`
      : similarAnalysisRefreshing
        ? `自选 ${watch.length} 只 · 正在后台更新分析，当前结果继续保留`
      : payload.cache?.missing
        ? `自选 ${watch.length} 只 · 尚未生成分析，点击“刷新分析”开始后台计算`
        : payload.cache?.watchlist_changed
          ? `自选 ${watch.length} 只 · 自选池已变化，点击“刷新分析”更新结果`
      : `更新于 ${payload.generated_at || "-"} · 全池统一策略 · T+1 观望区 ${payload.config?.signal_bearish_max ?? 45}%～${payload.config?.signal_bullish_min ?? 55}% · 自选 ${watch.length} 只`;
  if (watchCount) watchCount.textContent = state.similarTriggeredAlertsOnly
    ? `${visibleWatch.length} / ${watch.length} 只股票`
    : `${watch.length} 只股票`;
  if (signalSummary) {
    signalSummary.innerHTML = `
      <article class="similar-summary-card primary">
        <span>多策略确认</span>
        <strong>${resonantResults.length} <small>/ ${watch.length} 只</small></strong>
        <em>${resonantResults.length ? `累计 ${totalStrategyHits} 次策略命中` : "暂未命中其他策略"}</em>
      </article>
      <article class="similar-summary-card">
        <span>T+1 看涨</span>
        <strong>${bullishCount} <small>只</small></strong>
        <em>来自相似走势统一模型</em>
      </article>
      <article class="similar-summary-card">
        <span>当前自选</span>
        <strong>${watch.length} <small>只</small></strong>
        <em>${configuredAlertCount ? `${configuredAlertCount} 个提醒 · ${triggeredReminderCount} 个触发` : "优先查看带“策略命中”的股票"}</em>
      </article>
    `;
  }
  watchlist.innerHTML = visibleWatch.map((item) => {
    const result = similarResultForSymbol(item.symbol);
    const target = result?.target || {};
    const snapshot = result?.latest_snapshot || {};
    const nextDay = similarForecastRow(result, "next_1d");
    const nextMonth = similarForecastRow(result, "next_1m");
    const nextDayDecision = similarDecision(result, "next_1d");
    const selectedClass = item.symbol === state.similarSelectedSymbol ? "active" : "";
    const strategyHits = watchlistStrategyHits(result);
    const resonanceClass = strategyHits.length ? "has-strategy-hit" : "";
    const xueqiuUrl = xueqiuStockUrl(item.symbol);
    const rawBuyScore = item.opportunity_score ?? item.buy_score;
    const rawHoldScore = item.holding_score ?? item.hold_score;
    const buyScore = rawBuyScore == null ? Number.NaN : Number(rawBuyScore);
    const holdScore = rawHoldScore == null ? Number.NaN : Number(rawHoldScore);
    const scoreDate = item.score_date || "-";
    const removePending = state.similarPendingRemovals.has(item.symbol);
    const alertState = alertStateBySymbol.get(item.symbol) || evaluateWatchlistAlert(item, result);
    return `
      <tr
        class="similar-watch-row ${selectedClass} ${resonanceClass} ${item.pinned ? "is-pinned" : ""}"
        data-similar-symbol="${item.symbol}"
        data-watchlist-symbol="${item.symbol}"
        data-watchlist-name="${escapeHtml(item.name || item.symbol)}"
        data-watchlist-note="${escapeHtml(item.note || "")}"
        data-watchlist-pinned="${item.pinned ? "true" : "false"}"
        draggable="true"
        tabindex="0"
        title="按住拖动排序；右键可置顶、设置提醒或删除"
      >
        <td class="similar-stock-cell">
          <strong>${item.name || item.symbol}${item.pinned ? `<span class="watchlist-pin-badge">置顶</span>` : ""}${watchlistAlertBell(item, alertState)}</strong>
          <span>${item.symbol} · ${item.industry || "-"}</span>
          <em>${target.target_date || "-"}</em>
        </td>
        <td class="similar-resonance-cell">
          <span class="similar-resonance-label">${strategyResonanceLabel(result)}</span>
          ${watchlistStrategyBadges(result)}
        </td>
        <td class="similar-score-cell" title="历史模型评分日期 ${scoreDate}">
          <strong>${Number.isFinite(buyScore) ? buyScore.toFixed(1) : "—"}</strong>
          <span>买入分</span>
        </td>
        <td class="similar-score-cell" title="历史模型评分日期 ${scoreDate}">
          <strong>${Number.isFinite(holdScore) ? holdScore.toFixed(1) : "—"}</strong>
          <span>持有分</span>
        </td>
        <td class="similar-market-cell">
          <strong>${fmtPrice(snapshot.close)}</strong>
          <span>20日 ${fmtPct(snapshot.ret_20d)}</span>
          <em>回撤 ${fmtPct(snapshot.drawdown_60d)} · 量比 ${snapshot.vol_ratio20 ?? "-"}</em>
        </td>
        <td class="similar-decision-cell">
          <strong class="similar-signal-${nextDayDecision.signal || "observe"}">${similarSignalLabel(nextDayDecision.signal)}</strong>
          <span>上涨概率 ${fmtPct(nextDay.selected_up_probability ?? nextDay.calibrated_up_probability ?? nextDay.up_probability)} · ${similarProbabilityPolicyLabel(nextDay)}</span>
          <em>${result?.optimization_summary?.effective_sample_size ?? result?.scan_summary?.matched_cases ?? "-"} 个有效样本</em>
        </td>
        <td class="similar-medium-cell">
          <strong>${fmtPct(nextMonth.selected_up_probability ?? nextMonth.calibrated_up_probability ?? nextMonth.up_probability)}</strong>
          <span>1月上涨概率 · ${similarProbabilityPolicyLabel(nextMonth)}</span>
          <em>收益中位 ${fmtPct(nextMonth.median)}</em>
        </td>
        <td class="similar-note-cell">
          <button type="button" class="similar-note-button" data-similar-note="${item.symbol}" aria-label="编辑 ${escapeHtml(item.name || item.symbol)} 的笔记">
            <strong>${item.note ? "查看 / 编辑" : "写笔记"}</strong>
            <span>${item.note ? escapeHtml(item.note) : "记录操作计划、关注价位等"}</span>
          </button>
        </td>
        <td class="similar-xueqiu-cell">
          ${xueqiuUrl ? `
            <a class="xueqiu-stock-link" data-similar-xueqiu href="${escapeHtml(xueqiuUrl)}" target="_blank" rel="noopener noreferrer" aria-label="在雪球查看 ${escapeHtml(item.name || item.symbol)}">
              雪球
            </a>
          ` : `<span class="xueqiu-stock-unavailable">—</span>`}
        </td>
        <td class="similar-row-actions">
          <button type="button" data-similar-remove="${item.symbol}" ${removePending ? "disabled" : ""}>
            ${removePending ? "删除中" : "删除"}
          </button>
        </td>
      </tr>
    `;
  }).join("") || `<tr><td colspan="10" class="empty-cell">${state.similarTriggeredAlertsOnly && watch.length
    ? "暂无触发提醒的股票，关闭筛选可查看全部自选"
    : "暂无自选股票，请在上方输入股票代码加入"}</td></tr>`;

  const selectedWatchItem = similarWatchItem(state.similarSelectedSymbol);
  const selected = selectedSimilarResult();
  overview.innerHTML = selected ? (() => {
    const item = selected;
    const target = item.target || {};
    const snapshot = item.latest_snapshot || {};
    const forecast = item.optimized_forecast?.length ? item.optimized_forecast : (item.forecast || []);
    const nextDecision = similarDecision(item, "next_1d");
    const validation = (item.validation_summary || []).find((row) => row.horizon === "next_1d") || {};
    const strategyHits = watchlistStrategyHits(item);
    return `
      <article class="similar-card active ${strategyHits.length ? "has-strategy-hit" : ""}">
        <div class="similar-card-head">
          <div>
            <span class="similar-detail-kicker">当前决策</span>
            <strong>${target.name || target.symbol}</strong>
            <span>${target.symbol} · ${target.target_date || "-"}</span>
          </div>
          <span class="similar-resonance-label">${strategyResonanceLabel(item)}</span>
        </div>
        <div class="similar-decision-banner similar-signal-${nextDecision.signal || "observe"}">
          <strong>T+1 ${similarSignalLabel(nextDecision.signal)}</strong>
          <span>${item.market_regime || "neutral"} / 行业 ${item.industry_regime || "neutral"}${nextDecision.risk_gate === "blocked" ? ` · 风险闸门：${(nextDecision.reasons || []).join("、")}` : ""}</span>
        </div>
        <div class="watchlist-strategy-summary ${strategyHits.length ? "has-hits" : ""}">
          <div><span>策略依据</span><strong>${strategyHits.length ? `${strategyHits.length} 个其他策略同时命中` : "暂无其他策略确认"}</strong></div>
          ${watchlistStrategyBadges(item, true)}
        </div>
        <div class="similar-snapshot">
          <div><span>收盘</span><strong>${fmtPrice(snapshot.close)}</strong></div>
          <div><span>20日涨跌</span><strong>${fmtPct(snapshot.ret_20d)}</strong></div>
          <div><span>60日回撤</span><strong>${fmtPct(snapshot.drawdown_60d)}</strong></div>
          <div><span>量比</span><strong>${snapshot.vol_ratio20 ?? "-"}</strong></div>
        </div>
        <div class="similar-forecast">
          ${forecast.map((row) => {
            const rowDecision = similarDecision(item, row.horizon);
            return `
            <div class="similar-forecast-row">
              <span>${similarForecastLabel(row.horizon)} 选择上涨 ${fmtPct(row.selected_up_probability ?? row.calibrated_up_probability ?? row.up_probability)} · ${similarProbabilityPolicyLabel(row)}</span>
              <strong>${rowDecision.bearish_max ?? "-"}/${rowDecision.bullish_min ?? "-"} · 中位 ${fmtPct(row.median)}</strong>
            </div>
          `}).join("")}
        </div>
        <div class="similar-validation-strip">
          <span>2025+ T+1 验证</span>
          <strong>本股覆盖 ${fmtPct(validation.selected_model_coverage ?? validation.coverage)} · 命中 ${fmtPct(validation.selected_model_accuracy ?? validation.direction_accuracy)}</strong>
          <small>全池命中 ${fmtPct(validation.global_model_accuracy)} · ${similarProbabilitySourceLabel(validation.selected_model)}</small>
        </div>
      </article>
    `;
  })() : selectedWatchItem ? `
    <article class="similar-card active">
      <div class="similar-card-head">
        <div>
          <span class="similar-detail-kicker">当前选择</span>
          <strong>${escapeHtml(selectedWatchItem.name || selectedWatchItem.symbol)}</strong>
          <span>${escapeHtml(selectedWatchItem.symbol)} · ${escapeHtml(selectedWatchItem.industry || "-")}</span>
        </div>
      </div>
      <div class="similar-decision-banner">
        <strong>分析结果待更新</strong>
        <span>新加入自选池，后台分析完成后将在这里显示量价情景</span>
      </div>
    </article>
  ` : `<article class="panel"><p class="subline">暂无分析结果，点击刷新分析</p></article>`;

  if (!selected) {
    if (detailTitle) detailTitle.textContent = selectedWatchItem
      ? `${selectedWatchItem.name || selectedWatchItem.symbol} 分析待更新`
      : "选择股票";
    if (detailMeta) detailMeta.textContent = selectedWatchItem
      ? `${selectedWatchItem.symbol} · 暂无相似走势结果`
      : "查看 T+1 量价情景";
    const emptyMessage = selectedWatchItem ? "等待后台分析结果" : "暂无数据";
    scenarioRows.innerHTML = `<tr><td colspan="7" class="empty-cell">${emptyMessage}</td></tr>`;
    modelList.innerHTML = `<p class="subline">${selectedWatchItem ? "等待后台模型结果" : "暂无模型结果"}</p>`;
    topRows.innerHTML = `<tr><td colspan="8" class="empty-cell">${emptyMessage}</td></tr>`;
    return;
  }

  if (detailTitle) detailTitle.textContent = `${selected.target?.name || selected.target?.symbol} T+1 情景`;
  if (detailMeta) detailMeta.textContent = `${selected.target?.symbol} · ${selected.scan_summary?.matched_cases || 0} 个相似阶段`;
  scenarioRows.innerHTML = sortT1ScenarioRows(selected.t1_scenario_plan).map((row) => `
    <tr>
      <td>${row.t1_return_bucket}</td>
      <td>${row.t1_volume_bucket}</td>
      <td>${row.sample_count}</td>
      <td>${fmtPct(row.hit_up_3d_prob)}</td>
      <td>${fmtPct(row.hit_down_3d_prob)}</td>
      <td>${fmtPct(row.median_fwd_20d)}</td>
      <td class="${similarActionClass(row.action)}">${row.action}</td>
    </tr>
  `).join("") || `<tr><td colspan="7" class="empty-cell">暂无情景样本</td></tr>`;

  const summary = selected.sell_model_summary || {};
  if (modelMeta) modelMeta.textContent = `${summary.status || "-"} · 样本 ${summary.sample_count || 0} · 止盈 ${fmtPct(summary.take_profit_3d)} / 止损 ${fmtPct(summary.stop_loss_3d)}`;
  modelList.innerHTML = (selected.sell_model_plan || []).map((row) => `
    <div class="similar-model-item">
      <div>
        <strong>${row.scenario}</strong>
        <span>T+1 ${fmtPct(row.t1_return)} · 量比 ${row.t1_volume_ratio}</span>
      </div>
      <div>
        <span>上冲 ${fmtPct(row.model_hit_up_3d_prob)} / 下破 ${fmtPct(row.model_hit_down_3d_prob)}</span>
        <strong class="${similarActionClass(row.recommendation)}">${row.recommendation}</strong>
      </div>
    </div>
  `).join("") || `<p class="subline">模型样本不足</p>`;

  const topCases = selected.top_cases || [];
  topRows.innerHTML = topCases.map((row) => `
    <tr>
      <td>${row.rank}</td>
      <td>${row.name || row.symbol}<br><span class="subline">${row.symbol}</span></td>
      <td>${row.industry || "-"}</td>
      <td>${row.date || "-"}</td>
      <td><strong>${fallbackSimilarityScore(row, payload.config)}</strong></td>
      <td>${fmtPct(row.fwd_1d)}</td>
      <td>${fmtPct(row.fwd_20d)}</td>
      <td>${fmtPct(row.fwd_60d)}</td>
    </tr>
  `).join("") || `<tr><td colspan="8" class="empty-cell">暂无相似阶段</td></tr>`;
}

function similarWatchItem(symbol) {
  return (state.similarPayload?.watchlist || []).find((item) => item.symbol === symbol) || null;
}

function positionSimilarNoteTooltip(clientX, clientY) {
  const tooltip = document.querySelector("#similarNoteTooltip");
  if (!tooltip || tooltip.hidden) return;
  const gap = 12;
  const width = tooltip.offsetWidth || 320;
  const height = tooltip.offsetHeight || 100;
  tooltip.style.left = `${Math.max(gap, Math.min(clientX + gap, window.innerWidth - width - gap))}px`;
  tooltip.style.top = `${Math.max(gap, Math.min(clientY + gap, window.innerHeight - height - gap))}px`;
}

function showSimilarNoteTooltip(row, clientX, clientY) {
  const tooltip = document.querySelector("#similarNoteTooltip");
  const item = similarWatchItem(row?.dataset.similarSymbol);
  if (!tooltip || !item?.note) return;
  tooltip.querySelector("strong").textContent = `${item.name || item.symbol} · 笔记与操作计划`;
  tooltip.querySelector("p").textContent = item.note;
  tooltip.hidden = false;
  row.setAttribute("aria-describedby", "similarNoteTooltip");
  positionSimilarNoteTooltip(clientX, clientY);
}

function hideSimilarNoteTooltip(row = null) {
  const tooltip = document.querySelector("#similarNoteTooltip");
  if (tooltip) tooltip.hidden = true;
  row?.removeAttribute("aria-describedby");
}

async function loadLongStockPool(options = {}) {
  const requestedVariant = state.longVariant;
  state.longLoading = true;
  state.longError = "";
  renderLongStockPool();
  const query = new URLSearchParams();
  if (requestedVariant !== "blood_chip") query.set("variant", requestedVariant);
  if (state.signalDate) query.set("signal_date", state.signalDate);
  if (options.refresh) query.set("refresh", "true");
  const endpoint = requestedVariant === "blood_chip"
    ? `/long/blood-chip?${query.toString()}`
    : `/long/stock-pool?${query.toString()}`;
  const request = beginWorkspaceRequest("long", endpoint);
  try {
    const requestOptions = workspaceRequestOptions(options);
    if (!options.refresh) requestOptions.timeoutMs = 120000;
    const payload = await fetchJson(endpoint, requestOptions);
    if (!isCurrentWorkspaceRequest(request)) return;
    state.longPayload = payload;
    state.longError = "";
  } catch (error) {
    if (!isCurrentWorkspaceRequest(request)) return;
    state.longError = error?.message || "长线股票池加载失败";
    showError(error);
    throw error;
  } finally {
    if (!isCurrentWorkspaceRequest(request)) return;
    state.longLoading = false;
    renderLongOverview();
    renderLongStockPool();
  }
}

async function loadTransitionPlan() {
  state.bydLoading = true;
  state.transitionError = "";
  marketStrategyCatalogError = false;
  renderTransitionPage();
  const endpoint = `/transition/plan?strategy=${encodeURIComponent(state.transitionStrategy)}`;
  const request = beginWorkspaceRequest("byd", endpoint);
  try {
    const payload = await fetchJson(endpoint, { timeoutMs: 60000 });
    if (!isCurrentWorkspaceRequest(request)) return;
    state.bydPayload = payload;
  } catch (error) {
    if (!isCurrentWorkspaceRequest(request)) return;
    state.bydPayload = null;
    state.transitionError = error.message || "次日计划暂不可用";
    throw error;
  } finally {
    if (!isCurrentWorkspaceRequest(request)) return;
    state.bydLoading = false;
    renderTransitionPage();
  }
}

async function loadConvertibleBondPlan(options = {}) {
  state.cbLoading = true;
  renderConvertibleBondPage();
  const query = new URLSearchParams();
  if (state.signalDate) query.set("trade_date", state.signalDate);
  query.set("limit", "18");
  if (options.refresh) query.set("refresh", "true");
  const endpoint = `/convertible-bonds/plan?${query.toString()}`;
  const request = beginWorkspaceRequest("cb", endpoint);
  try {
    const requestOptions = workspaceRequestOptions(options);
    if (!options.refresh) requestOptions.timeoutMs = 60000;
    const payload = await fetchJson(endpoint, requestOptions);
    if (!isCurrentWorkspaceRequest(request)) return;
    state.cbPayload = payload;
    const plans = state.cbPayload.strategy_plans || [];
    if (!state.selectedCbStrategy && plans.length) {
      state.selectedCbStrategy = "all";
    }
    const groups = cbCandidateGroups(state.selectedCbStrategy || "all");
    if (!state.selectedCbCode && groups.length) {
      state.selectedCbCode = groups[0].ts_code;
    }
    if (state.selectedCbCode && !groups.some((item) => item.ts_code === state.selectedCbCode)) {
      state.selectedCbCode = groups[0]?.ts_code || null;
    }
  } catch (error) {
    if (!isCurrentWorkspaceRequest(request)) return;
    showError(error);
    throw error;
  } finally {
    if (!isCurrentWorkspaceRequest(request)) return;
    state.cbLoading = false;
    renderConvertibleBondPage();
  }
}

async function loadConvertibleBondAllotments(options = {}) {
  state.cbAllotmentLoading = true;
  state.cbAllotmentError = "";
  renderConvertibleBondAllotments();
  const query = new URLSearchParams();
  query.set("stage_scope", "pipeline");
  const endpoint = `/convertible-bonds/allotments?${query.toString()}`;
  const request = beginWorkspaceRequest("cbAllotment", endpoint);
  try {
    const payload = await fetchJson(
      endpoint,
      workspaceRequestOptions(options)
    );
    if (!isCurrentWorkspaceRequest(request)) return;
    state.cbAllotmentPayload = payload;
  } catch (error) {
    if (!isCurrentWorkspaceRequest(request)) return;
    state.cbAllotmentError = error.message;
    showError(error);
    throw error;
  } finally {
    if (!isCurrentWorkspaceRequest(request)) return;
    state.cbAllotmentLoading = false;
    renderConvertibleBondAllotments();
  }
}

function activeCbPlan() {
  const payload = state.cbPayload;
  if (!payload) return null;
  const plans = payload.strategy_plans || [];
  if (!plans.length) return payload;
  if (state.selectedCbStrategy === "all") return payload;
  const selected = plans.find((plan) => plan.strategy?.key === state.selectedCbStrategy);
  return selected || plans[0];
}

function cbStrategyPlans() {
  const payload = state.cbPayload;
  if (!payload) return [];
  return payload.strategy_plans?.length ? payload.strategy_plans : [payload];
}

function cbCandidateGroups(filterKey = "all") {
  const groups = new Map();
  cbStrategyPlans().forEach((plan) => {
    const strategy = plan.strategy || {};
    const include = filterKey === "all" || strategy.key === filterKey;
    (plan.candidates || []).forEach((candidate) => {
      const code = candidate.ts_code;
      if (!code) return;
      if (!groups.has(code)) {
        groups.set(code, {
          ...candidate,
          strategies: [],
          allStrategies: [],
          strategyCandidates: [],
        });
      }
      const group = groups.get(code);
      const hit = {
        key: strategy.key,
        name: strategy.name || strategy.key || "-",
        style: strategy.style || "策略",
        candidate,
        plan,
      };
      group.allStrategies.push(hit);
      if (include) {
        group.strategies.push(hit);
        group.strategyCandidates.push(candidate);
      }
    });
  });
  return Array.from(groups.values())
    .filter((group) => group.strategies.length)
    .map((group) => {
      const primary = group.strategyCandidates[0] || group.allStrategies[0]?.candidate || group;
      return {
        ...primary,
        strategies: group.strategies,
        allStrategies: group.allStrategies,
      };
    });
}

async function loadCalendar(options = {}) {
  const request = beginWorkspaceRequest("calendar", "/selector/calendar?start=2020-01-01");
  let payload;
  try {
    payload = await fetchJson(request.queryKey, { timeoutMs: 15000 });
  } catch (error) {
    if (!isCurrentWorkspaceRequest(request)) return;
    throw error;
  }
  if (!isCurrentWorkspaceRequest(request)) return;
  state.calendar = payload;
  const latestPageDate = state.activePage === "chan"
    ? (state.calendar.latest_chan_snapshot_date || state.calendar.latest_chan_signal_date)
    : state.activePage === "long" && state.longVariant === "value_kdj"
    ? state.calendar.latest_long_signal_date : state.calendar.latest_signal_date;
  if (!state.signalDate && latestPageDate) {
    setWorkspaceSignalDate(latestPageDate);
    const input = document.querySelector("#signalDateInput");
    if (input) input.value = state.signalDate;
    if (options.loadPage !== false) loadActivePageData();
  }
  if (!state.calendarMonth) {
    state.calendarMonth = (state.signalDate || latestPageDate || state.calendar.latest_signal_date || "").slice(0, 7);
  }
  renderCalendar();
  renderDateStatus();
}

async function loadChanModelStrategy(options = {}) {
  const query = new URLSearchParams({ top_n: String(options.topN || 20) });
  if (!state.signalDate) {
    setWorkspaceSignalDate(state.calendar?.latest_chan_snapshot_date
      || state.calendar?.latest_chan_signal_date
      || state.calendar?.latest_signal_date
      || "");
  }
  setWorkspaceSignalDate(applySelectableSignalDate(state.signalDate));
  if (state.signalDate) query.set("signal_date", state.signalDate);
  if (options.refresh) query.set("refresh", "true");
  const endpoint = `/chan/strategy-plan?${query.toString()}`;
  const request = beginWorkspaceRequest("chan", endpoint);
  let resolvedSignalDate = state.signalDate;
  state.chanLoading = true;
  renderChanModelPage();
  try {
    const payload = await fetchJson(endpoint, workspaceRequestOptions(options));
    if (!isCurrentWorkspaceRequest(request)) return;
    state.chanPayload = payload;
    resolvedSignalDate = resolvedSignalDate || payload?.signal_date || "";
    const rows = state.chanPayload?.candidates || [];
    if (!rows.some((item) => item.symbol === state.chanSelectedSymbol)) {
      state.chanSelectedSymbol = rows[0]?.symbol || null;
    }
  } catch (error) {
    if (!isCurrentWorkspaceRequest(request)) return;
    throw error;
  } finally {
    if (!isCurrentWorkspaceRequest(request)) return;
    state.chanLoading = false;
    setWorkspaceSignalDate(resolvedSignalDate, "chan");
    const dateInput = document.querySelector("#signalDateInput");
    if (dateInput) dateInput.value = state.signalDate;
    renderChanModelPage();
  }
}

function chanCandidates() {
  return state.chanPayload?.candidates || [];
}

function selectedChanCandidate() {
  return chanCandidates().find((item) => item.symbol === state.chanSelectedSymbol) || chanCandidates()[0] || null;
}

function chanRuleLabel(item) {
  if (!item?.rule_name && !item?.rule_id) return "-";
  return item.rule_name || (item.rule_id === "chan_model_primary" ? "主策略" : "扩容策略");
}

function chanMetricCard(label, value, subtext = "") {
  return `
    <article class="signal-card chan-mini-card">
      <span>${label}</span>
      <strong>${value}</strong>
      ${subtext ? `<p>${subtext}</p>` : ""}
    </article>
  `;
}

function renderChanModelPage() {
  const payload = state.chanPayload;
  const rows = chanCandidates();
  const selected = selectedChanCandidate();
  const meta = document.querySelector("#chanPlanMeta");
  const count = document.querySelector("#chanCandidateCount");
  const metrics = document.querySelector("#chanMetrics");
  const tbody = document.querySelector("#chanRows");
  const detail = document.querySelector("#chanDetail");
  const detailTitle = document.querySelector("#chanDetailTitle");
  const detailMeta = document.querySelector("#chanDetailMeta");
  const notes = document.querySelector("#chanNotes");
  if (meta) {
    meta.textContent = state.chanLoading
      ? "正在加载缠论模型候选"
      : payload
      ? `${payload.signal_date || "-"} 收盘后分析 · T+1 开盘条件触发买入`
      : "等待加载";
  }
  if (count) count.textContent = state.chanLoading ? "加载中" : `${rows.length} 只候选`;
  if (metrics) {
    const primary = payload?.oot_primary || {};
    const expanded = payload?.oot_expanded || {};
    metrics.innerHTML = payload ? `
      <div class="chan-performance-title">
        <strong>历史样本表现</strong>
        <span>OOT · 持有 10 日</span>
      </div>
      <div class="chan-performance-item">
        <span>主策略</span>
        <strong>${fmtPct(primary.avg_return_10d)}</strong>
        <em>胜率 ${fmtRate(primary.win_rate_10d)} · PF ${Number(primary.profit_factor_10d || 0).toFixed(2)}</em>
      </div>
      <div class="chan-performance-item">
        <span>扩容策略</span>
        <strong>${fmtPct(expanded.avg_return_10d)}</strong>
        <em>胜率 ${fmtRate(expanded.win_rate_10d)} · PF ${Number(expanded.profit_factor_10d || 0).toFixed(2)}</em>
      </div>
    ` : `
      <div class="chan-performance-title"><strong>历史样本表现</strong><span>${state.chanLoading ? "加载中" : "-"}</span></div>
    `;
  }
  if (tbody) {
    tbody.innerHTML = rows.length ? rows.map((item) => `
      <tr class="${item.symbol === state.chanSelectedSymbol ? "selected-row" : ""}" data-chan-symbol="${item.symbol}" data-watchlist-symbol="${item.symbol}" data-watchlist-name="${item.name || ""}" data-watchlist-note="${escapeHtml(watchlistSourceNote(payload?.signal_date || item.date, `触发 ${chanRuleLabel(item)}`))}" tabindex="0">
        <td><strong>${escapeHtml(item.symbol)}</strong><span>${escapeHtml(item.name || "")}</span>${xueqiuStockUrl(item.symbol) ? `<a class="xueqiu-stock-link" data-chan-xueqiu href="${escapeHtml(xueqiuStockUrl(item.symbol))}" target="_blank" rel="noopener noreferrer" aria-label="在雪球查看 ${escapeHtml(item.name || item.symbol)}">雪球 ↗</a>` : '<span class="xueqiu-stock-unavailable">—</span>'}</td>
        <td><span class="tag ${item.rule_id === "chan_model_primary" ? "strong" : ""}">${chanRuleLabel(item)}</span></td>
        <td>${Number(item.rank_score || 0).toFixed(3)}</td>
        <td>
          <div class="score-stack">
            <strong>${fmtRate(item.pred_good)}</strong>
            <em>大收益 ${fmtRate(item.pred_big10)}</em>
          </div>
        </td>
        <td>${Number(item.chan_score || 0).toFixed(1)}</td>
        <td>${item.entry_gap_pct == null ? escapeHtml(item.execution_label || "待开盘核验") : `${fmtPct(item.entry_gap_pct, 1)}<br><span>${escapeHtml(item.execution_label || "")}</span>`}</td>
        <td>${fmtWeight(item.position_pct)}</td>
      </tr>
    `).join("") : `<tr><td colspan="7" class="empty-cell">${state.chanLoading ? "正在加载候选" : "暂无缠论模型候选"}</td></tr>`;
  }
  if (detailTitle) detailTitle.textContent = selected ? `${selected.symbol} ${selected.name || ""}` : "选择候选";
  if (detailMeta) detailMeta.textContent = selected ? `${chanRuleLabel(selected)} · ${selected.signal_name || "缠论结构信号"} · ${selected.execution_label || ""}` : "";
  if (detail) {
    detail.innerHTML = selected ? `
      <div class="signal-cards chan-detail-cards">
        <article class="signal-card">
          <div class="signal-card-head">
            <div>
              <span>${selected.industry || "未分类行业"}</span>
              <h4>${selected.rule_description || selected.structure_note || "模型筛选候选"}</h4>
            </div>
            <span>排名 ${Number(selected.rank_score || 0).toFixed(3)}</span>
          </div>
          <div class="metric-strip">
            <span>10日预测胜率 ${fmtRate(selected.pred_win10)}</span>
            <span>好交易概率 ${fmtRate(selected.pred_good)}</span>
            <span>大收益概率 ${fmtRate(selected.pred_big10)}</span>
            <span>最大仓位 ${fmtWeight(selected.position_pct)}</span>
          </div>
        </article>
        <div class="chan-mini-grid">
          ${chanMetricCard("信号收盘", fmtPrice(selected.close), "T日收盘后确认")}
          ${chanMetricCard("中枢区间", `${fmtPrice(selected.center_low)}-${fmtPrice(selected.center_high)}`, `宽度 ${fmtRate(selected.center_width)}`)}
          ${chanMetricCard("T+1 开盘跳空", fmtPct(selected.entry_gap_pct, 1), selected.execution_label || "待开盘核验")}
          ${chanMetricCard("笔振幅", fmtRate(selected.stroke_amplitude), "过滤过热结构")}
        </div>
        <article class="signal-card">
          <div class="signal-grid">
            <div>
              <span>买入计划</span>
              <p>${formatBuyPlanText(selected.buy_plan || "T+1 开盘满足条件后买入；不满足则空仓观察。")}</p>
            </div>
            <div>
              <span>卖出计划</span>
              <p>${selected.sell_plan || "T+2 起根据止盈、止损和持仓天数规则处理。"}</p>
            </div>
            <div>
              <span>结构备注</span>
              <p>${selected.structure_note || selected.signal_name || "等待更多结构信息。"}</p>
            </div>
          </div>
        </article>
      </div>
    ` : `<div class="empty-state">${state.chanLoading ? "正在加载缠论策略候选" : "暂无候选"}</div>`;
  }
  if (notes) notes.innerHTML = (payload?.execution_notes || payload?.notes || []).map((item) => `<li>${escapeHtml(item)}</li>`).join("");
}

function monthOffset(month, offset) {
  const [year, monthValue] = month.split("-").map(Number);
  const date = new Date(Date.UTC(year, monthValue - 1 + offset, 1));
  return date.toISOString().slice(0, 7);
}

function monthLabel(month) {
  const [year, monthValue] = month.split("-");
  return `${year}年${monthValue}月`;
}

function filteredStocks() {
  const rows = state.payload?.stocks || [];
  const q = state.query.trim().toLowerCase();
  const filtered = q ? rows.filter((item) => (
    item.symbol.toLowerCase().includes(q)
    || (item.name || "").toLowerCase().includes(q)
    || (item.industry || "").toLowerCase().includes(q)
    || item.matched_families.join(",").toLowerCase().includes(q)
  )) : [...rows];
  const sortKey = SHORT_SCORE_SORT_FIELDS.has(state.shortSort?.key)
    ? state.shortSort.key
    : "model_score_normalized";
  const direction = state.shortSort?.direction === "asc" ? 1 : -1;
  return filtered.sort((left, right) => {
    const leftValue = Number(left?.[sortKey]);
    const rightValue = Number(right?.[sortKey]);
    const leftMissing = left?.[sortKey] == null || !Number.isFinite(leftValue);
    const rightMissing = right?.[sortKey] == null || !Number.isFinite(rightValue);
    if (leftMissing !== rightMissing) return leftMissing ? 1 : -1;
    if (!leftMissing && leftValue !== rightValue) return direction * (leftValue - rightValue);
    return String(left.symbol || "").localeCompare(String(right.symbol || ""));
  });
}

function renderShortScoreSortHeaders() {
  document.querySelectorAll("[data-short-score-sort]").forEach((button) => {
    const active = button.dataset.shortScoreSort === state.shortSort?.key;
    const direction = active ? state.shortSort.direction : null;
    const indicator = button.querySelector("span");
    if (indicator) indicator.textContent = direction === "desc" ? "↓" : direction === "asc" ? "↑" : "↕";
    button.classList.toggle("active", active);
    const header = button.closest("th");
    if (header) header.setAttribute("aria-sort", direction === "desc" ? "descending" : direction === "asc" ? "ascending" : "none");
  });
}

function shortScoreRankText(item, prefix) {
  const rawRank = item?.[`${prefix}_score_rank`];
  const rawCount = item?.[`${prefix}_score_rank_count`];
  const rank = rawRank == null ? Number.NaN : Number(rawRank);
  const count = rawCount == null ? Number.NaN : Number(rawCount);
  if (!Number.isFinite(rank) || !Number.isFinite(count) || count <= 0) return "暂无排名";
  return `第 ${rank} / ${count}`;
}

function shortScoreValue(item, prefix) {
  const rawValue = item?.[`${prefix}_score_normalized`];
  const value = rawValue == null ? Number.NaN : Number(rawValue);
  return Number.isFinite(value) ? value.toFixed(1) : "—";
}

function selectedStock() {
  const rows = filteredStocks();
  return rows.find((item) => item.symbol === state.selectedSymbol) || rows[0] || null;
}

function shortStrategySide(item, group) {
  const payloadSide = item.matched_group_sides?.[group];
  if (SHORT_STRATEGY_SIDE_META[payloadSide]) return payloadSide;
  const configuredSide = (state.payload?.available_strategies || [])
    .find((strategy) => strategy.key === group)?.side;
  if (SHORT_STRATEGY_SIDE_META[configuredSide]) return configuredSide;
  return SHORT_STRATEGY_SIDE_BY_GROUP[group] || "";
}

function renderShortStrategyTags(item) {
  const labels = Array.isArray(item.matched_families) ? item.matched_families : [];
  const groups = Array.isArray(item.matched_groups) ? item.matched_groups : [];
  return labels.map((family, index) => {
    const group = groups[index] || "";
    const side = shortStrategySide(item, group);
    const meta = SHORT_STRATEGY_SIDE_META[side];
    if (!meta) return `<span class="tag">${escapeHtml(family)}</span>`;
    return `
      <span class="tag short-strategy-tag short-strategy-${side}" data-strategy-side="${side}" title="${escapeHtml(meta.label)}" aria-label="${escapeHtml(family)}，${escapeHtml(meta.label)}">
        <small aria-hidden="true">${meta.badge}</small>
        <span>${escapeHtml(family)}</span>
      </span>
    `;
  }).join("");
}

function renderHeader() {
  const actualDate = state.payload?.signal_date || "";
  const requestedDate = state.signalDate || actualDate;
  const dateText = requestedDate && actualDate && requestedDate !== actualDate
    ? `选择 ${requestedDate}，实际使用本地最新可用 ${actualDate} 收盘后选股`
    : (actualDate ? `${actualDate} 收盘后选股` : "");
  document.querySelector("#generatedAt").textContent = state.activePage === "plans"
    ? (state.operationPlansLoading ? "加载计划中" : "计划本已就绪")
    : state.loading ? "正在加载" : (state.payload ? `更新于 ${state.payload.generated_at}` : "加载中");
  document.querySelector("#signalDate").textContent = state.payload ? dateText : "";
  document.querySelector("#executionDate").textContent = state.payload?.execution_date || "";
  if (state.loading) {
    document.querySelector("#stockCount").textContent = "加载中";
  } else {
    const shown = filteredStocks().length;
    const total = Number(state.payload?.total_stock_count || shown);
    const allActionable = Number(state.payload?.all_actionable_stock_count || total);
    const complete = Number(state.payload?.complete_stock_count || total);
    const limit = Number(state.payload?.display_limit || shown);
    const sideLabel = state.shortSideFilter === "left" ? "左侧" : "右侧";
    document.querySelector("#stockCount").textContent = state.shortSideFilter !== "all"
      ? `展示 ${shown} / ${sideLabel}可操作 ${total} / 全部 ${allActionable} / 完整 ${complete} 只`
      : complete > total
      ? `展示 ${shown} / 可操作 ${total} / 完整 ${complete} 只`
      : total > shown || total > limit
      ? `展示 ${shown} / 可操作 ${total} 只`
      : `${shown} 只股票`;
  }
}

function renderShortSideFilter() {
  document.querySelectorAll("[data-short-side]").forEach((button) => {
    const active = button.dataset.shortSide === state.shortSideFilter;
    button.classList.toggle("active", active);
    button.setAttribute("aria-pressed", String(active));
    button.disabled = state.loading;
  });
}

function renderCalendar() {
  const wrap = document.querySelector("#dateCalendar");
  const panel = document.querySelector("#calendarPanel");
  const toggle = document.querySelector("#calendarToggle");
  const monthLabelEl = document.querySelector("#calendarMonthLabel");
  if (!wrap || !state.calendar) return;
  if (panel) panel.classList.toggle("open", state.calendarOpen);
  if (toggle) toggle.textContent = state.calendarOpen ? "收起" : "选择日期";
  const selected = state.signalDate || state.payload?.signal_date || state.calendar.latest_signal_date || "";
  const currentMonth = state.calendarMonth || selected.slice(0, 7);
  if (monthLabelEl) monthLabelEl.textContent = monthLabel(currentMonth);
  const exactLongDate = state.activePage === "long" && state.longVariant === "value_kdj";
  const monthDays = (state.calendar.days || []).filter((day) => day.date.startsWith(currentMonth));
  const firstDay = monthDays[0]?.date || `${currentMonth}-01`;
  const leadingBlanks = new Date(`${firstDay}T00:00:00`).getDay();
  const blanks = Array.from({ length: leadingBlanks }, () => `<span class="calendar-empty"></span>`).join("");
  wrap.innerHTML = blanks + monthDays.map((day) => {
    const active = day.date === selected || (!state.signalDate && day.date === state.payload?.signal_date);
    const status = exactLongDate && day.is_open ? (state.longPayload?.signal_date === day.date ? "ready" : "open_missing_data")
      : state.activePage === "chan" && day.is_open
      ? (day.has_chan_model_strategy || day.has_chan_model_strategy_snapshot ? "ready" : "open_missing_data")
      : day.status;
    const label = exactLongDate && day.is_open ? "查询当日筛选结果"
      : state.activePage === "chan" && day.is_open
      ? (day.has_chan_model_strategy || day.has_chan_model_strategy_snapshot ? "缠论已生成" : "缠论无候选")
      : day.label;
    return `
      <button
        class="calendar-day ${status} ${active ? "selected" : ""}"
        data-date="${day.date}"
        type="button"
        ${day.disabled ? "disabled" : ""}
        title="${day.date} · ${label}${!exactLongDate && day.effective_signal_date && day.effective_signal_date !== day.date ? ` · 实际使用 ${day.effective_signal_date}` : ""}"
      >
        <span>${day.date.slice(5)}</span>
      </button>
    `;
  }).join("");
  wrap.querySelectorAll("button[data-date]:not(:disabled)").forEach((button) => {
    button.addEventListener("click", async () => {
      state.userSelectedSignalDate = true;
      setWorkspaceSignalDate(applySelectableSignalDate(button.dataset.date));
      state.calendarOpen = false;
      state.selectedSymbol = null;
      const input = document.querySelector("#signalDateInput");
      if (input) input.value = state.signalDate;
      renderDateStatus();
      renderCalendar();
      if (state.activePage === "long") {
        state.longPayload = null;
        await loadLongStockPool().catch(showError);
      } else if (state.activePage === "chan") {
        state.chanPayload = null;
        state.chanSelectedSymbol = null;
        await loadChanModelStrategy().catch(showError);
      } else if (state.activePage === "cb") {
        state.cbPayload = null;
        await loadConvertibleBondPlan().catch(showError);
      } else {
        await loadSelector().catch(showError);
      }
    });
  });
}

function renderDateStatus() {
  const control = document.querySelector("#sharedDateControl");
  const statusEl = document.querySelector("#dateStatus");
  const input = document.querySelector("#signalDateInput");
  if (!control || !statusEl || !input) return;
  const selected = state.signalDate || state.payload?.signal_date || state.calendar?.latest_signal_date || "";
  input.value = selected || "";
  const day = calendarDay(selected);
  control.classList.remove("date-ready", "date-missing", "date-closed");
  input.classList.remove("date-ready", "date-missing", "date-closed");
  if (state.activePage === "long" && state.longVariant === "value_kdj") {
    const published = selected && state.longPayload?.signal_date === selected;
    const style = published ? "date-ready" : day?.disabled ? "date-closed" : "date-missing";
    control.classList.add(style);
    input.classList.add(style);
    statusEl.textContent = published ? `${selected} 已发布筛选结果` : "按所选交易日查询筛选结果";
    return;
  }
  if (!day) {
    statusEl.textContent = state.activePage === "long"
      ? (selected ? `${selected} 长线股票池可按最近可用截面生成` : "选择长线股票池日期")
      : state.activePage === "chan"
      ? (selected ? `${selected} 缠论策略将按该日模型候选生成` : "选择缠论策略日期")
      : state.activePage === "cb"
      ? (selected ? `${selected} 可转债将使用本地最近可用行情` : "选择可转债计划日期")
      : "选择已生成快照的交易日";
    return;
  }
  if (day.status === "open_missing_data") {
    control.classList.add("date-missing");
    input.classList.add("date-missing");
    statusEl.textContent = state.activePage === "long"
      ? `${selected} 长线将使用该日之前最近可用截面`
      : state.activePage === "chan"
      ? `${selected} 缠论策略将按该日模型候选生成`
      : state.activePage === "cb"
      ? `${selected} 可转债将回看最近可用行情`
      : `${selected} 为交易日，但暂未生成策略快照；将回看 ${day.effective_signal_date || "最近可用日"}`;
  } else if (day.status === "closed") {
    control.classList.add("date-closed");
    input.classList.add("date-closed");
    statusEl.textContent = state.activePage === "long"
      ? `${selected} 为休市日，长线将回看最近可用交易日`
      : state.activePage === "chan"
      ? `${selected} 为休市日，缠论策略将回看最近交易日`
      : state.activePage === "cb"
      ? `${selected} 为休市日，可转债将回看最近交易日`
      : `${selected} 为休市日`;
  } else {
    control.classList.add("date-ready");
    input.classList.add("date-ready");
    if (state.activePage === "long") {
      statusEl.textContent = day.has_long_stock_pool_snapshot
        ? `${selected} 已有长线股票池快照`
        : `${selected} 长线将使用该日之前最近可用截面`;
    } else if (state.activePage === "chan") {
      statusEl.textContent = day.has_chan_model_strategy
        ? `${selected} 已有缠论模型策略候选`
        : day.has_chan_model_strategy_snapshot
        ? `${selected} 已完成策略回溯，暂无符合规则的候选`
        : `${selected} 暂无缠论模型候选`;
    } else if (state.activePage === "cb") {
      statusEl.textContent = `${selected} 可生成可转债低位网格计划`;
    } else {
      statusEl.textContent = `${selected} 已有策略快照`;
    }
  }
}

function renderStrategyFilters() {
  const wrap = document.querySelector("#strategyFilters");
  wrap.innerHTML = (state.payload?.available_strategies || []).map((item) => {
    const active = state.selectedStrategies.has(item.key);
    return `
      <button class="filter-chip ${active ? "active" : ""}" data-strategy="${item.key}" type="button" aria-pressed="${active}">
        <strong>${item.label}</strong>
        <span>${item.status}</span>
      </button>
    `;
  }).join("");
  wrap.querySelectorAll("button").forEach((button) => {
    button.addEventListener("click", () => {
      const key = button.dataset.strategy;
      if (state.selectedStrategies.has(key)) {
        state.selectedStrategies.delete(key);
      } else {
        state.selectedStrategies.add(key);
      }
      invalidateWorkspaceRequest("short");
      renderStrategyFilters();
      if (selectorFilterReloadTimer !== null) {
        window.clearTimeout(selectorFilterReloadTimer);
      }
      selectorFilterReloadTimer = window.setTimeout(() => {
        selectorFilterReloadTimer = null;
        loadSelector().catch(showError);
      }, 150);
    });
  });
}

function renderStockRows() {
  const rows = filteredStocks();
  const body = document.querySelector("#stockRows");
  if (state.loading) {
    body.innerHTML = `<tr><td colspan="12" class="empty-cell">正在加载股票池...</td></tr>`;
    document.querySelector("#stockCount").textContent = "加载中";
    return;
  }
  if (!rows.length) {
    body.innerHTML = `<tr><td colspan="12" class="empty-cell">当前筛选条件下没有股票</td></tr>`;
    document.querySelector("#stockCount").textContent = "0 只股票";
    return;
  }
  body.innerHTML = rows.map((item) => {
    const xueqiuUrl = xueqiuStockUrl(item.symbol);
    return `
    <tr class="${item.symbol === state.selectedSymbol ? "selected-row" : ""}" data-symbol="${item.symbol}" data-watchlist-symbol="${item.symbol}" data-watchlist-name="${item.name || ""}" data-watchlist-note="${escapeHtml(watchlistSourceNote(item.date || state.payload?.signal_date, `触发 ${(item.matched_families || []).join(" / ")} 策略`))}" tabindex="0">
      <td>
        <strong class="copyable-symbol">${item.symbol}</strong>
        <span>${item.name || ""}</span>
      </td>
      <td>${item.industry || "-"}</td>
      <td>${fmtPrice(item.close)}</td>
      <td>${item.matched_count}</td>
      <td>${renderShortStrategyTags(item)}</td>
      <td title="${item.model_score_source_label || "统一模型"} · 评分数据 ${item.ranking_score_date || item.date || "-"}">
        <span class="score-stack">
          <strong>${shortScoreValue(item, "model")}</strong>
          <em>${shortScoreRankText(item, "model")} · ${item.model_score_source_label || "统一模型"}</em>
          ${item.ranking_source === "left_side_unified" && Number.isFinite(Number(item.model_score_shadow_v5)) ? `<em>v5影子 ${Number(item.model_score_shadow_v5).toFixed(1)} · ${item.shadow_v5_trade_gate_open ? "开闸" : "观望"}</em>` : ""}
        </span>
      </td>
      <td title="评分数据 ${item.score_date || item.date || "-"} · ${item.score_feature_source === "live_daily" ? "当日日线特征" : "历史模型特征"}">
        <span class="score-stack">
          <strong>${shortScoreValue(item, "buy")}</strong>
          <em>${shortScoreRankText(item, "buy")} · ${item.score_band || "历史标尺"}</em>
        </span>
      </td>
      <td title="评分数据 ${item.score_date || item.date || "-"} · ${item.score_feature_source === "live_daily" ? "当日日线特征" : "历史模型特征"}">
        <span class="score-stack">
          <strong>${shortScoreValue(item, "hold")}</strong>
          <em>${shortScoreRankText(item, "hold")}</em>
        </span>
      </td>
      <td>${fmtPct(item.best_avg_return_pct)}</td>
      <td>${Number(item.best_profit_factor || 0).toFixed(2)}</td>
      <td>${item.date || ""}</td>
      <td class="similar-xueqiu-cell">
        ${xueqiuUrl ? `
          <a class="xueqiu-stock-link" data-short-xueqiu href="${escapeHtml(xueqiuUrl)}" target="_blank" rel="noopener noreferrer" aria-label="在雪球查看 ${escapeHtml(item.name || item.symbol)}">
            雪球 ↗
          </a>
        ` : `<span class="xueqiu-stock-unavailable">—</span>`}
        <button class="review-add-button" type="button" data-short-review-add>加入复盘</button>
      </td>
    </tr>
  `;
  }).join("");
  body.querySelectorAll("tr[data-symbol]").forEach((row) => {
    row.addEventListener("click", (event) => {
      if (event.target.closest("[data-short-xueqiu], [data-short-review-add]")) return;
      const selection = window.getSelection?.().toString();
      if (selection) return;
      state.selectedSymbol = row.dataset.symbol;
      render();
    });
  });
}

function renderStockDetail() {
  const stock = selectedStock();
  const title = document.querySelector("#detailTitle");
  const meta = document.querySelector("#detailMeta");
  const body = document.querySelector("#signalCards");
  if (!stock) {
    title.textContent = "未选择股票";
    meta.textContent = "";
    body.innerHTML = `<div class="empty-state">${state.loading ? "正在加载股票池..." : "请先选择一只股票"}</div>`;
    return;
  }
  title.textContent = `${stock.symbol} ${stock.name || ""}`;
  const shadowText = stock.ranking_source === "left_side_unified" && Number.isFinite(Number(stock.model_score_shadow_v5))
    ? ` · v5影子绝对分 ${Number(stock.model_score_shadow_v5).toFixed(1)}（${stock.shadow_v5_trade_gate_open ? "市场开闸" : "市场观望"}，暂不参与生产排序）`
    : "";
  meta.textContent = `行业 ${stock.industry || "-"} · 收盘 ${fmtPrice(stock.close)} · 模型分 ${shortScoreValue(stock, "model")}（${shortScoreRankText(stock, "model")}，${stock.model_score_source_label || "统一模型"}）${shadowText} · 买入分 ${shortScoreValue(stock, "buy")}（${shortScoreRankText(stock, "buy")}） · 持有分 ${shortScoreValue(stock, "hold")}（${shortScoreRankText(stock, "hold")}） · ${stock.score_usage_hint || ""} · ${stock.score_risk_note || ""} · 命中 ${stock.matched_count} 个策略组 · ${stock.matched_families.join(" / ")} · ${stock.rank_reason || ""}`;
  body.innerHTML = stock.signals.map((signal) => {
    const metrics = signal.metrics || {};
    return `
      <article class="signal-card">
        <div class="signal-card-head">
          <div>
            <span class="tag strong">${signal.strategy_group_label || signal.strategy_group || signal.strategy_family}</span>
            <h4>${signal.strategy_name}</h4>
          </div>
          <span>${signal.timeframe}</span>
        </div>
        <div class="signal-grid">
          <div>
            <span>选股逻辑</span>
            <p>${signal.logic}</p>
          </div>
          <div>
            <span>命中原因</span>
            <p>${signal.reason}</p>
          </div>
          <div>
            <span>T+1执行</span>
            <p>${formatBuyPlanText(signal.buy_plan)}</p>
          </div>
          <div>
            <span>卖出策略</span>
            <p>${signal.sell_plan}</p>
          </div>
        </div>
        <div class="metric-strip">
          <span>${signal.metrics_text}</span>
          <span>胜率 ${fmtRate(metrics.win_rate)}</span>
          <span>回撤 ${fmtPct(metrics.max_drawdown_pct)}</span>
          <span>PF ${Number(metrics.profit_factor || 0).toFixed(2)}</span>
        </div>
      </article>
    `;
  }).join("");
}

function renderNotes() {
  document.querySelector("#notes").innerHTML = (state.payload?.notes || []).map((item) => `<li>${item}</li>`).join("");
}

function shortCalibrationScores(calibration) {
  const field = calibration.score_field || ({
    model_right: "model_score_normalized",
    model_left: "model_score_normalized",
    model_left_ranknet_v6: "model_score_normalized",
    buy: "buy_score_normalized",
    hold: "hold_score_normalized",
  })[calibration.key];
  return filteredStocks()
    .filter((item) => (
      calibration.key === "model_right"
        ? item.ranking_source === "right_side_unified"
        : ["model_left", "model_left_ranknet_v6", "model_left_v5_shadow"].includes(calibration.key)
        ? item.ranking_source === "left_side_unified"
        : true
    ))
    .map((item) => item?.[field])
    .filter((score) => score != null && score !== "")
    .map(Number)
    .filter(Number.isFinite);
}

function scoreInProbabilityBand(score, band, isLast) {
  const minimum = Number(band.min_score);
  const maximum = Number(band.max_score);
  return score >= minimum && (isLast ? score <= maximum : score < maximum);
}

function currentProbabilityBands(calibration, scores) {
  const bands = (calibration.bands || []).map((band, index, allBands) => ({
    ...band,
    current_count: scores.filter((score) => scoreInProbabilityBand(score, band, index === allBands.length - 1)).length,
  }));
  return bands;
}

function visibleScoreCalibrations(calibrations) {
  if (state.shortSideFilter === "left") {
    return calibrations.filter((item) => item.key !== "model_right");
  }
  if (state.shortSideFilter === "right") {
    return calibrations.filter((item) => !["model_left", "model_left_ranknet_v6", "model_left_v5_shadow"].includes(item.key));
  }
  return calibrations;
}

function renderScoreProbabilityBands() {
  const wrap = document.querySelector("#scoreProbabilityBands");
  const meta = document.querySelector("#scoreProbabilityMeta");
  if (!wrap || !meta) return;
  if (state.loading && !state.payload) {
    meta.textContent = "正在加载严格样本外统计";
    wrap.innerHTML = `<div class="empty-state">正在加载分档概率...</div>`;
    return;
  }
  const payload = state.payload?.score_probability_bands;
  if (!payload?.available) {
    meta.textContent = "当前校准与活动模型不匹配";
    wrap.innerHTML = `<div class="empty-state">${escapeHtml(payload?.reason || "分档概率暂不可用")}</div>`;
    return;
  }
  meta.textContent = `${payload.method === "strict_out_of_sample_observed_frequency_by_display_score_band" ? "严格样本外历史频率" : "历史分档频率"} · 不是收益承诺`;
  wrap.innerHTML = visibleScoreCalibrations(payload.calibrations || []).map((calibration) => {
    const scores = shortCalibrationScores(calibration);
    const bands = currentProbabilityBands(calibration, scores);
    const scoreRange = scores.length
      ? `${Math.min(...scores).toFixed(1)}–${Math.max(...scores).toFixed(1)} 分`
      : "暂无对应评分";
    return `
    <article class="score-probability-card" data-calibration-key="${escapeHtml(calibration.key || "")}">
      <div class="score-probability-card-head">
        <div>
          <strong>${escapeHtml(calibration.label || "分数")}</strong>
          <span>${escapeHtml(calibration.target_label || "历史命中概率")}</span>
          <small>当前池 ${scores.length} 只 · ${scoreRange}</small>
        </div>
        <em>${escapeHtml(calibration.evaluation_scope || "样本外")}</em>
      </div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>分档</th><th>历史概率</th><th>历史样本</th><th>当前池</th></tr></thead>
          <tbody>
            ${bands.length ? bands.map((band) => `
              <tr class="${band.current_count > 0 ? "current-score-band" : ""}" data-score-band="${escapeHtml(band.label || "")}" data-current-count="${band.current_count}">
                <td>${escapeHtml(band.label || "-")}</td>
                <td><strong>${Number(band.probability_pct || 0).toFixed(1)}%</strong></td>
                <td>${Number(band.sample_count || 0).toLocaleString("zh-CN")}</td>
                <td>${band.current_count > 0 ? `<b>${band.current_count}</b>` : "—"}</td>
              </tr>
            `).join("") : `<tr><td colspan="4" class="score-probability-empty">当前股票池暂无这类评分，请切换上方模型侧查看</td></tr>`}
          </tbody>
        </table>
      </div>
      <p>${escapeHtml(calibration.target_definition || "")}。显示完整历史分档，高亮当前股票池所在分档。</p>
    </article>
  `;
  }).join("");
}

function filteredOperationPlans() {
  const plans = state.operationPlans || [];
  if (state.operationPlanFilter === "tomorrow") return plans.filter((item) => item.horizon === "tomorrow" && item.status === "planned");
  if (state.operationPlanFilter === "long_term") return plans.filter((item) => item.horizon === "long_term" && item.status === "planned");
  if (state.operationPlanFilter === "done") return plans.filter((item) => item.status !== "planned");
  return plans.filter((item) => item.status === "planned");
}

function operationPlanChecklistId() {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `check-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function operationPlanChecklistItemsFromForm() {
  return [...document.querySelectorAll("[data-operation-plan-checklist-item]")]
    .map((row) => ({
      id: row.dataset.operationPlanChecklistItem || operationPlanChecklistId(),
      text: row.querySelector("[data-operation-plan-checklist-text]")?.value || "",
      completed: Boolean(row.querySelector("[data-operation-plan-checklist-completed]")?.checked),
    }));
}

function renderOperationPlanChecklistEditor(items = []) {
  const container = document.querySelector("#operationPlanChecklist");
  if (!container) return;
  if (!items.length) {
    container.innerHTML = '<div class="plan-checklist-editor-empty">暂无清单项，点击“添加一项”开始记录。</div>';
    return;
  }
  container.innerHTML = items.map((item) => `
    <div
      class="plan-checklist-editor-item ${item.completed ? "is-completed" : ""}"
      data-operation-plan-checklist-item="${escapeHtml(item.id || operationPlanChecklistId())}"
    >
      <input
        type="checkbox"
        data-operation-plan-checklist-completed
        aria-label="标记清单项为完成"
        ${item.completed ? "checked" : ""}
      />
      <input
        type="text"
        maxlength="500"
        data-operation-plan-checklist-text
        aria-label="清单内容"
        placeholder="例如：缩量回踩 20 日线后再执行"
        value="${escapeHtml(item.text || "")}"
      />
      <button type="button" data-operation-plan-checklist-remove aria-label="删除这条清单">删除</button>
    </div>
  `).join("");
}

function operationPlanRequestPayload(item, overrides = {}) {
  return {
    horizon: item.horizon || "tomorrow",
    title: item.title || "",
    symbol: item.symbol || "",
    target_date: item.target_date || "",
    content: item.content || "",
    checklist: Array.isArray(item.checklist) ? item.checklist : [],
    status: item.status || "planned",
    ...overrides,
  };
}

function renderOperationPlanCardChecklist(item) {
  const checklist = Array.isArray(item.checklist) ? item.checklist : [];
  if (!checklist.length) return "";
  const completedCount = checklist.filter((checkItem) => checkItem.completed).length;
  return `
    <div class="operation-plan-checklist">
      <div class="operation-plan-checklist-head">
        <span>执行清单</span>
        <strong>${completedCount} / ${checklist.length}</strong>
      </div>
      ${checklist.map((checkItem) => `
        <label class="operation-plan-checklist-item ${checkItem.completed ? "is-completed" : ""}">
          <input
            type="checkbox"
            data-operation-plan-checklist-toggle="${escapeHtml(item.id)}"
            data-operation-plan-checklist-item-id="${escapeHtml(checkItem.id)}"
            ${checkItem.completed ? "checked" : ""}
          />
          <span>${escapeHtml(checkItem.text)}</span>
        </label>
      `).join("")}
    </div>
  `;
}

function captureReviewRecord(symbol, name = "", sourceNote = "") {
  const payload = ({ short: state.payload, chan: state.chanPayload, long: state.longPayload,
    cbAllotment: state.cbAllotmentPayload, similar: state.similarPayload })[state.activePage] || {};
  const candidates = [payload.stocks, payload.candidates, payload.results, payload.watchlist, payload.rows, payload.items, payload.records]
    .filter(Array.isArray).flat();
  const row = candidates.find((item) => (item.symbol || item.ts_code || item.stock_code) === symbol) || {};
  const source = WORKSPACE_TABS.find((tab) => tab.key === state.activePage)?.label || "手动记录";
  const lines = [];
  const add = (label, value) => {
    if (value !== undefined && value !== null && value !== "") lines.push(`${label}：${value}`);
  };
  add("命中策略", (row.matched_families || row.matched_groups || []).join(" / "));
  add("命中数量", row.matched_count);
  for (const signal of row.signals || []) {
    add(signal.strategy_name || "策略命中原因", signal.reason || signal.logic);
  }
  add("股票信号日期", row.date);
  add("收盘价", row.close);
  if (state.activePage === "short") {
    for (const [prefix, label] of [["model", "模型分"], ["buy", "买入分"], ["hold", "持有分"]]) {
      add(label, `${shortScoreValue(row, prefix)}（${shortScoreRankText(row, prefix)}）`);
    }
    add("模型来源", row.model_score_source_label || row.ranking_source);
    add("模型评分日期", row.ranking_score_date);
    add("买入 / 持有评分日期", row.score_date);
    add("评分档位", row.score_band);
    add("排名范围", state.shortSideFilter === "left" ? "左侧" : state.shortSideFilter === "right" ? "右侧（含混）" : "全部");
    const filters = (payload.available_strategies || []).filter((item) => state.selectedStrategies.has(item.key));
    add("策略筛选", filters.map((item) => item.name || item.label || item.key).join(" / ") || "全部");
  }
  for (const [key, label] of [
    ["opportunity_score", "买入原始分"], ["holding_score", "持有原始分"],
    ["model_score_shadow_v5", "v5 影子分"], ["good_stock_score", "股票分"],
    ["price_score", "价格分"], ["score", "评分"], ["best_avg_return_pct", "历史平均收益（%）"],
    ["best_profit_factor", "历史盈亏比（PF）"],
  ]) add(label, row[key]);
  if (row.shadow_v5_trade_gate_open != null) add("v5 状态", row.shadow_v5_trade_gate_open ? "开闸" : "观望");
  if (sourceNote && state.activePage !== "short") add("加入依据", sourceNote);
  return JSON.parse(JSON.stringify({
    symbol, name: name || row.name || row.stock_name || "", source,
    signal_date: payload.signal_date || row.date || row.stock_price_date || null,
    information: lines.join("\n"), note: "",
    snapshot: { row, signal_date: payload.signal_date || null, generated_at: payload.generated_at || null,
      execution_date: payload.execution_date || null, selected_strategies: [...state.selectedStrategies],
      short_side_filter: state.shortSideFilter },
  }));
}

function reviewTimestamp(value) {
  if (!value) return "—";
  return new Date(value).toLocaleString("zh-CN", { timeZone: "Asia/Shanghai", hour12: false });
}

function filteredReviewRecords() {
  const query = state.reviewQuery.trim().toLowerCase();
  return state.reviewRecords.filter((item) => {
    if (state.reviewSource && item.source !== state.reviewSource) return false;
    const text = [item.symbol, item.name, item.source, item.signal_date, item.information,
      state.reviewNoteDrafts.get(item.id) ?? item.note].join(" ").toLowerCase();
    return !query || text.includes(query);
  }).sort((a, b) => {
    const dateKey = state.reviewSort === "signal" ? "signal_date" : "created_at";
    const order = String(b[dateKey] || "").localeCompare(String(a[dateKey] || ""));
    return state.reviewSort === "oldest" ? -order : order;
  });
}

function reviewScoreSummary(item) {
  const row = item.snapshot?.row || {};
  const fields = item.source === "缠论策略"
    ? [["pred_good", "好交易概率", true], ["rank_score", "排名分"], ["chan_score", "缠论分"]]
    : [["model_score_normalized", "模型分"], ["buy_score_normalized", "买入分"], ["hold_score_normalized", "持有分"]];
  const scores = fields.filter(([key]) => row[key] != null && row[key] !== "" && Number.isFinite(Number(row[key])));
  if (!scores.length) return "";
  return `<div class="review-scores">${scores.map(([key, label, probability]) => `<span><small>${label}</small><b>${probability ? fmtRate(row[key]) : Number(row[key]).toFixed(1)}</b></span>`).join("")}</div>`;
}

function reviewEntrySummary(item) {
  const row = item.snapshot?.row || {};
  const families = row.matched_families?.length ? row.matched_families : row.matched_groups;
  const strategy = families?.join(" / ") || row.rule_name || row.signal_name || "";
  const fallback = (item.information || "").split("\n").find((line) => line.startsWith("命中策略："));
  const summary = strategy || fallback?.replace(/^命中策略：/, "") || item.information || "未填写加入依据";
  return `<p class="review-entry-summary" title="${escapeHtml(summary)}">${escapeHtml(summary)}</p>${reviewScoreSummary(item)}`;
}

function renderReviewDraftCount() {
  const count = state.reviewNoteDrafts.size;
  document.querySelector("#reviewDraftCount").textContent = count ? `${count} 条备注未保存` : "";
}

function renderReviewRecords() {
  const body = document.querySelector("#reviewRows");
  if (!body) return;
  const records = filteredReviewRecords();
  document.querySelector("#reviewsMeta").textContent = state.reviewsLoading ? "正在加载…"
    : state.reviewsError ? "加载失败" : `显示 ${records.length} / ${state.reviewRecords.length} 条记录`;
  renderReviewDraftCount();
  const sources = [...new Set(state.reviewRecords.map((item) => item.source).filter(Boolean))];
  if (state.reviewSource && !sources.includes(state.reviewSource)) sources.push(state.reviewSource);
  const sourceSelect = document.querySelector("#reviewSourceFilter");
  sourceSelect.innerHTML = '<option value="">全部来源</option>' + sources.map((source) => `<option value="${escapeHtml(source)}">${escapeHtml(source)}</option>`).join("");
  sourceSelect.value = state.reviewSource;
  if (state.activePage === "reviews") document.querySelector("#generatedAt").textContent = "复盘记录";
  if (state.reviewsError) {
    body.innerHTML = `<tr><td colspan="4" class="empty-cell">${escapeHtml(state.reviewsError)} <button type="button" data-review-retry>重试</button></td></tr>`;
    return;
  }
  if (!records.length) {
    const message = state.reviewsLoading ? "正在加载复盘记录…" : state.reviewRecords.length
      ? '没有符合条件的记录。<button type="button" data-review-clear>清空筛选</button>'
      : "暂无复盘记录。从短线股票点击“加入复盘”，或在上方手动添加。";
    body.innerHTML = `<tr><td colspan="4" class="empty-cell">${message}</td></tr>`;
    return;
  }
  body.innerHTML = records.map((item) => {
    const dirty = state.reviewNoteDrafts.has(item.id);
    const busy = state.reviewBusyIds.has(item.id);
    const note = dirty ? state.reviewNoteDrafts.get(item.id) : item.note || "";
    const url = xueqiuStockUrl(item.symbol);
    return `<tr data-review-id="${escapeHtml(item.id)}">
      <td class="review-stock"><strong>${escapeHtml(item.name || item.symbol)}</strong><span>${escapeHtml(item.symbol)}</span><small>${escapeHtml(item.source || "手动记录")}</small></td>
      <td>${url ? `<a class="xueqiu-stock-link" href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer">雪球 ↗</a>` : "—"}</td>
      <td class="review-information"><div class="review-date"><span>依据日期</span><strong>${escapeHtml(item.signal_date || "未记录")}</strong></div>
        ${reviewEntrySummary(item)}
        <details class="review-snapshot" ${state.reviewExpanded.has(item.id) ? "open" : ""}><summary>完整加入信息</summary>
          <span class="review-created">加入于 ${escapeHtml(reviewTimestamp(item.created_at))}</span>
          <p>${escapeHtml(item.information || "未填写加入依据")}</p>
        </details></td>
      <td class="review-note-cell"><textarea data-review-note rows="3" maxlength="20000" aria-label="${escapeHtml(item.name || item.symbol)}的复盘备注" placeholder="写下后续观察…" ${busy ? "disabled" : ""}>${escapeHtml(note)}</textarea>
        <div class="review-note-actions"><button type="button" data-review-save title="Ctrl / ⌘ + Enter 保存" ${busy || !dirty ? "disabled" : ""}>${busy ? "保存中…" : "保存备注"}</button><button type="button" data-review-delete ${busy ? "disabled" : ""}>删除</button></div>
        <span data-review-note-status role="status">${escapeHtml(busy ? "正在保存…" : state.reviewNoteStatuses.get(item.id) || (dirty ? "备注未保存" : ""))}</span></td>
    </tr>`;
  }).join("");
}

async function loadReviewRecords() {
  const request = beginWorkspaceRequest("reviews", "/review-records");
  state.reviewsLoading = true;
  state.reviewsError = "";
  renderReviewRecords();
  try {
    const payload = await fetchControlJson("/review-records");
    if (!isCurrentWorkspaceRequest(request)) return;
    state.reviewRecords = payload.records || [];
    state.reviewsLoaded = true;
  } catch (error) {
    if (isCurrentWorkspaceRequest(request)) state.reviewsError = error.message || "复盘记录加载失败";
  } finally {
    if (isCurrentWorkspaceRequest(request)) {
      state.reviewsLoading = false;
      renderReviewRecords();
    }
  }
}

async function addReviewRecord(record) {
  const key = JSON.stringify([record.symbol, record.source, record.signal_date]);
  if (state.reviewPendingAdds.has(key)) return false;
  state.reviewPendingAdds.add(key);
  try {
    await fetchControlJson("/review-records", { method: "POST", body: JSON.stringify(record) });
    invalidateWorkspaceRequest("reviews");
    state.reviewsLoaded = false;
    showWatchlistToast(`${record.name || record.symbol} 已加入复盘，加入时的信息已保存`);
    if (state.activePage === "reviews") await loadReviewRecords();
    return true;
  } catch (error) {
    showWatchlistToast(error.message || "加入复盘失败", "error");
    return false;
  } finally {
    state.reviewPendingAdds.delete(key);
  }
}

document.querySelector("#reviewForm")?.addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const button = form.querySelector('button[type="submit"]');
  if (button.disabled) return;
  const values = Object.fromEntries(new FormData(form));
  const controls = [...form.elements];
  controls.forEach((control) => { control.disabled = true; });
  try {
    if (await addReviewRecord({ ...values, source: "手动记录", signal_date: values.signal_date || null })) form.reset();
  } finally {
    controls.forEach((control) => { control.disabled = false; });
  }
});

document.querySelector("#reviewRows")?.addEventListener("input", (event) => {
  if (!event.target.matches("[data-review-note]")) return;
  const row = event.target.closest("[data-review-id]");
  const id = row.dataset.reviewId;
  const saved = state.reviewRecords.find((item) => item.id === id)?.note || "";
  if (event.target.value === saved) state.reviewNoteDrafts.delete(id);
  else state.reviewNoteDrafts.set(id, event.target.value);
  state.reviewNoteStatuses.delete(id);
  const dirty = state.reviewNoteDrafts.has(id);
  row.querySelector("[data-review-note-status]").textContent = dirty ? "备注未保存" : "";
  row.querySelector("[data-review-save]").disabled = !dirty || state.reviewBusyIds.has(id);
  renderReviewDraftCount();
});

document.querySelector("#reviewSearch")?.addEventListener("input", (event) => {
  state.reviewQuery = event.target.value;
  renderReviewRecords();
});
document.querySelector("#reviewSourceFilter")?.addEventListener("change", (event) => {
  state.reviewSource = event.target.value;
  renderReviewRecords();
});
document.querySelector("#reviewSort")?.addEventListener("change", (event) => {
  state.reviewSort = event.target.value;
  renderReviewRecords();
});
document.querySelector("#reviewRows")?.addEventListener("toggle", (event) => {
  if (!event.target.matches(".review-snapshot") || !event.target.isConnected) return;
  const id = event.target.closest("[data-review-id]").dataset.reviewId;
  if (event.target.open) state.reviewExpanded.add(id);
  else state.reviewExpanded.delete(id);
}, true);
document.querySelector("#reviewRows")?.addEventListener("keydown", (event) => {
  if (event.target.matches("[data-review-note]") && (event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    event.target.closest("[data-review-id]").querySelector("[data-review-save]").click();
  }
});

document.querySelector("#reviewRows")?.addEventListener("click", async (event) => {
  if (event.target.closest("[data-review-retry]")) return loadReviewRecords();
  if (event.target.closest("[data-review-clear]")) {
    state.reviewQuery = "";
    state.reviewSource = "";
    document.querySelector("#reviewSearch").value = "";
    return renderReviewRecords();
  }
  const button = event.target.closest("[data-review-save], [data-review-delete]");
  if (!button || button.disabled) return;
  const row = button.closest("[data-review-id]");
  const id = row.dataset.reviewId;
  if (state.reviewBusyIds.has(id)) return;
  const deleting = button.hasAttribute("data-review-delete");
  if (deleting && !window.confirm("删除这条复盘记录？加入时的信息和备注将一并删除。")) return;
  const textarea = row.querySelector("[data-review-note]");
  const note = textarea.value;
  state.reviewBusyIds.add(id);
  const controls = row.querySelectorAll("button, textarea");
  controls.forEach((control) => { control.disabled = true; });
  row.querySelector("[data-review-note-status]").textContent = "正在保存…";
  try {
    const payload = await fetchControlJson(`/review-records/${encodeURIComponent(id)}${deleting ? "" : "/note"}`, {
      method: deleting ? "DELETE" : "PUT", ...(deleting ? {} : { body: JSON.stringify({ note }) }),
    });
    state.reviewNoteDrafts.delete(id);
    if (deleting) {
      state.reviewRecords = state.reviewRecords.filter((item) => item.id !== id);
      state.reviewExpanded.delete(id);
      state.reviewNoteStatuses.delete(id);
      renderReviewRecords();
    } else {
      state.reviewRecords = state.reviewRecords.map((item) => item.id === id ? payload.record : item);
      state.reviewNoteStatuses.set(id, "备注已保存");
    }
  } catch (error) {
    state.reviewNoteStatuses.set(id, error.message || "保存失败，请重试");
  } finally {
    state.reviewBusyIds.delete(id);
    // The row may have been replaced by filtering or navigation during the save.
    document.querySelectorAll("#reviewRows [data-review-id]").forEach((current) => {
      if (current.dataset.reviewId !== id) return;
      current.querySelectorAll("button, textarea").forEach((control) => { control.disabled = false; });
      const save = current.querySelector("[data-review-save]");
      save.disabled = !state.reviewNoteDrafts.has(id);
      save.textContent = "保存备注";
      current.querySelector("[data-review-note-status]").textContent = state.reviewNoteStatuses.get(id) || "";
    });
    renderReviewDraftCount();
  }
});

document.querySelector("[data-review-context-add]")?.addEventListener("click", async () => {
  const record = watchlistContextTarget?.review;
  hideWatchlistContextMenu();
  if (record) await addReviewRecord(record);
});

document.querySelector("#stockRows")?.addEventListener("click", async (event) => {
  const button = event.target.closest("[data-short-review-add]");
  if (!button || button.disabled) return;
  const row = button.closest("[data-symbol]");
  const record = captureReviewRecord(row.dataset.symbol, row.dataset.watchlistName);
  button.disabled = true;
  try { await addReviewRecord(record); } finally { button.disabled = false; }
});

function renderOperationPlans() {
  const list = document.querySelector("#operationPlanList");
  if (!list) return;
  const plans = filteredOperationPlans();
  if (state.activePage === "plans") {
    const generatedAt = document.querySelector("#generatedAt");
    if (generatedAt) generatedAt.textContent = state.operationPlansLoading ? "加载计划中" : "计划本已就绪";
  }
  document.querySelector("#operationPlanCount").textContent = `${plans.length} 条`;
  document.querySelector("#plansMeta").textContent = state.operationPlansLoading
    ? "正在加载计划"
    : `共 ${state.operationPlans.length} 条计划 · 数据已持久保存`;
  document.querySelectorAll("[data-plan-filter]").forEach((button) => {
    button.classList.toggle("active", button.dataset.planFilter === state.operationPlanFilter);
  });
  if (state.operationPlansLoading) {
    list.innerHTML = '<div class="empty-state">正在加载操作计划…</div>';
    return;
  }
  if (!plans.length) {
    list.innerHTML = '<div class="empty-state">当前分类还没有计划，可从左侧新增。</div>';
    return;
  }
  const horizonLabel = { tomorrow: "次日", long_term: "长期" };
  const statusLabel = { planned: "进行中", done: "已完成", cancelled: "已取消" };
  list.innerHTML = plans.map((item) => `
    <article class="operation-plan-card ${item.status !== "planned" ? "is-closed" : ""}" data-operation-plan-id="${item.id}">
      <div class="operation-plan-card-head">
        <div class="operation-plan-tags">
          <span class="plan-horizon ${item.horizon}">${horizonLabel[item.horizon] || item.horizon}</span>
          <span>${statusLabel[item.status] || item.status}</span>
          ${item.target_date ? `<time datetime="${escapeHtml(item.target_date)}">${escapeHtml(item.target_date)}</time>` : ""}
        </div>
        <div class="operation-plan-actions">
          ${item.status === "planned" ? `<button type="button" data-operation-plan-complete="${item.id}">完成</button>` : ""}
          <button type="button" data-operation-plan-edit="${item.id}">编辑</button>
          <button class="plan-delete-button" type="button" data-operation-plan-delete="${item.id}">删除</button>
        </div>
      </div>
      <h4>${escapeHtml(item.title)}</h4>
      ${item.symbol ? `<strong class="operation-plan-symbol">${escapeHtml(item.symbol)}</strong>` : ""}
      ${item.content
        ? `<p>${escapeHtml(item.content)}</p>`
        : ((item.checklist || []).length ? "" : '<p class="muted">尚未填写执行步骤</p>')}
      ${renderOperationPlanCardChecklist(item)}
      <small>更新于 ${escapeHtml(item.updated_at || item.created_at || "")}</small>
    </article>
  `).join("");
}

async function loadOperationPlans() {
  const request = beginWorkspaceRequest("plans", "/operation-plans");
  state.operationPlansLoading = true;
  renderOperationPlans();
  try {
    const payload = await fetchJson("/operation-plans");
    if (!isCurrentWorkspaceRequest(request)) return;
    state.operationPlans = payload.plans || [];
    state.operationPlansLoaded = true;
  } catch (error) {
    if (!isCurrentWorkspaceRequest(request)) return;
    throw error;
  } finally {
    if (!isCurrentWorkspaceRequest(request)) return;
    state.operationPlansLoading = false;
    renderOperationPlans();
  }
}

function localDateInputValue(date) {
  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, "0");
  const day = String(date.getDate()).padStart(2, "0");
  return `${year}-${month}-${day}`;
}

function nextDayDateInputValue(referenceDate = new Date()) {
  const nextDay = new Date(referenceDate);
  nextDay.setDate(nextDay.getDate() + 1);
  return localDateInputValue(nextDay);
}

function setDefaultOperationPlanDate() {
  const dateInput = document.querySelector("#operationPlanDate");
  dateInput.value = nextDayDateInputValue();
  dateInput.dataset.defaulted = "true";
}

const OPERATION_PLAN_DRAFT_KEY = "quant.operationPlanDraft.v1";
let hasOperationPlanDraft = false;

function readOperationPlanForm() {
  return {
    id: document.querySelector("#operationPlanId").value,
    horizon: document.querySelector("#operationPlanHorizon").value,
    title: document.querySelector("#operationPlanTitle").value,
    symbol: document.querySelector("#operationPlanSymbol").value,
    target_date: document.querySelector("#operationPlanDate").value,
    dateDefaulted: document.querySelector("#operationPlanDate").dataset.defaulted === "true",
    content: document.querySelector("#operationPlanContent").value,
    checklist: operationPlanChecklistItemsFromForm(),
    status: document.querySelector("#operationPlanStatus").value,
  };
}

function fillOperationPlanForm(item = {}) {
  document.querySelector("#operationPlanId").value = item.id || "";
  document.querySelector("#operationPlanHorizon").value = item.horizon || "tomorrow";
  const dateInput = document.querySelector("#operationPlanDate");
  dateInput.value = item.target_date ?? "";
  dateInput.dataset.defaulted = String(Boolean(item.dateDefaulted));
  if (!item.id && item.target_date === undefined) setDefaultOperationPlanDate();
  document.querySelector("#operationPlanTitle").value = item.title || "";
  document.querySelector("#operationPlanSymbol").value = item.symbol || "";
  document.querySelector("#operationPlanStatus").value = item.status || "planned";
  document.querySelector("#operationPlanContent").value = item.content || "";
  renderOperationPlanChecklistEditor(item.checklist || []);
  document.querySelector("#operationPlanFormTitle").textContent = item.id ? "编辑计划" : "新增计划";
  document.querySelector("#operationPlanSave").textContent = item.id ? "更新计划" : "保存计划";
}

function showOperationPlanSaveStatus(message, error = false) {
  const status = document.querySelector("#operationPlanSaveStatus");
  if (status.textContent !== message) status.textContent = message;
  status.classList.toggle("error", error);
}

function saveOperationPlanDraft() {
  hasOperationPlanDraft = true;
  try {
    sessionStorage.setItem(OPERATION_PLAN_DRAFT_KEY, JSON.stringify(readOperationPlanForm()));
    showOperationPlanSaveStatus("草稿已自动保存");
  } catch {
    showOperationPlanSaveStatus("草稿保存失败，请在刷新前保存计划", true);
  }
}

function restoreOperationPlanDraft() {
  fillOperationPlanForm();
  try {
    const draft = JSON.parse(sessionStorage.getItem(OPERATION_PLAN_DRAFT_KEY));
    if (!draft || !Array.isArray(draft.checklist)) return;
    fillOperationPlanForm(draft);
    hasOperationPlanDraft = true;
    showOperationPlanSaveStatus("已恢复草稿");
  } catch {
    showOperationPlanSaveStatus("无法恢复草稿", true);
  }
}

function clearOperationPlanDraft() {
  hasOperationPlanDraft = false;
  try {
    sessionStorage.removeItem(OPERATION_PLAN_DRAFT_KEY);
  } catch {
    // The form remains usable when browser storage is unavailable.
  }
}

function resetOperationPlanForm() {
  clearOperationPlanDraft();
  fillOperationPlanForm();
  showOperationPlanSaveStatus("");
}

function editOperationPlan(planId) {
  const item = state.operationPlans.find((plan) => plan.id === planId);
  if (!item) return;
  if (document.querySelector("#operationPlanId").value !== planId || !hasOperationPlanDraft) {
    if (hasOperationPlanDraft && !window.confirm("切换计划会清除当前草稿，确定继续？")) return;
    clearOperationPlanDraft();
    fillOperationPlanForm(item);
    showOperationPlanSaveStatus("");
  }
  document.querySelector("#operationPlanTitle").focus();
  document.querySelector("#operationPlanForm").scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderPageShell() {
  ensureWorkspaceTabs();
  const shortPage = document.querySelector("#shortPage");
  const chanPage = document.querySelector("#chanPage");
  const longPage = document.querySelector("#longPage");
  const bydPage = document.querySelector("#bydPage");
  const similarPage = document.querySelector("#similarPage");
  const cbPage = document.querySelector("#cbPage");
  const cbAllotmentPage = document.querySelector("#cbAllotmentPage");
  const plansPage = document.querySelector("#plansPage");
  const filterSection = document.querySelector("#strategyFilterSection");
  const longStrategySection = document.querySelector("#longStrategySection");
  const cbStrategySection = document.querySelector("#cbStrategySection");
  const clearButton = document.querySelector("#clearFilters");
  const dateControl = document.querySelector("#sharedDateControl");
  const longDateSlot = document.querySelector("#longDateSlot");
  const cbDateSlot = document.querySelector("#cbDateSlot");
  const chanDateSlot = document.querySelector("#chanDateSlot");
  const shortActions = document.querySelector("#searchInput")?.parentElement;
  const searchInput = document.querySelector("#searchInput");
  shortPage?.classList.toggle("active", state.activePage === "short");
  chanPage?.classList.toggle("active", state.activePage === "chan");
  longPage?.classList.toggle("active", state.activePage === "long");
  bydPage?.classList.toggle("active", state.activePage === "byd");
  similarPage?.classList.toggle("active", state.activePage === "similar");
  cbPage?.classList.toggle("active", state.activePage === "cb");
  cbAllotmentPage?.classList.toggle("active", state.activePage === "cbAllotment");
  plansPage?.classList.toggle("active", state.activePage === "plans");
  document.querySelector("#reviewsPage")?.classList.toggle("active", state.activePage === "reviews");
  document.querySelector("#futuresPage")?.classList.toggle("active", state.activePage === "futures");
  document.querySelector("#futuresSidebar")?.classList.toggle("hidden", state.activePage !== "futures");
  document.querySelector(".global-refresh-card")?.classList.toggle("hidden", state.activePage === "futures");
  filterSection?.classList.toggle("hidden", state.activePage !== "short");
  clearButton?.classList.toggle("hidden", state.activePage !== "short");
  longStrategySection?.classList.toggle("hidden", state.activePage !== "long");
  cbStrategySection?.classList.toggle("hidden", state.activePage !== "cb");
  if (dateControl && longDateSlot && cbDateSlot && chanDateSlot && shortActions && searchInput) {
    if (state.activePage === "long") {
      longDateSlot.appendChild(dateControl);
    } else if (state.activePage === "chan") {
      chanDateSlot.appendChild(dateControl);
    } else if (state.activePage === "cb") {
      cbDateSlot.appendChild(dateControl);
    } else if (dateControl.parentElement !== shortActions) {
      shortActions.insertBefore(dateControl, searchInput);
    }
  }
  document.querySelectorAll(".page-tab").forEach((button) => {
    const active = button.dataset.page === state.activePage;
    button.classList.toggle("active", active);
    button.setAttribute("aria-selected", String(active));
    button.tabIndex = active ? 0 : -1;
  });
  WORKSPACE_TABS.forEach((tab) => {
    const panel = document.querySelector(`#${tab.panelId}`);
    panel?.setAttribute("role", "tabpanel");
    panel?.setAttribute("aria-label", tab.label);
    panel?.setAttribute("aria-hidden", String(tab.key !== state.activePage));
  });
  window.requestAnimationFrame(() => {
    revealActiveWorkspaceTab();
    if (!focusWorkspaceTabAfterRender) return;
    document.querySelector(".page-view.active .page-tab.active")?.focus({ preventScroll: true });
    focusWorkspaceTabAfterRender = false;
  });
}

function syncLongStrategyPanels() {
  const bloodChipActive = state.longVariant === "blood_chip";
  const valueKdjActive = state.longVariant === "value_kdj";
  document.querySelector("#valueKdjLongContent")?.classList.toggle("hidden", !valueKdjActive);
  document.querySelectorAll("[data-long-default-panel]").forEach((panel) => {
    panel.classList.toggle("hidden", bloodChipActive || valueKdjActive);
  });
  document.querySelector("#bloodChipLongContent")?.classList.toggle("hidden", !bloodChipActive);
  document.querySelectorAll(".long-variant-button").forEach((button) => {
    const active = button.dataset.longVariant === state.longVariant;
    button.classList.toggle("active", active);
    button.setAttribute("aria-pressed", String(active));
  });
}

function renderLongOverview() {
  syncLongStrategyPanels();
  const summary = state.longPayload?.quality_price_summary || {};
  const title = document.querySelector("#longHeroTitle");
  const description = document.querySelector("#longHeroDescription");
  const tag = document.querySelector("#longHeroTag");
  const note = document.querySelector("#longHeroNote");
  const summaryLabel = document.querySelector("#longSummaryLabel");
  const summaryName = document.querySelector("#longSummaryName");
  const pageTitle = document.querySelector("#longPageTitle");
  const pageSubtitle = document.querySelector("#longPageSubtitle");
  if (state.longVariant === "value_kdj") {
    if (pageTitle) pageTitle.textContent = "长线 · 低估抗跌 · 同行改善";
    if (pageSubtitle) pageSubtitle.textContent = "每日收盘筛选，次日开盘核对首仓条件";
    if (summaryLabel) summaryLabel.textContent = "持有期限";
    if (summaryName) summaryName.textContent = "自观察日起最多 252 个交易日";
    return;
  }
  if (state.longVariant === "blood_chip") {
    if (pageTitle) pageTitle.textContent = "中长线 · 带血筹修复";
    if (pageSubtitle) pageSubtitle.textContent = "卖盘衰竭后首仓 20%，通过 5 日与 10 日生存确认后递增至 50% 与 100%";
    if (summaryLabel) summaryLabel.textContent = "事件型卫星策略";
    if (summaryName) summaryName.textContent = "带血筹修复 · 每日迭代";
    return;
  }
  if (pageTitle) pageTitle.textContent = "长线好股票与好价格";
  if (pageSubtitle) pageSubtitle.textContent = "只回答两件事：公司是否值得长期观察，当前估值是否进入好价格区";
  if (tag) tag.textContent = "筛选原则";
  if (title) title.textContent = "好股票进入观察，好股票 + 价格分达标才推荐";
  if (description) description.textContent = "卖出、减仓与持仓管理移至自选池；本页不再输出仓位和卖点。";
  if (note) note.textContent = "券商预测仅用于补充阅读，不参与好股票或价格评分。";
  if (summaryLabel) summaryLabel.textContent = "筛选模型";
  if (summaryName) summaryName.textContent = "好股票 · 价格分";
  const metricValues = [
    summary.good_stock_count,
    summary.recommended_count,
    summary.watch_count,
    summary.analyst_covered_count,
  ];
  ["#longMetricAnnual", "#longMetricDrawdown", "#longMetricSharpe", "#longMetricWeight"]
    .forEach((selector, index) => {
      const node = document.querySelector(selector);
      if (node) node.textContent = metricValues[index] == null ? "-" : String(metricValues[index]);
    });
}

function renderLongStrategies() {
  const body = document.querySelector("#longStrategyRows");
  if (!body) return;
  if (["blood_chip", "value_kdj"].includes(state.longVariant)) return;
  const strategy = currentLongStrategy();
  const head = document.querySelector(".long-table thead");
  if (head) {
    head.innerHTML = `
      <tr>
        <th>年份</th>
        <th>${strategy.name}</th>
      </tr>
    `;
  }
  body.innerHTML = strategy.yearly.map((row) => {
    const negative = String(row.ret).startsWith("-");
    return `
      <tr>
        <td><strong>${row.year}</strong></td>
        <td>
          <span class="yearly-cell">
            <strong class="${negative ? "negative" : "positive"}">${row.ret}</strong>
            <em>回撤 ${row.dd} · 仓位 ${row.weight}</em>
          </span>
        </td>
      </tr>
    `;
  }).join("");
}

function bloodChipXueqiuLink(row) {
  const xueqiuUrl = xueqiuStockUrl(row.ts_code);
  if (!xueqiuUrl) return `<span class="xueqiu-stock-unavailable">—</span>`;
  return `
    <a class="xueqiu-stock-link long-xueqiu-link" data-blood-chip-xueqiu href="${escapeHtml(xueqiuUrl)}" target="_blank" rel="noopener noreferrer" aria-label="在雪球查看 ${escapeHtml(row.name || row.ts_code)}">
      雪球 ↗
    </a>
  `;
}

function renderBloodChipLongPlan() {
  const meta = document.querySelector("#bloodChipMeta");
  const candidateRows = document.querySelector("#bloodChipCandidateRows");
  const positionRows = document.querySelector("#bloodChipPositionRows");
  const exitRows = document.querySelector("#bloodChipExitRows");
  const iterationNode = document.querySelector("#bloodChipIteration");
  const evidenceNode = document.querySelector("#bloodChipEvidence");
  if (!meta || !candidateRows || !positionRows || !exitRows || !iterationNode || !evidenceNode) return;

  if (state.longLoading) {
    meta.textContent = "正在重建冲击、吸收、止损与新事件再入状态...";
    candidateRows.innerHTML = `<tr><td colspan="11" class="empty-cell">正在计算每日候选...</td></tr>`;
    positionRows.innerHTML = `<tr><td colspan="8" class="empty-cell">正在重建分批阶段与模拟持仓...</td></tr>`;
    exitRows.innerHTML = `<tr><td colspan="5" class="empty-cell">正在核对当日退出...</td></tr>`;
    iterationNode.textContent = "正在对比上一交易日快照...";
    evidenceNode.textContent = "正在读取回测证据...";
    return;
  }
  if (state.longError) {
    meta.textContent = state.longError;
    candidateRows.innerHTML = `<tr><td colspan="11" class="empty-cell">带血筹每日计划加载失败</td></tr>`;
    positionRows.innerHTML = `<tr><td colspan="8" class="empty-cell">暂无模拟持仓数据</td></tr>`;
    exitRows.innerHTML = `<tr><td colspan="5" class="empty-cell">暂无退出数据</td></tr>`;
    iterationNode.textContent = "每日迭代加载失败";
    evidenceNode.textContent = "回测证据加载失败";
    return;
  }

  const payload = state.longPayload || {};
  const summary = payload.summary || {};
  const cacheLabel = payload.cache?.hit ? "快照" : "本次生成";
  meta.textContent = `${payload.signal_date || "-"} · ${cacheLabel} · 当前执行 20% / 30% / 50% · 最长持有 ${payload.strategy?.maximum_holding_sessions || 120} 个交易日`;
  const metrics = [
    summary.new_candidates,
    summary.simulated_active_positions,
    summary.stopped_today,
    summary.reentry_candidates,
  ];
  ["#bloodChipMetricCandidates", "#bloodChipMetricPositions", "#bloodChipMetricStops", "#bloodChipMetricReentries"]
    .forEach((selector, index) => {
      const node = document.querySelector(selector);
      if (node) node.textContent = metrics[index] == null ? "-" : String(metrics[index]);
    });

  const candidates = payload.candidates || [];
  candidateRows.innerHTML = candidates.map((row) => {
    const action = row.action === "NEW_EVENT_REENTRY_WATCH" ? "新事件再入观察" : "次日开盘观察";
    const score = `${Number(row.shock_score || 0).toFixed(2)} / ${Number(row.absorption_score || 0).toFixed(2)}`;
    const expansion = row.shock_volatility_expansion_ratio == null ? "-" : `${Number(row.shock_volatility_expansion_ratio).toFixed(2)}×`;
    const amountRatio = row.confirmation_amount_vs_prior_ratio == null ? "-" : `${Number(row.confirmation_amount_vs_prior_ratio).toFixed(2)}×`;
    const kdj = [row.shock_kdj_monthly_j, row.shock_kdj_weekly_j, row.shock_kdj_daily_j]
      .map((value) => value == null ? "-" : Number(value).toFixed(1))
      .join(" / ");
    return `
      <tr>
        <td><strong>${row.rank || "-"}</strong></td>
        <td><strong>${escapeHtml(row.name || row.ts_code || "-")}</strong><span>${escapeHtml(row.ts_code || "")} · ${escapeHtml(row.industry || "-")}</span>${bloodChipXueqiuLink(row)}</td>
        <td><span class="state-pill ${row.action === "NEW_EVENT_REENTRY_WATCH" ? "BUILDING" : "WATCH"}">${action}</span><span>${escapeHtml(row.blood_chip_subtype || "带血筹")}</span></td>
        <td>${score}</td>
        <td><strong>${kdj}</strong><span>月 / 周 / 日</span></td>
        <td>${fmtRate(row.volatility_60d, 2)}</td>
        <td>${fmtRate(row.rebound_from_event_low, 2)}</td>
        <td>${fmtRate(row.return_120d, 2)}</td>
        <td>${expansion}</td>
        <td>${amountRatio}</td>
        <td class="blood-chip-rule-cell"><strong>${escapeHtml(row.execution_rule || "-")}</strong><span>${escapeHtml(row.risk_rule || "-")}</span></td>
      </tr>
    `;
  }).join("") || `<tr><td colspan="11" class="empty-cell">今日没有满足冲击—吸收与路径过滤的次日候选</td></tr>`;

  const positions = payload.simulated_positions || [];
  positionRows.innerHTML = positions.map((row) => {
    const nextFraction = row.next_addition_fraction == null ? null : fmtRate(row.next_addition_fraction, 0);
    const nextAction = row.next_stage_ready
      ? `条件满足 · 次日加仓 ${nextFraction}`
      : (nextFraction ? `等待加仓 ${nextFraction}` : "三段建仓完成");
    return `
      <tr>
        <td><strong>${escapeHtml(row.name || row.ts_code || "-")}</strong><span>${escapeHtml(row.ts_code || "")}</span>${bloodChipXueqiuLink(row)}</td>
        <td><strong>${escapeHtml(row.stage_label || "-")}</strong><span>已部署 ${fmtRate(row.deployed_fraction, 1)}</span></td>
        <td>${escapeHtml(row.entry_date || "-")}<span>均价 ${fmtPrice(row.entry_fill)}</span></td>
        <td>${row.holding_sessions ?? "-"}<span>残差 ${fmtRate(row.current_residual_return_3d, 2)}</span></td>
        <td class="${Number(row.estimated_net_return || 0) >= 0 ? "positive" : "negative"}">${fmtRate(row.estimated_net_return, 2)}</td>
        <td class="blood-chip-rule-cell"><strong>${escapeHtml(nextAction)}</strong><span>${escapeHtml(row.next_trigger || "-")}</span></td>
        <td>${fmtPrice(row.stop_price)}<span>首仓固定止损</span></td>
        <td>${row.reentry_number || 0}</td>
      </tr>
    `;
  }).join("") || `<tr><td colspan="8" class="empty-cell">当前没有策略模拟持仓</td></tr>`;

  const exits = payload.recent_exits || [];
  const reasonLabels = { stop_loss: "止损", time_exit: "到期退出" };
  exitRows.innerHTML = exits.map((row) => `
    <tr>
      <td><strong>${escapeHtml(row.name || row.ts_code || "-")}</strong><span>${escapeHtml(row.ts_code || "")}</span>${bloodChipXueqiuLink(row)}</td>
      <td>${reasonLabels[row.exit_reason] || escapeHtml(row.exit_reason || "-")}</td>
      <td class="${Number(row.net_return || 0) >= 0 ? "positive" : "negative"}">${fmtRate(row.net_return, 2)}</td>
      <td>${row.holding_sessions ?? "-"}</td>
      <td>#${row.shock_event_id || "-"}${row.reentry_number ? ` · 再入${row.reentry_number}` : ""}</td>
    </tr>
  `).join("") || `<tr><td colspan="5" class="empty-cell">今日暂无止损或到期退出</td></tr>`;

  const iteration = payload.daily_iteration || {};
  const symbolList = (items) => (items || []).map((item) => escapeHtml(item)).join("、") || "无";
  const stageChanges = (iteration.advanced_positions || []).map((item) => (
    `${escapeHtml(item.ts_code)} ${item.from_stage}→${item.to_stage} 段`
  )).join("、") || "无";
  iterationNode.innerHTML = `
    <div><span>对比日期</span><strong>${escapeHtml(iteration.previous_signal_date || "首次快照")}</strong></div>
    <div><span>新增候选</span><strong>${symbolList(iteration.added_candidates)}</strong></div>
    <div><span>移出候选</span><strong>${symbolList(iteration.removed_candidates)}</strong></div>
    <div><span>连续候选</span><strong>${symbolList(iteration.continued_candidates)}</strong></div>
    <div><span>新建首仓</span><strong>${symbolList(iteration.new_positions)}</strong></div>
    <div><span>加仓阶段推进</span><strong>${stageChanges}</strong></div>
    <div><span>待次日加仓</span><strong>${symbolList(iteration.ready_additions)}</strong></div>
    <div><span>本日退出</span><strong>${symbolList(iteration.closed_positions)}</strong></div>
  `;

  const evidence = payload.research_evidence || {};
  const development = evidence.development_2014_2019 || {};
  const validation = evidence.iteration_2020_2022 || {};
  const diagnostic = evidence.seen_diagnostic_2023_2026 || {};
  const kdjOverlay = evidence.kdj_overlay || {};
  evidenceNode.innerHTML = `
    <div><span>2014–2019 研发</span><strong>${development.trades || 0} 笔 · 总收益 ${fmtRate(development.total_return, 2)} · 资金PF ${development.capital_profit_factor || "-"}</strong></div>
    <div><span>2020–2022 迭代</span><strong>${validation.trades || 0} 笔 · 总收益 ${fmtRate(validation.total_return, 2)} · 回撤 ${fmtRate(validation.maximum_drawdown, 2)}</strong></div>
    <div><span>2023–2026 已见诊断</span><strong>${diagnostic.trades || 0} 笔 · 总收益 ${fmtRate(diagnostic.total_return, 2)} · 沪深300 ${fmtRate(diagnostic.benchmark_total_return, 2)}</strong></div>
    <div><span>KDJ路径层</span><strong>${kdjOverlay.deployment === "annotation_only" ? "仅标注，不参与排序" : "参与排序"} · ${escapeHtml(kdjOverlay.reason || "")}</strong></div>
    <p>${escapeHtml(evidence.warning || "")}</p>
  `;
}

function stateLabel(stateName) {
  const labels = {
    RECOMMENDED: "推荐",
    CAUTION: "谨慎",
    AVOID: "回避",
    WATCH: "观察",
    BUILDING: "建仓",
    CORE: "核心",
    T_ACTIVE: "做T",
    REDUCE: "降仓",
    EXIT: "清仓",
    COOLDOWN: "冷却",
  };
  return labels[stateName] || stateName || "-";
}

function longSignalClass(kind, value) {
  if (value == null || value === "") return "";
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return "";
  if (kind === "price-score" && numeric >= 80) return " long-price-signal price-score";
  if (kind === "pr" && numeric < 1) return " long-price-signal pr-under-one";
  if (kind === "valuation-percentile") {
    if (numeric <= 10) return " long-price-signal percentile-10";
    if (numeric <= 20) return " long-price-signal percentile-20";
  }
  return "";
}

function renderValueKdjPlan() {
  const meta = document.querySelector("#valueKdjMeta");
  const rows = document.querySelector("#valueKdjRows");
  const entries = document.querySelector("#valueKdjEntryRows");
  const entryMeta = document.querySelector("#valueKdjEntryMeta");
  entries.replaceChildren();
  entryMeta.textContent = "";
  const payload = state.longPayload;
  renderDateStatus();
  renderCalendar();
  rows.replaceChildren();
  if (state.longLoading || state.longError || payload?.variant !== "value_kdj") {
    meta.textContent = state.longLoading ? "正在读取当日筛选结果…" : state.longError || "等待加载";
    return;
  }
  const follow = payload.entry_tracking;
  entryMeta.textContent = follow?.execution_date
    ? `${follow.execution_date} · ${follow.phase === "open" ? "开盘后核验" : "盘后复核"} · ${follow.status}`
    : follow?.status || "暂无核验记录";
  for (const item of follow?.rows || []) {
    const tr = entries.insertRow();
    const cells = [`${item.name}（${item.ts_code}）`, item.status === "待核实" ? "待核实" : item.triggered ? "已触发" : "未触发",
      item.open?.toFixed(2) ?? "—", item.gap_pct == null ? "—" : `${item.gap_pct.toFixed(2)}%`,
      item.shares ? `${item.shares} 股` : "—", item.reason];
    for (const value of cells) tr.insertCell().textContent = value;
  }
  const breadth = payload.market_count ? ` · 下跌 ${payload.decliners}/${payload.market_count} 只` : "";
  meta.textContent = `${payload.signal_date} · ${payload.candidates.length} 只 · ${payload.reason} · 沪深 300 近 20 日 ${(payload.market_return20 * 100).toFixed(2)}%${breadth}`;
  for (const item of payload.candidates) {
    const row = rows.insertRow();
    const cells = [
      `${item.name}（${item.ts_code}）`,
      `${(item.stock_return20 * 100).toFixed(2)}%`,
      `${item.k.toFixed(1)} / ${item.j.toFixed(1)}`,
      `${item.pe_pct.toFixed(1)}% / ${item.pr_pct.toFixed(1)}%`,
      `${item.industry} · ${item.quarter} · ${item.peer_n} 家 · ${item.improved} 项改善`,
      `${item.margin_change_pp.toFixed(2)} 个百分点`,
      `${item.cash_change_pp.toFixed(2)} 个百分点`,
    ];
    for (const value of cells) row.insertCell().textContent = value;
  }
}

function renderLongStockPool() {
  const body = document.querySelector("#longStockRows");
  const meta = document.querySelector("#longPoolMeta");
  const counts = document.querySelector("#longStateCounts");
  if (!body || !meta || !counts) return;
  syncLongStrategyPanels();
  if (state.longVariant === "value_kdj") {
    renderValueKdjPlan();
    return;
  }
  if (state.longVariant === "blood_chip") {
    renderBloodChipLongPlan();
    return;
  }
  syncLongSortHeaders();
  renderLongPriceScoreBacktest();
  document.querySelectorAll(".long-variant-button").forEach((button) => {
    const active = button.dataset.longVariant === state.longVariant;
    button.classList.toggle("active", active);
    button.setAttribute("aria-pressed", String(active));
  });
  if (state.longLoading) {
    meta.textContent = "正在计算好股票与历史归一化价格分...";
    counts.innerHTML = "";
    body.innerHTML = `<tr><td colspan="14" class="empty-cell">正在加载最近 7 年月末估值历史并计算双 PR...</td></tr>`;
    return;
  }
  if (state.longError) {
    meta.textContent = "加载失败";
    counts.innerHTML = "";
    body.innerHTML = `<tr><td colspan="14" class="empty-cell error-cell">${escapeHtml(state.longError)}；请点击“更新本页”重试。</td></tr>`;
    return;
  }
  const payload = state.longPayload;
  if (!payload) {
    meta.textContent = "等待加载";
    counts.innerHTML = "";
    body.innerHTML = `<tr><td colspan="14" class="empty-cell">切到长线策略后加载股票池</td></tr>`;
    return;
  }
  const totalGoodStocks = payload.quality_price_summary?.good_stock_count ?? payload.stocks.length;
  const activeSortLabel = LONG_SORT_LABELS[state.longSort.key];
  const sortLabel = activeSortLabel
    ? ` · ${activeSortLabel}${state.longSort.direction === "asc" ? "升序" : "降序"}`
    : "";
  meta.textContent = `信号日 ${payload.signal_date} · 展示 ${payload.stocks.length}/${totalGoodStocks} 只好股票 · 预测仅展示${sortLabel}`;
  const recommendationCounts = payload.state_counts || {};
  counts.innerHTML = Object.entries(recommendationCounts).map(([key, value]) => (
    `<span class="state-pill ${key}">${stateLabel(key)} ${value}</span>`
  )).join("");
  if (!payload.stocks.length) {
    body.innerHTML = `<tr><td colspan="14" class="empty-cell">当前没有公司同时通过好股票标准与数据完整性门槛</td></tr>`;
    return;
  }
  const metric = (value, digits = 1) => value == null || !Number.isFinite(Number(value))
    ? "-"
    : Number(value).toFixed(digits);
  const valueWithUnit = (value, digits, unit) => value == null || !Number.isFinite(Number(value))
    ? "-"
    : `${Number(value).toFixed(digits)}${unit}`;
  const percentile = (value, points) => {
    const percentileText = value == null || !Number.isFinite(Number(value))
      ? "历史 -"
      : `历史 ${Number(value).toFixed(0)}%`;
    const pointCount = Number(points || 0);
    return pointCount > 0 ? `${percentileText} · ${pointCount}点` : percentileText;
  };
  body.innerHTML = sortedLongStocks(payload.stocks).map((item) => {
    const xueqiuUrl = xueqiuStockUrl(item.ts_code);
    return `
    <tr data-watchlist-symbol="${item.ts_code}" data-watchlist-name="${item.name || ""}" data-watchlist-note="${escapeHtml(watchlistSourceNote(payload.signal_date, `${payload.variant_name} · ${recommendationLevel(item).label}`))}" tabindex="0">
      <td>${recommendationBadge(item, false)}</td>
      <td>
        <strong>${escapeHtml(item.ts_code)}</strong>
        <span>${escapeHtml(item.name || "")}</span>
        <span>现价 ${fmtPrice(item.close)}</span>
        ${xueqiuUrl ? `
          <a class="xueqiu-stock-link long-xueqiu-link" data-long-xueqiu href="${escapeHtml(xueqiuUrl)}" target="_blank" rel="noopener noreferrer" aria-label="在雪球查看 ${escapeHtml(item.name || item.ts_code)}">
            雪球 ↗
          </a>
        ` : `<span class="xueqiu-stock-unavailable">—</span>`}
      </td>
      <td>${escapeHtml(item.industry || "-")}</td>
      <td>
        <span class="score-stack">
          <strong>${metric(item.good_stock_score)} 分</strong>
          <em>盈利 ${metric(item.profitability_score)} · 成长 ${metric(item.fundamental_growth_score)}</em>
          <em>安全 ${metric(item.balance_sheet_score)} · 稳定 ${metric(item.business_stability_score)}</em>
        </span>
      </td>
      <td>
        <span class="score-stack left">
          <strong class="long-signal-value${longSignalClass("price-score", item.price_score)}">${metric(item.price_score)} 分</strong>
          <em>${escapeHtml(priceScoreDetail(item))}</em>
        </span>
      </td>
      <td>
        <span class="score-stack metric-stack">
          <strong>${valueWithUnit(item.roe, 2, "%")}</strong>
          <em>${percentile(item.roe_hist_percentile, item.roe_history_points)}</em>
        </span>
      </td>
      <td>
        <span class="score-stack metric-stack">
          <strong>${metric(item.pe_ttm, 2)}</strong>
          <em class="long-signal-value${longSignalClass("valuation-percentile", item.pe_hist_percentile)}">${percentile(item.pe_hist_percentile, item.valuation_history_points)}</em>
        </span>
      </td>
      <td>
        <span class="score-stack metric-stack">
          <strong>${metric(item.pb, 2)}</strong>
          <em class="long-signal-value${longSignalClass("valuation-percentile", item.pb_hist_percentile)}">${percentile(item.pb_hist_percentile, item.valuation_history_points)}</em>
        </span>
      </td>
      <td>
        <span class="score-stack metric-stack">
          <strong class="long-signal-value${longSignalClass("pr", item.pr_from_pe)}">${metric(item.pr_from_pe, 3)}</strong>
          <em class="long-signal-value${longSignalClass("valuation-percentile", item.pr_pe_hist_percentile)}">${percentile(item.pr_pe_hist_percentile, item.valuation_history_points)}</em>
          <em>权重 ${Math.round(Number(item.pr_pe_weight || 0) * 100)}%</em>
        </span>
      </td>
      <td>
        <span class="score-stack metric-stack">
          <strong class="long-signal-value${longSignalClass("pr", item.pr_from_pb)}">${metric(item.pr_from_pb, 3)}</strong>
          <em class="long-signal-value${longSignalClass("valuation-percentile", item.pr_pb_hist_percentile)}">${percentile(item.pr_pb_hist_percentile, item.valuation_history_points)}</em>
          <em>权重 ${Math.round(Number(item.pr_pb_weight || 0) * 100)}%</em>
        </span>
      </td>
      ${analystForecastCell(item, 0)}
      ${analystForecastCell(item, 1)}
      ${analystForecastCell(item, 2)}
      <td class="reason-cell">${escapeHtml(item.display_reason || item.reason || "-")}</td>
    </tr>`;
  }).join("");
}

function renderConvertibleBondPage() {
  const rootPayload = state.cbPayload;
  const payload = activeCbPlan();
  const rows = document.querySelector("#cbRows");
  const meta = document.querySelector("#cbPlanMeta");
  const metrics = document.querySelector("#cbMetrics");
  const strategyWrap = document.querySelector("#cbStrategyCards");
  const detailTitle = document.querySelector("#cbDetailTitle");
  const detailMeta = document.querySelector("#cbDetailMeta");
  const detail = document.querySelector("#cbPlanDetail");
  if (!rows || !meta || !metrics || !detail) return;
  const generatedAt = document.querySelector("#generatedAt");
  if (state.cbLoading) {
    if (generatedAt) generatedAt.textContent = "正在加载可转债计划";
    meta.textContent = "正在读取最近可用的可转债计划快照...";
    metrics.innerHTML = "";
    if (strategyWrap) strategyWrap.innerHTML = "";
    rows.innerHTML = `<tr><td colspan="11" class="empty-cell">正在读取低位网格策略候选...</td></tr>`;
    detail.innerHTML = `<div class="empty-state">正在读取分批买入和网格计划...</div>`;
    return;
  }
  if (!rootPayload || !payload) {
    if (generatedAt && state.activePage === "cb") generatedAt.textContent = "等待可转债计划";
    meta.textContent = "等待加载";
    metrics.innerHTML = "";
    if (strategyWrap) strategyWrap.innerHTML = "";
    rows.innerHTML = `<tr><td colspan="11" class="empty-cell">切到可转债页面后加载候选计划</td></tr>`;
    detail.innerHTML = `<div class="empty-state">选择一只可转债查看操作计划</div>`;
    return;
  }
  const plans = cbStrategyPlans();
  const primaryPlan = plans[0] || payload;
  const market = payload.market_state || primaryPlan.market_state || {};
  if (!state.selectedCbStrategy && plans.length) state.selectedCbStrategy = "all";
  const activeStrategyKey = state.selectedCbStrategy || "all";
  const candidates = cbCandidateGroups(activeStrategyKey);
  if (generatedAt && state.activePage === "cb") generatedAt.textContent = `更新于 ${rootPayload.generated_at || ""}`;
  if (strategyWrap) {
    const totalGroups = cbCandidateGroups("all");
    const allCard = `
        <button class="cb-strategy-card ${activeStrategyKey === "all" ? "active" : ""}" type="button" data-cb-strategy="all" aria-pressed="${activeStrategyKey === "all"}">
          <span>全策略</span>
          <strong>全部策略命中</strong>
          <em>${totalGroups.length} 只去重候选 · 点击转债查看全部计划</em>
        </button>
      `;
    strategyWrap.innerHTML = allCard + plans.map((plan) => {
      const strategy = plan.strategy || {};
      const bt2024 = strategy.backtest?.from_2024 || {};
      const active = strategy.key === activeStrategyKey;
      return `
        <button class="cb-strategy-card ${active ? "active" : ""}" type="button" data-cb-strategy="${strategy.key || ""}" aria-pressed="${active}">
          <span>${strategy.style || "策略"}</span>
          <strong>${strategy.name || strategy.key || "-"}</strong>
          <em>${(plan.candidates || []).length} 只 · 2024+ 年化 ${fmtRate(bt2024.annual_return, 2)} · Sharpe ${bt2024.sharpe == null ? "-" : Number(bt2024.sharpe).toFixed(2)} · 回撤 ${fmtRate(bt2024.max_drawdown, 2)}</em>
        </button>
      `;
    }).join("");
    strategyWrap.querySelectorAll("[data-cb-strategy]").forEach((el) => {
      el.addEventListener("click", () => {
        state.selectedCbStrategy = el.dataset.cbStrategy;
        const groups = cbCandidateGroups(state.selectedCbStrategy);
        state.selectedCbCode = groups?.[0]?.ts_code || null;
        renderConvertibleBondPage();
      });
    });
  }
  const strategyName = activeStrategyKey === "all" ? "全部可转债策略" : (payload.strategy?.name || "可转债策略");
  const snapshotNote = rootPayload.cache?.stale
    ? ` · 最近可用快照 ${rootPayload.cache.snapshot_date || payload.trade_date || rootPayload.trade_date}`
    : "";
  const quality = rootPayload.data_quality || {};
  const qualityNote = quality.stale
    ? ` · 最新溢价缺失，已回退 ${quality.resolved_trade_date || payload.trade_date || rootPayload.trade_date}`
    : "";
  meta.textContent = `${strategyName} · 信号日 ${payload.trade_date || rootPayload.trade_date} · ${market.entry_permission || "-"}${snapshotNote}${qualityNote}`;
  metrics.innerHTML = `
    <div><span>去重候选</span><strong>${candidates.length} 只</strong></div>
    <div><span>当前策略</span><strong>${activeStrategyKey === "all" ? `${plans.length} 套` : (payload.strategy?.name || "-")}</strong></div>
    <div><span>2024+回撤</span><strong class="negative">${activeStrategyKey === "all" ? "-" : fmtRate(payload.strategy?.backtest?.from_2024?.max_drawdown, 2)}</strong></div>
    <div><span>双低中位</span><strong>${Number(market.median_double_low || 0).toFixed(1)}</strong></div>
    <div><span>20日趋势</span><strong class="${Number(market.trend_20d || 0) < 0 ? "negative" : "positive"}">${fmtRate(market.trend_20d, 3)}</strong></div>
    <div><span>趋势广度</span><strong>${fmtRate(market.trend_breadth, 1)}</strong></div>
    <div><span>执行状态</span><strong>${market.entry_permission || "-"}</strong><em>${market.existing_grid_permission || ""}</em></div>
  `;
  if (!candidates.length) {
    rows.innerHTML = `<tr><td colspan="11" class="empty-cell">当前没有满足低位网格条件的可转债</td></tr>`;
    detail.innerHTML = `<div class="empty-state">暂无可执行候选，等待低位条件或市场状态恢复</div>`;
    return;
  }
  rows.innerHTML = candidates.map((item) => {
    const plan = item.operation_plan || {};
    const active = item.ts_code === state.selectedCbCode;
    return `
      <tr class="${active ? "selected-row" : ""}" data-cb-code="${item.ts_code}">
        <td><strong>${item.ts_code}</strong></td>
        <td>${item.bond_name || "-"}</td>
        <td><strong>${item.stock_code || item.stk_code || "-"}</strong><span>${item.stock_name || "-"}</span></td>
        <td>${fmtPrice(item.close)}</td>
        <td>${Number(item.premium_rate || 0).toFixed(1)}%</td>
        <td>${Number(item.double_low || 0).toFixed(1)}</td>
        <td>${fmtRate(item.price_position_252, 1)}</td>
        <td><strong>${item.risk_label || "-"}</strong><span>${plan.grid_step_pct || 0}% 网格</span></td>
        <td><strong>${plan.max_parts || 0}份</strong><span>首批 ${plan.first_buy_parts || 0}份</span></td>
        <td>${(item.allStrategies || item.strategies || []).map((hit) => `<span class="strategy-hit">${hit.name}</span>`).join("")}</td>
        <td>${item.action || "-"}</td>
      </tr>
    `;
  }).join("");
  rows.querySelectorAll("[data-cb-code]").forEach((el) => {
    el.addEventListener("click", () => {
      state.selectedCbCode = el.dataset.cbCode;
      renderConvertibleBondPage();
    });
  });
  const selected = candidates.find((item) => item.ts_code === state.selectedCbCode) || candidates[0];
  if (!selected) return;
  state.selectedCbCode = selected.ts_code;
  if (detailTitle) detailTitle.textContent = `${selected.ts_code} ${selected.bond_name || ""}`;
  if (detailMeta) {
    detailMeta.textContent = `${selected.stock_code || selected.stk_code || "-"} ${selected.stock_name || "-"} · ${selected.risk_label || "标准"} · 价格 ${fmtPrice(selected.close)} · 溢价 ${Number(selected.premium_rate || 0).toFixed(1)}% · 双低 ${Number(selected.double_low || 0).toFixed(1)}`;
  }
  detail.innerHTML = (selected.allStrategies || selected.strategies || []).map((hit) => {
    const item = hit.candidate || selected;
    const plan = item.operation_plan || {};
    return `
      <section class="cb-strategy-plan-block">
        <div class="cb-strategy-plan-head">
          <span>${hit.style}</span>
          <strong>${hit.name}</strong>
          <em>${item.action || "-"}</em>
        </div>
        <section class="cb-plan-summary">
          <article>
            <span>策略动作</span>
            <strong>${item.action || "-"}</strong>
            <p>${item.execution_enabled ? "可按计划分批执行" : "市场过滤为弱市，未成交网格暂停；已有实际持仓才继续管理"}</p>
          </article>
          <article>
            <span>份数口径</span>
            <strong>${plan.unit_definition || payload.unit_definition}</strong>
            <p>最大 ${plan.max_parts || 0} 份；首批 ${plan.first_buy_parts || 0} 份</p>
          </article>
          <article>
            <span>网格大小</span>
            <strong>${plan.grid_step_pct || 0}%</strong>
            <p>约 ${fmtPrice(plan.grid_step_price)} 元/格，以当前参考价动态折算</p>
          </article>
          <article>
            <span>趋势过滤</span>
            <strong>${item.trend_strength == null ? "-" : Number(item.trend_strength).toFixed(0)} / ${item.six_sword_daily == null ? "-" : Number(item.six_sword_daily).toFixed(0)}</strong>
            <p>5日 ${fmtPct(item.return_5d, 2)} · 1日 ${fmtPct(item.return_1d, 2)} · 60日位置 ${fmtRate(item.price_position_60d, 1)}</p>
          </article>
        </section>
        <section class="cb-grid-columns">
          <div>
            <h4>买入网格</h4>
            ${(plan.buy_levels || []).map((level) => `
              <article class="cb-level-card">
                <span>第 ${level.level} 格 · ${level.trigger_pct}%</span>
                <strong>${fmtPrice(level.trigger_price)}</strong>
                <p>买入 ${level.buy_parts} 份，持仓增至 ${level.target_total_parts} 份</p>
                <em>${level.condition}</em>
              </article>
            `).join("") || `<div class="empty-state">没有加仓网格</div>`}
          </div>
          <div>
            <h4>止盈网格</h4>
            ${(plan.sell_levels || []).map((level) => `
              <article class="cb-level-card sell">
                <span>第 ${level.level} 档 · +${level.trigger_pct}%</span>
                <strong>${fmtPrice(level.trigger_price)}</strong>
                <p>卖出 ${level.sell_parts} 份，剩余 ${level.target_remaining_parts} 份</p>
                <em>${level.condition}</em>
              </article>
            `).join("") || `<div class="empty-state">没有止盈网格</div>`}
          </div>
          <div>
            <h4>风控</h4>
            ${(plan.risk_controls || []).map((risk) => `
              <article class="cb-level-card risk">
                <span>${risk.name}</span>
                <strong>${risk.trigger_price ? fmtPrice(risk.trigger_price) : "事件触发"}</strong>
                <p>${risk.action}</p>
              </article>
            `).join("") || `<div class="empty-state">没有风控规则</div>`}
          </div>
        </section>
      </section>
    `;
  }).join("");
}

function allotmentStatusClass(stage) {
  if (["registered", "exchange_approved"].includes(stage)) return "ready";
  if (["accepted", "shareholder_approved", "board_plan"].includes(stage)) return "pipeline";
  if (stage === "issuing") return "watching";
  if (stage === "delisted") return "delisted";
  return "listed";
}

function allotmentStockCell(item) {
  const stockCode = item.stock_code || "";
  const stockName = item.stock_name || "";
  const xueqiuUrl = xueqiuStockUrl(stockCode);
  if (!xueqiuUrl) {
    return `<strong>${escapeHtml(stockCode || "--")}</strong><em>${escapeHtml(stockName || "--")}</em>`;
  }
  return `
    <a class="allotment-xueqiu-link" data-allotment-xueqiu href="${escapeHtml(xueqiuUrl)}" target="_blank" rel="noopener noreferrer" aria-label="在雪球查看 ${escapeHtml(stockName || stockCode)}">
      <strong>${escapeHtml(stockCode)}</strong>
      <em>${escapeHtml(stockName || "--")} · 雪球 ↗</em>
    </a>
  `;
}

const allotmentSortConfig = {
  rights_value_pct: { type: "number", defaultDirection: "desc" },
  kdj_daily_j: { type: "number", defaultDirection: "desc" },
  kdj_weekly_j: { type: "number", defaultDirection: "desc" },
  kdj_monthly_j: { type: "number", defaultDirection: "desc" },
  announce_date: { type: "date", defaultDirection: "asc" },
  record_date: { type: "date", defaultDirection: "asc" },
  pay_date: { type: "date", defaultDirection: "asc" },
  issue_date: { type: "date", defaultDirection: "asc" },
};
const allotmentStageFlow = [
  { stage: "board_plan", status: "董事会预案" },
  { stage: "shareholder_approved", status: "股东大会通过" },
  { stage: "accepted", status: "交易所受理" },
  { stage: "exchange_approved", status: "上市委通过" },
  { stage: "registered", status: "同意注册" },
  { stage: "issuing", status: "发行公告" },
];

function allotmentSortValue(item, key, type) {
  const value = item?.[key];
  if (value === null || value === undefined || value === "") return null;
  if (type === "date") {
    const time = new Date(value).getTime();
    return Number.isFinite(time) ? time : null;
  }
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}

function sortedAllotmentRecords(records) {
  const sort = state.cbAllotmentSort;
  if (!sort?.key) return records;
  const config = allotmentSortConfig[sort.key];
  if (!config) return records;
  const direction = sort.direction === "asc" ? 1 : -1;
  return [...records].sort((a, b) => {
    const av = allotmentSortValue(a, sort.key, config.type);
    const bv = allotmentSortValue(b, sort.key, config.type);
    if (av === null && bv === null) return 0;
    if (av === null) return 1;
    if (bv === null) return -1;
    if (av === bv) return 0;
    return av > bv ? direction : -direction;
  });
}

function allotmentStatusOptions(records) {
  const counts = records.reduce((map, item) => {
    const stage = item.stage || "";
    if (!stage) return map;
    map.set(stage, (map.get(stage) || 0) + 1);
    return map;
  }, new Map());
  const ordered = allotmentStageFlow
    .filter((item) => counts.has(item.stage))
    .map((item) => ({ ...item, count: counts.get(item.stage) || 0 }));
  const configured = new Set(ordered.map((item) => item.stage));
  const extras = [...counts.keys()]
    .filter((stage) => !configured.has(stage))
    .sort()
    .map((stage) => {
      const sample = records.find((item) => item.stage === stage);
      return {
        stage,
        status: sample?.status || stage || "未知状态",
        count: counts.get(stage) || 0,
      };
    });
  return [...ordered, ...extras];
}

function filteredAllotmentRecords(records) {
  const selected = state.cbAllotmentStatusFilters;
  if (!selected?.size) return records;
  return records.filter((item) => selected.has(item.stage));
}

function renderAllotmentStatusFilters(options) {
  const container = document.querySelector("#allotmentStatusFilters");
  if (!container) return;
  const validStages = new Set(options.map((item) => item.stage));
  state.cbAllotmentStatusFilters = new Set(
    [...state.cbAllotmentStatusFilters].filter((stage) => validStages.has(stage))
  );
  const selected = state.cbAllotmentStatusFilters;
  container.innerHTML = `
    <span>状态筛选</span>
    <div class="allotment-status-filter-options">
      <label class="allotment-status-filter-option">
        <input type="checkbox" data-allotment-status-filter="all" ${selected.size === 0 ? "checked" : ""} />
        <span>全部</span>
      </label>
      ${options.map((item) => `
        <label class="allotment-status-filter-option">
          <input type="checkbox" data-allotment-status-filter="${item.stage}" ${selected.has(item.stage) ? "checked" : ""} />
          <span>${item.status}${item.count == null ? "" : ` ${item.count}`}</span>
        </label>
      `).join("")}
    </div>
  `;
  container.querySelectorAll("[data-allotment-status-filter]").forEach((input) => {
    input.addEventListener("change", () => {
      const stage = input.dataset.allotmentStatusFilter;
      if (stage === "all") {
        state.cbAllotmentStatusFilters.clear();
      } else if (input.checked) {
        state.cbAllotmentStatusFilters.add(stage);
      } else {
        state.cbAllotmentStatusFilters.delete(stage);
      }
      renderConvertibleBondAllotments();
    });
  });
}

function bindAllotmentSortHeaders() {
  document.querySelectorAll("[data-allotment-sort]").forEach((button) => {
    const key = button.dataset.allotmentSort;
    const config = allotmentSortConfig[key];
    const active = state.cbAllotmentSort?.key === key;
    const direction = active ? state.cbAllotmentSort.direction : config?.defaultDirection;
    button.classList.toggle("active", active);
    button.setAttribute("aria-sort", active ? (direction === "asc" ? "ascending" : "descending") : "none");
    button.dataset.direction = active ? direction : "";
    button.onclick = () => {
      const current = state.cbAllotmentSort;
      const nextDirection = current?.key === key
        ? (current.direction === "asc" ? "desc" : "asc")
        : config.defaultDirection;
      state.cbAllotmentSort = { key, direction: nextDirection };
      renderConvertibleBondAllotments();
    };
  });
}

function renderConvertibleBondAllotments() {
  const summary = document.querySelector("#allotmentSummary");
  const rows = document.querySelector("#allotmentRows");
  if (!summary || !rows) return;
  const generatedAt = document.querySelector("#generatedAt");
  bindAllotmentSortHeaders();
  if (state.cbAllotmentLoading) {
    if (generatedAt) generatedAt.textContent = "正在加载配债股数据";
    summary.innerHTML = `
      <span>数据状态</span>
      <strong>正在加载</strong>
      <em>正在读取可转债基础资料和发行配售数据</em>
      <button id="cbAllotmentRefreshButton" class="secondary-button" type="button" disabled>刷新中</button>
    `;
    rows.innerHTML = `<tr><td colspan="16" class="empty-cell">正在加载配债股跟踪数据...</td></tr>`;
    return;
  }
  const payload = state.cbAllotmentPayload;
  if (!payload) {
    const errorMessage = state.cbAllotmentError;
    if (generatedAt && state.activePage === "cbAllotment") {
      generatedAt.textContent = errorMessage ? "配债股数据加载失败" : "等待加载配债股数据";
    }
    summary.innerHTML = `
      <span>数据状态</span>
      <strong>${errorMessage ? "加载失败" : "等待加载"}</strong>
      <em>${errorMessage || "切到配债股页面后读取后端数据"}</em>
      <button id="cbAllotmentRefreshButton" class="secondary-button" type="button">${errorMessage ? "重试" : "加载数据"}</button>
    `;
    rows.innerHTML = `<tr><td colspan="16" class="empty-cell">${errorMessage || "切到配债股页面后加载后端数据"}</td></tr>`;
    document.querySelector("#cbAllotmentRefreshButton")?.addEventListener("click", () => {
      loadConvertibleBondAllotments().catch(showError);
    });
    return;
  }
  if (generatedAt && state.activePage === "cbAllotment") generatedAt.textContent = `更新于 ${payload.generated_at || ""}`;
  const source = payload.data_sources || {};
  const basicRows = source.basic?.rows ?? 0;
  const issueRows = source.issue?.rows ?? 0;
  const issueAvailable = Boolean(source.issue?.available);
  const quality = payload.quality || {};
  const qualityMetrics = quality.metrics || {};
  const stockDailyQuality = qualityMetrics.stock_daily_match || {};
  const weeklyJQuality = qualityMetrics.kdj_weekly_j || {};
  const monthlyJQuality = qualityMetrics.kdj_monthly_j || {};
  const allRecords = payload.records || [];
  const statusOptions = allotmentStatusOptions(allRecords);
  renderAllotmentStatusFilters(statusOptions);
  const filteredRecords = filteredAllotmentRecords(allRecords);
  summary.innerHTML = `
    <span>数据状态</span>
    <strong>${filteredRecords.length} / ${allRecords.length} 条前置阶段</strong>
    <em>行情 ${stockDailyQuality.count ?? source.stock_daily?.matched ?? 0}/${stockDailyQuality.total ?? source.stock_daily?.requested ?? 0} · 周/月 J ${weeklyJQuality.count ?? "-"}/${weeklyJQuality.total ?? "-"}、${monthlyJQuality.count ?? "-"}/${monthlyJQuality.total ?? "-"} · 六阶段队列 ${source.pipeline?.rows ?? 0} 行 · 发行明细 ${source.cninfo_issue?.rows ?? 0} 行 · cb_issue ${issueAvailable ? `${issueRows} 行` : "未可用"}</em>
    <button id="cbAllotmentRefreshButton" class="secondary-button" type="button" data-refresh-scope="cbAllotment">更新行情与配债</button>
  `;
  document.querySelector("#cbAllotmentRefreshButton")?.addEventListener("click", () => {
    startLatestDataRefresh("cbAllotment");
  });
  const records = sortedAllotmentRecords(filteredRecords);
  if (!records.length) {
    rows.innerHTML = `<tr><td colspan="16" class="empty-cell">当前状态下暂无配债股；可切换状态或点击更新行情与配债</td></tr>`;
    return;
  }
  rows.innerHTML = records.map((item) => `
    <tr data-watchlist-symbol="${item.stock_code || ""}" data-watchlist-name="${item.stock_name || ""}" data-watchlist-note="${escapeHtml(allotmentWatchlistSourceNote(item, payload))}" tabindex="0">
      <td><span class="allotment-status ${allotmentStatusClass(item.stage)}">${item.status || "-"}</span></td>
      <td>${allotmentStockCell(item)}</td>
      <td><strong>${fmtPrice(item.stock_price)}</strong><em>${item.stock_price_date || "--"}</em></td>
      <td>${fmtNumber(item.kdj_daily_j)}</td>
      <td>${fmtNumber(item.kdj_weekly_j)}</td>
      <td>${fmtNumber(item.kdj_monthly_j)}</td>
      <td>${fmtPct(item.rights_value_pct)}</td>
      <td>${item.shares_for_one_lot || item.shares_for_10_bonds || "--"}</td>
      <td>${item.announce_date || "--"}</td>
      <td>${item.record_date || "--"}</td>
      <td>${item.pay_date || "--"}</td>
      <td>${item.issue_date || "--"}</td>
      <td><strong>${item.bond_code || "--"}</strong><em>${item.bond_name || item.announcement_title || "--"} · ${item.rating || "未评级"}</em></td>
      <td><strong>${item.allot_code || "--"}</strong><em>${item.allot_name || "等待公告"}</em></td>
      <td><strong>${item.list_date || "--"}</strong><em>转股 ${item.convert_start_date || "--"} 至 ${item.convert_end_date || "--"}</em></td>
      <td><strong>${item.allotment_note || "--"}</strong><em>${item.risk_note || "--"}</em></td>
    </tr>
  `).join("");
}

function transitionMoney(value) { return Number.isFinite(Number(value)) && value != null ? Number(value).toLocaleString("zh-CN", { maximumFractionDigits: 2 }) : "—"; }
function transitionPct(value) { return Number.isFinite(Number(value)) && value != null ? `${(Number(value) * 100).toFixed(2)}%` : "—"; }
function transitionDraftFromForm() {
  const p = state.bydPayload;
  if (!p || p.strategy !== state.transitionStrategy) return null;
  return { revision: p.account.revision, cash: Number(document.querySelector("#transitionCash").value), positions: [...document.querySelectorAll("#transitionHoldingInputs tr")].map((row) => ({ symbol: row.querySelector('[data-field="symbol"]').value.trim().toUpperCase(), entry_date: row.querySelector('[data-field="entry_date"]').value, quantity: Number(row.querySelector('[data-field="quantity"]').value), cost: Number(row.querySelector('[data-field="cost"]').value) })) };
}
function rememberTransitionDraft() {
  const draft = transitionDraftFromForm();
  if (draft) state.transitionDrafts[state.transitionStrategy] = draft;
  document.querySelector("#transitionAccountStatus").textContent = "有未保存更改；操作计划仍基于上次保存的实际账户。";
}
function renderTransitionHoldings(account) {
  const draft = state.transitionDrafts[state.transitionStrategy] || account;
  document.querySelector("#transitionCash").value = draft.cash;
  document.querySelector("#transitionHoldingInputs").innerHTML = (draft.positions || []).map((p, i) => `<tr><td><input aria-label="股票代码${i + 1}" data-field="symbol" value="${escapeHtml(p.symbol || "")}" placeholder="300001 / 688001" required pattern="(?:3[0-9]{5}(?:\\.SZ)?|688[0-9]{3}(?:\\.SH)?)" /></td><td><input aria-label="入场日期${i + 1}" data-field="entry_date" type="date" value="${escapeHtml(p.entry_date || "")}" required /></td><td><input aria-label="当前股数${i + 1}" data-field="quantity" type="number" min="1" step="1" value="${p.quantity || ""}" required /></td><td><input aria-label="每股成本${i + 1}" data-field="cost" type="number" min="0.0001" step="0.0001" value="${p.cost || ""}" required /></td><td><button type="button" data-transition-remove="${i}">移除记录</button></td></tr>`).join("");
  document.querySelector("#transitionAccountStatus").textContent = state.transitionDrafts[state.transitionStrategy] ? "有未保存更改；计划基于上次保存的记录。" : account.confirmed ? `已读取账户 · 版本${account.revision} · 成交后请更新实际现金和股数` : "尚未确认账户；请填写实际现金和持仓并保存，才能启用买入清单。";
}
function expireTransitionPlan() {
  const p = state.bydPayload;
  if (!p?.trade_date || p.expired) return;
  const now = new Intl.DateTimeFormat("sv-SE", { timeZone: "Asia/Shanghai", year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", hour12: false }).format(new Date());
  const day = now.slice(0, 10), time = now.slice(11, 16);
  if (day > p.trade_date || (day === p.trade_date && time >= "15:00")) {
    p.expired = true; p.status = "blocked"; p.can_open_new = false;
    p.issues = [...(p.issues || []), "该执行交易日已结束，请重算下一交易日计划；不要继续执行旧指令。"];
    p.buys = (p.buys || []).map((r) => ({ ...r, action: "WATCH", estimated_quantity: 0, reason: "旧计划已过期，不执行" }));
    p.holds = [...(p.holds || []), ...(p.sells || []).map((r) => ({ ...r, action: "CHECK", reason: "旧卖出计划已过期，请核对实际成交并重算" }))]; p.sells = [];
  }
}
let marketStrategyCatalog = null;
let marketStrategyCatalogRequest = null;
let marketStrategyCatalogError = false;

function loadMarketStrategyCatalog() {
  if (marketStrategyCatalogRequest || marketStrategyCatalogError) return;
  marketStrategyCatalogRequest = fetch("./market-strategy-states.json", { cache: "no-cache", signal: AbortSignal.timeout(8000) })
    .then((response) => {
      if (!response.ok) throw new Error("市场阶段说明暂不可用");
      return response.json();
    })
    .then((catalog) => {
      marketStrategyCatalog = Object.entries(catalog).map(([state, profile]) => ({ state, ...profile }));
    })
    .catch(() => { marketStrategyCatalogError = true; })
    .finally(() => {
      marketStrategyCatalogRequest = null;
      if (state.activePage === "byd") renderMarketStrategyStates(currentTransitionPlan());
    });
}

function currentTransitionPlan() {
  const plan = state.bydPayload;
  return !state.bydLoading && plan?.strategy === state.transitionStrategy ? plan : null;
}

function renderMarketStrategyStates(plan) {
  const profiles = plan?.strategy_states || marketStrategyCatalog;
  const current = plan?.market_strategy || profiles?.find((profile) => profile.state === plan?.market?.state);
  document.querySelector("#transitionCurrentStrategy").textContent = current
    ? `${plan.market.label} · ${current.name}`
    : plan?.market?.label || (state.transitionError ? "当前市场阶段待核对" : "正在识别市场阶段");
  const list = document.querySelector("#transitionStrategyStates");
  if (!profiles) {
    list.innerHTML = `<li>${marketStrategyCatalogError ? "阶段说明加载失败，请点重算计划重试。" : "正在加载五阶段策略说明…"}</li>`;
    loadMarketStrategyCatalog();
    return;
  }
  const modes = { conditional_entry: "冻结候选 · 条件买入", research: "研究观察", cash: "现金防守" };
  list.innerHTML = profiles.map((profile) => {
    const active = profile.state === plan?.market?.state;
    return `<li${active ? ' aria-current="true"' : ""}><span>${escapeHtml(profile.label)}${active ? " · 当前" : ""}</span><strong>${escapeHtml(profile.name)}</strong><p class="subline">${escapeHtml(modes[profile.mode] || "待核对")} · ${escapeHtml(profile.decision)}</p><p class="subline">${escapeHtml(profile.detail)}</p></li>`;
  }).join("");
}
function renderTransitionPage() {
  expireTransitionPlan();
  const p = currentTransitionPlan();
  const status = document.querySelector("#transitionStatus");
  if (!status) return;
  document.querySelector("#transitionStrategy").value = state.transitionStrategy;
  const ready = Boolean(p);
  renderMarketStrategyStates(p);
  status.textContent = state.bydLoading ? "正在核对行情、交易日历与持仓…" : !ready ? "计划不可用" : ({ ready: "次日条件计划已生成", needs_account: "先确认实际账户", blocked: "暂停交易 · 数据待核对" }[p.status] || "待核对");
  status.className = `transition-badge ${ready && p.status === "ready" ? "ready" : ""}`;
  if (state.activePage === "byd") document.querySelector("#generatedAt").textContent = ready ? `收盘 ${p.signal_date || "待核对"}` : state.transitionError ? "收盘数据待核对" : "正在核对收盘数据";
  if (!ready) {
    document.querySelector("#transitionSubline").textContent = "核对收盘数据、账户与下一交易日，再执行计划。";
    document.querySelector("#transitionOverview").textContent = "";
    document.querySelector("#transitionIssues").textContent = state.transitionError || "等待核对完整收盘数据与实际账户。";
    document.querySelector("#transitionBuySummary").textContent = "等待完整收盘数据与实际账户。";
    document.querySelector("#transitionBuys").textContent = "暂无可执行买入计划";
    document.querySelector("#transitionSellHold").textContent = "等待读取持仓";
    document.querySelector("#transitionExecutionRules").textContent = "";
    document.querySelector("#transitionIndices").textContent = "";
    return;
  }
  document.querySelector("#transitionSubline").textContent = `信号收盘：${p.signal_date || "待更新"} → 执行交易日：${p.trade_date || "待确认"} · ${p.label}账户 · ${p.execution_time || "次日收盘"}`;
  document.querySelector("#transitionOverview").innerHTML = [["市场状态", p.market.label], ["账户权益参考", transitionMoney(p.equity)], ["可用现金", transitionMoney(p.account.cash)], ["单股建仓预算", transitionMoney(p.per_stock_budget)], ["实际持仓", `${p.account.positions.length} / 5`], ["新仓条件", p.can_open_new ? "允许条件买入" : "不买入 / 待核对"]].map(([k,v]) => `<div><span>${escapeHtml(k)}</span><strong>${escapeHtml(String(v))}</strong></div>`).join("");
  document.querySelector("#transitionIssues").innerHTML = (p.issues || []).map((x) => `<p class="transition-note">${escapeHtml(x)}</p>`).join("");
  const positions = [...(p.sells || []), ...(p.holds || [])];
  const emptyPositions = p.account.positions.length ? "已保存持仓，等待行情核对后生成卖出或持有计划。" : "当前没有已记录持仓，无需卖出。实际成交后再更新账户。";
  document.querySelector("#transitionSellHold").innerHTML = positions.length ? positions.map((x) => `<div class="transition-position"><div><span class="transition-action ${x.action.toLowerCase()}">${({ SELL: "卖出", HOLD: "持有", CHECK: "待核对" })[x.action]}</span><strong>${escapeHtml(x.name)} · ${escapeHtml(x.symbol)}</strong></div><p>${escapeHtml(x.reason)}</p><p class="subline">${x.quantity}股 · 入场${escapeHtml(x.entry_date)} · 已持${x.holding_sessions ?? "—"}个交易日 · 到期${escapeHtml(x.deadline || "待确认")}</p><p class="subline">参考收盘 ${transitionMoney(x.close)} · 入场日参考收盘 ${transitionMoney(x.entry_reference)} · ${p.strategy === "return" ? `跟踪触发参考价 ${transitionMoney(x.trailing_price)}` : `止盈参考价 ${transitionMoney(x.take_profit_price)} / 止损参考价 ${transitionMoney(x.stop_loss_price)}`}</p>${x.action === "SELL" ? `<p><b>${escapeHtml(p.trade_date || "日期待确认")}收盘尝试卖出${x.sell_quantity}股</b>；跌停/停牌/容量不足则未成交部分顺延，不因反弹取消。</p>` : ""}</div>`).join("") : `<p class="transition-empty">${emptyPositions}</p>`;
  const buys = p.buys || [];
  const actionable = buys.filter((x) => x.action === "BUY");
  const entryStrategy = p.market_strategy?.mode === "conditional_entry";
  const buyDecision = p.can_open_new ? `当前现金及空槽可支持${actionable.length}项条件买入`
    : entryStrategy ? "等待账户或数据核对"
    : p.market_strategy?.decision || "暂停新买入，等待市场阶段核对。";
  document.querySelector("#transitionBuySummary").innerHTML = `<p class="transition-decision">${escapeHtml(buyDecision)}</p>${entryStrategy ? '<p>按队列依次评估，先跳过已有持仓。当前无空槽或现金不足的股票保留为备选；卖出成交后才能重新核算。</p><p class="subline">数量是按信号收盘估算的参考值，次日收盘须按实际价格、现金和成交额上限重算。未成交时等下一次计划。</p>' : ""}`;
  document.querySelector("#transitionBuys").innerHTML = buys.length ? `<table class="transition-table"><thead><tr><th>顺序 / 操作</th><th>股票</th><th>参考收盘</th><th>距MA20 / 20日波动</th><th>预算 / 估算股数</th><th>条件与原因</th></tr></thead><tbody>${buys.map((x) => `<tr><td>${x.rank} <span class="transition-action ${x.action === "BUY" ? "buy" : "hold"}">${x.action === "BUY" ? "条件买入" : x.action === "AFTER_SELL" ? "卖后再评估" : "备选"}</span></td><td><b>${escapeHtml(x.name)}</b><br>${escapeHtml(x.symbol)}</td><td>${transitionMoney(x.close)}</td><td>${transitionPct(x.distance)} / ${transitionPct(x.vol20)}</td><td>${transitionMoney(x.budget)}元<br>${x.estimated_quantity}股</td><td>${escapeHtml(x.reason)}<br><small>${escapeHtml(x.execution)}</small></td></tr>`).join("")}</tbody></table>` : `<p class="transition-empty">${entryStrategy ? "没有满足冻结规则的备选，等待下一收盘。" : "当前阶段没有可执行的买入备选。"}</p>`;
  renderTransitionHoldings(p.account);
  document.querySelector("#transitionExecutionRules").innerHTML = `<ol>${(p.rules || []).map((x) => `<li>${escapeHtml(x)}</li>`).join("")}</ol><p class="transition-note">每笔买卖需要人工核实并执行。</p>`;
  document.querySelector("#transitionIndices").innerHTML = `<table class="transition-table"><thead><tr><th>指数</th><th>收盘</th><th>MA20</th><th>MA60</th><th>MA250</th></tr></thead><tbody>${(p.market.indices || []).map((r) => `<tr><td>${escapeHtml(r.name)}</td><td>${transitionMoney(r.close)}</td>${[20,60,250].map((n) => `<td>${transitionMoney(r[`ma${n}`])} · ${r[`above${n}`] ? "站上" : "未站上"}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
}

function render() {
  renderPageShell();
  if (state.activePage === "futures") {
    showIndexFuturesPage();
  } else if (state.activePage === "short") {
    renderShortPage();
  } else if (state.activePage === "long") {
    renderCalendar();
    renderDateStatus();
    renderLongOverview();
    renderLongStrategies();
    renderLongStockPool();
  } else if (state.activePage === "chan") {
    renderCalendar();
    renderDateStatus();
    renderChanModelPage();
  } else if (state.activePage === "cb") {
    renderCalendar();
    renderDateStatus();
    renderConvertibleBondPage();
  } else if (state.activePage === "cbAllotment") {
    renderConvertibleBondAllotments();
  } else if (state.activePage === "byd") {
    renderTransitionPage();
  } else if (state.activePage === "similar") {
    renderSimilarPatternsPage();
  } else if (state.activePage === "reviews") {
    renderReviewRecords();
  }
}

function showError(error) {
  document.querySelector("#detailTitle").textContent = error.message;
  setRefreshMessage(error.message);
}

document.querySelector("#searchInput").addEventListener("input", (event) => {
  state.query = event.target.value;
  const rows = filteredStocks();
  if (rows.length && !rows.some((item) => item.symbol === state.selectedSymbol)) {
    state.selectedSymbol = rows[0].symbol;
  }
  renderStockRows();
  renderStockDetail();
  renderHeader();
  renderScoreProbabilityBands();
});

document.querySelectorAll("[data-short-score-sort]").forEach((button) => {
  button.addEventListener("click", () => {
    const key = button.dataset.shortScoreSort;
    if (!SHORT_SCORE_SORT_FIELDS.has(key)) return;
    state.shortSort = {
      key,
      direction: state.shortSort?.key === key && state.shortSort.direction === "desc"
        ? "asc"
        : "desc",
    };
    renderShortScoreSortHeaders();
    renderStockRows();
  });
});

document.querySelectorAll("[data-short-side]").forEach((button) => {
  button.addEventListener("click", async () => {
    const side = button.dataset.shortSide;
    if (!new Set(["all", "left", "right"]).has(side) || side === state.shortSideFilter) return;
    state.shortSideFilter = side;
    invalidateWorkspaceRequest("short");
    state.selectedSymbol = null;
    await loadSelector().catch(showError);
  });
});

document.querySelector("#clearFilters").addEventListener("click", async () => {
  if (selectorFilterReloadTimer !== null) {
    window.clearTimeout(selectorFilterReloadTimer);
    selectorFilterReloadTimer = null;
  }
  state.selectedStrategies.clear();
  state.shortSideFilter = "all";
  invalidateWorkspaceRequest("short");
  state.query = "";
  document.querySelector("#searchInput").value = "";
  await loadSelector().catch(showError);
});

document.querySelector("#signalDateInput").addEventListener("click", () => {
  state.calendarOpen = true;
  renderCalendar();
});

document.querySelector("#calendarToggle").addEventListener("click", (event) => {
  event.stopPropagation();
  state.calendarOpen = !state.calendarOpen;
  renderCalendar();
});

document.querySelector("#prevMonthButton").addEventListener("click", (event) => {
  event.stopPropagation();
  state.calendarMonth = monthOffset(state.calendarMonth || state.signalDate.slice(0, 7), -1);
  renderCalendar();
});

document.querySelector("#nextMonthButton").addEventListener("click", (event) => {
  event.stopPropagation();
  state.calendarMonth = monthOffset(state.calendarMonth || state.signalDate.slice(0, 7), 1);
  renderCalendar();
});

document.addEventListener("click", (event) => {
  const control = document.querySelector("#sharedDateControl");
  if (!state.calendarOpen || control?.contains(event.target)) return;
  state.calendarOpen = false;
  renderCalendar();
});

document.querySelector("#reloadButton").addEventListener("click", async () => {
  const button = document.querySelector("#reloadButton");
  const refreshPage = state.activePage;
  button.disabled = true;
  button.textContent = "刷新中";
  const latestRefreshRunning = state.latestRefreshStatus?.status === "running" || state.latestRefreshStatus?.status === "queued";
  try {
    if (!latestRefreshRunning) {
      setRefreshMessage("正在重算当前日期股票池，并写入快照缓存...");
    }
    await runDirectWorkspaceRefresh(refreshPage, async () => {
      if (refreshPage === "long") {
        await loadLongStockPool({ refresh: true });
      } else if (refreshPage === "chan") {
        await loadChanModelStrategy({ refresh: true });
      } else {
        await loadSelector({ refresh: true });
      }
    });
    if (!latestRefreshRunning) {
      setRefreshMessage("当前日期股票池已重算完成");
    } else {
      setRefreshStatus(state.latestRefreshStatus);
    }
  } catch (error) {
    showError(error);
  } finally {
    button.disabled = false;
    button.textContent = "刷新当前日期";
  }
});

function setRefreshStatus(status) {
  const statusEls = document.querySelectorAll(".refresh-status");
  const stepsEls = document.querySelectorAll(".progress-steps");
  if (!status) {
    state.latestRefreshStatus = null;
    statusEls.forEach((el) => { el.textContent = ""; });
    stepsEls.forEach((el) => { el.innerHTML = ""; });
    localStorage.removeItem(REFRESH_STATUS_STORAGE_KEY);
    return;
  }
  const previousStatus = state.latestRefreshStatus?.status;
  const previousScope = state.latestRefreshStatus?.scope;
  state.latestRefreshStatus = status;
  const time = status.finished_at || status.started_at || "";
  const steps = status.steps || [];
  const total = steps.length;
  const completed = steps.filter((step) => ["success", "skipped"].includes(step.status)).length;
  const progress = total ? (completed / total) * 100 : 0;
  const active = ["running", "queued"].includes(status.status);
  const legacyWorkspace = status.scope === "byd" && !active && steps.some((step) => (step.label || "").includes("BYD"));
  const scopeLabel = legacyWorkspace ? "旧工作区历史任务" : status.scope_label || REFRESH_SCOPE_LABELS[status.scope] || "";
  const statusMessage = formatRefreshStatusMessage(status, scopeLabel);
  localStorage.setItem(REFRESH_STATUS_STORAGE_KEY, JSON.stringify(status));
  const statusHtml = `
    <div class="refresh-status-line">
      <span>${scopeLabel ? `${scopeLabel} · ` : ""}${statusMessage}${time ? ` · ${formatRefreshTime(time)}` : ""}</span>
      ${total ? `<strong>已完成 ${completed} / ${total} 步</strong>` : ""}
    </div>
    ${total ? `
      <div class="refresh-progress-track" role="progressbar" aria-label="刷新步骤" aria-valuemin="0" aria-valuemax="${total}" aria-valuenow="${completed}">
        <div class="refresh-progress-fill ${active ? "active" : ""}" style="width: ${progress}%"></div>
      </div>
    ` : ""}
  `;
  const stepsHtml = steps.map((step) => `
    <span class="progress-step ${step.status || "pending"}">${step.key === "byd_daily_plan" && (step.label || "").includes("BYD") ? "旧工作区计划（历史记录）" : step.label}</span>
  `).join("");
  statusEls.forEach((el) => { el.innerHTML = statusHtml; });
  stepsEls.forEach((el) => { el.innerHTML = stepsHtml; });
  if (
    state.activePage === "similar"
    && (previousStatus !== status.status || previousScope !== status.scope)
  ) {
    renderSimilarPatternsPage();
  }
}

function setRefreshButtonRunning(isRunning) {
  document.querySelectorAll("#refreshAllButton, [data-refresh-scope]").forEach((button) => {
    button.disabled = isRunning;
    button.textContent = isRunning ? "更新中" : (REFRESH_BUTTON_LABELS[button.id] || "更新本页");
  });
}

async function reloadAfterRefresh(status) {
  resetWorkspaceGeneration();
  const scope = status?.scope || "all";
  const shouldReloadShort = scope === "all" || scope === "short";
  const shouldReloadChan = scope === "all" || scope === "chan";
  const shouldReloadLong = scope === "all" || scope === "long";
  const shouldReloadCb = scope === "all" || scope === "cb";
  const shouldReloadAllotment = scope === "all" || scope === "cbAllotment";
  const shouldReloadByd = scope === "all" || scope === "byd";
  const shouldReloadSimilar = scope === "all" || scope === "similar";

  if (shouldReloadShort) {
    setWorkspaceSignalDate("");
    state.selectedSymbol = null;
  }
  const epoch = state.workspaceGenerationEpoch;
  await loadCalendar({ loadPage: false }).catch(showError);
  if (epoch !== state.workspaceGenerationEpoch) return;

  if (state.activePage === "long" && shouldReloadLong) {
    await loadLongStockPool();
  } else if (state.activePage === "chan" && shouldReloadChan) {
    await loadChanModelStrategy();
  } else if (state.activePage === "cb" && shouldReloadCb) {
    await loadConvertibleBondPlan();
  } else if (state.activePage === "cbAllotment" && shouldReloadAllotment) {
    await loadConvertibleBondAllotments();
  } else if (state.activePage === "byd" && shouldReloadByd) {
    await loadTransitionPlan();
  } else if (state.activePage === "similar" && shouldReloadSimilar) {
    await loadSimilarPatterns();
  } else if (state.activePage === "short" && shouldReloadShort) {
    await loadSelector();
  } else {
    loadActivePageData();
  }
}

function startRefreshPolling() {
  if (state.refreshPollId) clearInterval(state.refreshPollId);
  state.refreshPollId = setInterval(() => {
    pollLatestRefresh().catch(showError);
  }, 5000);
}

function stopRefreshPolling() {
  if (state.refreshPollId) clearInterval(state.refreshPollId);
  state.refreshPollId = null;
}

async function pollLatestRefresh() {
  const status = await fetchJson("/selector/refresh-latest/status");
  setRefreshStatus(status);
  if (status.status === "success") {
    stopRefreshPolling();
    await reloadAfterRefresh(status);
    setRefreshButtonRunning(false);
    if (state.similarAutoRefreshPending) {
      state.similarAutoRefreshPending = false;
      scheduleSimilarAnalysisRefresh();
    }
  } else if (status.status === "failed") {
    stopRefreshPolling();
    setRefreshButtonRunning(false);
    showError(new Error(status.error || "刷新任务失败"));
    if (state.similarAutoRefreshPending) {
      state.similarAutoRefreshPending = false;
      scheduleSimilarAnalysisRefresh();
    }
  }
}

async function restoreLatestRefreshStatus() {
  const cached = localStorage.getItem(REFRESH_STATUS_STORAGE_KEY);
  if (cached) {
    try {
      const cachedStatus = JSON.parse(cached);
      setRefreshStatus(cachedStatus);
      if (cachedStatus.status === "running" || cachedStatus.status === "queued") {
        setRefreshButtonRunning(true);
        startRefreshPolling();
      }
    } catch {
      localStorage.removeItem(REFRESH_STATUS_STORAGE_KEY);
    }
  }
  const status = await fetchJson("/selector/refresh-latest/status");
  setRefreshStatus(status);
  if (status.status === "running" || status.status === "queued") {
    setRefreshButtonRunning(true);
    startRefreshPolling();
  } else if (status.status === "success" || status.status === "failed" || status.status === "idle") {
    setRefreshButtonRunning(false);
  }
}

async function startLatestDataRefresh(scope = "all") {
  setRefreshButtonRunning(true);
  try {
    const status = await fetchJson("/selector/refresh-latest", {
      method: "POST",
      body: JSON.stringify({ scope }),
    });
    setRefreshStatus(status);
    startRefreshPolling();
    await pollLatestRefresh();
  } catch (error) {
    setRefreshButtonRunning(false);
    showError(error);
  }
}

document.querySelector("#refreshAllButton")?.addEventListener("click", () => {
  startLatestDataRefresh("all");
});

ensureWorkspaceTabs();

document.querySelectorAll("[data-refresh-scope]").forEach((button) => {
  button.addEventListener("click", () => {
    startLatestDataRefresh(button.dataset.refreshScope || "all");
  });
});

document.querySelectorAll(".page-tab").forEach((button) => {
  button.addEventListener("click", (event) => {
    if (suppressWorkspaceTabClick) {
      event.preventDefault();
      suppressWorkspaceTabClick = false;
      return;
    }
    hideWatchlistContextMenu();
    const nextPage = button.dataset.page || "short";
    const nextHash = pageHash(nextPage);
    if (window.location.hash !== nextHash) {
      window.location.hash = nextHash;
      return;
    }
    setActiveWorkspacePage(nextPage);
    renderPageShell();
    loadActivePageData();
  });
});

document.querySelectorAll(".workspace-tabs").forEach((nav) => {
  nav.addEventListener("dragstart", (event) => {
    const button = event.target.closest(".page-tab");
    if (!button) return;
    workspaceTabDragKey = button.dataset.page || "";
    button.classList.add("dragging");
    nav.classList.add("is-reordering");
    if (event.dataTransfer) {
      event.dataTransfer.effectAllowed = "move";
      event.dataTransfer.setData("text/plain", workspaceTabDragKey);
    }
  });

  nav.addEventListener("dragover", (event) => {
    const target = event.target.closest(".page-tab");
    if (!target || !workspaceTabDragKey || target.dataset.page === workspaceTabDragKey) return;
    event.preventDefault();
    if (event.dataTransfer) event.dataTransfer.dropEffect = "move";
    clearWorkspaceTabDropTargets();
    const placeAfter = event.clientX >= target.getBoundingClientRect().left + target.getBoundingClientRect().width / 2;
    target.classList.add(placeAfter ? "tab-drop-after" : "tab-drop-before");
  });

  nav.addEventListener("dragleave", (event) => {
    if (!nav.contains(event.relatedTarget)) clearWorkspaceTabDropTargets();
  });

  nav.addEventListener("drop", (event) => {
    const target = event.target.closest(".page-tab");
    if (!target || !workspaceTabDragKey) return;
    event.preventDefault();
    const placeAfter = event.clientX >= target.getBoundingClientRect().left + target.getBoundingClientRect().width / 2;
    const moved = reorderWorkspaceTab(workspaceTabDragKey, target.dataset.page || "", placeAfter);
    suppressWorkspaceTabClick = moved;
    if (moved) window.setTimeout(() => { suppressWorkspaceTabClick = false; }, 250);
    clearWorkspaceTabDropTargets();
  });

  nav.addEventListener("dragend", () => {
    document.querySelectorAll(".page-tab.dragging").forEach((button) => button.classList.remove("dragging"));
    document.querySelectorAll(".workspace-tabs.is-reordering").forEach((item) => item.classList.remove("is-reordering"));
    clearWorkspaceTabDropTargets();
    workspaceTabDragKey = "";
  });

  nav.addEventListener("keydown", (event) => {
    if (!event.target.matches(".page-tab")) return;
    if (event.altKey && (event.key === "ArrowLeft" || event.key === "ArrowRight")) {
      event.preventDefault();
      moveWorkspaceTabByOffset(event.target.dataset.page || "", event.key === "ArrowLeft" ? -1 : 1);
      return;
    }
    const tabs = [...nav.querySelectorAll(".page-tab")];
    const currentIndex = tabs.indexOf(event.target);
    let nextIndex = currentIndex;
    if (event.key === "ArrowRight") nextIndex = (currentIndex + 1) % tabs.length;
    if (event.key === "ArrowLeft") nextIndex = (currentIndex - 1 + tabs.length) % tabs.length;
    if (event.key === "Home") nextIndex = 0;
    if (event.key === "End") nextIndex = tabs.length - 1;
    if (nextIndex === currentIndex) return;
    event.preventDefault();
    focusWorkspaceTabAfterRender = true;
    tabs[nextIndex].click();
  });
});

window.addEventListener("hashchange", () => {
  hideWatchlistContextMenu();
  setActiveWorkspacePage(hashPage());
  renderPageShell();
  loadActivePageData();
});

document.querySelector("#chanRefreshButton")?.addEventListener("click", async () => {
  const button = document.querySelector("#chanRefreshButton");
  button.disabled = true;
  button.textContent = "刷新中";
  try {
    await runDirectWorkspaceRefresh("chan", () => loadChanModelStrategy({ refresh: true }));
  } catch (error) {
    showError(error);
  } finally {
    button.disabled = false;
    button.textContent = "刷新计划";
  }
});

document.querySelector("#cbRefreshButton")?.addEventListener("click", async () => {
  const button = document.querySelector("#cbRefreshButton");
  button.disabled = true;
  button.textContent = "刷新中";
  try {
    await runDirectWorkspaceRefresh("cb", () => loadConvertibleBondPlan({ refresh: true }));
  } catch (error) {
    showError(error);
  } finally {
    button.disabled = false;
    button.textContent = "刷新计划";
  }
});

document.querySelectorAll(".long-variant-button").forEach((button) => {
  button.addEventListener("click", () => {
    state.longVariant = button.dataset.longVariant || "tea";
    if (state.longVariant === "value_kdj" && !state.userSelectedSignalDate && state.calendar?.latest_long_signal_date) {
      setWorkspaceSignalDate(state.calendar.latest_long_signal_date);
    }
    invalidateWorkspaceRequest("long");
    state.longPayload = null;
    renderDateStatus();
    renderCalendar();
    renderLongOverview();
    renderLongStrategies();
    renderLongStockPool();
    loadLongStockPool().catch(showError);
  });
});

document.querySelectorAll("[data-long-sort]").forEach((button) => {
  button.addEventListener("click", () => toggleLongSort(button.dataset.longSort));
});

document.querySelector("#longPoolRefresh").addEventListener("click", async () => {
  const button = document.querySelector("#longPoolRefresh");
  button.disabled = true;
  button.textContent = "刷新中";
  try {
    await runDirectWorkspaceRefresh("long", () => loadLongStockPool({ refresh: true }));
  } catch (error) {
    showError(error);
  } finally {
    button.disabled = false;
    button.textContent = "刷新当前子策略";
  }
});

document.querySelector("#transitionStrategy")?.addEventListener("change", (event) => {
  if (state.transitionDrafts[state.transitionStrategy]) rememberTransitionDraft();
  state.transitionStrategy = event.target.value;
  invalidateWorkspaceRequest("byd"); state.bydPayload = null;
  loadTransitionPlan().catch(showError);
});
document.querySelector("#transitionReload")?.addEventListener("click", () => runDirectWorkspaceRefresh("byd", loadTransitionPlan).catch(showError));
document.querySelector("#transitionCash")?.addEventListener("input", rememberTransitionDraft);
document.querySelector("#transitionHoldingInputs")?.addEventListener("input", rememberTransitionDraft);
document.querySelector("#transitionHoldingInputs")?.addEventListener("click", (event) => {
  const b = event.target.closest("[data-transition-remove]"); if (!b) return;
  const d = transitionDraftFromForm(); d.positions.splice(Number(b.dataset.transitionRemove), 1); state.transitionDrafts[state.transitionStrategy] = d; renderTransitionHoldings(state.bydPayload.account);
});
document.querySelector("#transitionAddHolding")?.addEventListener("click", () => {
  const d = transitionDraftFromForm(); if (!d) return;
  d.positions.push({ symbol: "", entry_date: "", quantity: "", cost: "" }); state.transitionDrafts[state.transitionStrategy] = d; renderTransitionHoldings(state.bydPayload.account);
});
document.querySelector("#transitionRestoreAccount")?.addEventListener("click", () => { delete state.transitionDrafts[state.transitionStrategy]; loadTransitionPlan().catch(showError); });
document.querySelector("#transitionAccountForm")?.addEventListener("submit", async (event) => {
  event.preventDefault(); const draft = transitionDraftFromForm(); if (!draft) return;
  const policy = state.transitionStrategy; const button = document.querySelector("#transitionSaveAccount"); button.disabled = true;
  try {
    await fetchJson(`/transition/account/${policy}`, { method: "PUT", body: JSON.stringify(draft) });
    delete state.transitionDrafts[policy];
    if (state.transitionStrategy === policy) await loadTransitionPlan();
  } catch (error) { document.querySelector("#transitionAccountStatus").textContent = error.message || "保存失败，持仓未改变"; }
  finally { button.disabled = false; }
});

let watchlistContextTarget = null;
let watchlistToastTimer = null;
let similarWatchDragSymbol = "";
let suppressSimilarWatchRowClick = false;
let watchlistAlertDraft = null;
let watchlistAlertRuleSequence = 0;

function hideWatchlistContextMenu() {
  const menu = document.querySelector("#watchlistContextMenu");
  if (menu) menu.hidden = true;
  watchlistContextTarget = null;
}

function showWatchlistToast(message, tone = "success") {
  const toast = document.querySelector("#watchlistToast");
  if (!toast) return;
  toast.textContent = message;
  toast.classList.toggle("error", tone === "error");
  toast.classList.add("show");
  window.clearTimeout(watchlistToastTimer);
  watchlistToastTimer = window.setTimeout(() => toast.classList.remove("show"), 2400);
}

function openWatchlistContextMenu(target, clientX, clientY) {
  const menu = document.querySelector("#watchlistContextMenu");
  if (!menu || !target?.dataset.watchlistSymbol) return;
  watchlistContextTarget = {
    symbol: target.dataset.watchlistSymbol,
    name: target.dataset.watchlistName || target.dataset.watchlistSymbol,
    note: target.dataset.watchlistNote || "",
    inWatchlist: Boolean(target.closest("#similarWatchlist")),
    pinned: target.dataset.watchlistPinned === "true",
    review: captureReviewRecord(target.dataset.watchlistSymbol, target.dataset.watchlistName, target.dataset.watchlistNote),
  };
  const addButton = menu.querySelector("[data-watchlist-context-add]");
  const pinButton = menu.querySelector("[data-watchlist-context-pin]");
  const alertButton = menu.querySelector("[data-watchlist-context-alert]");
  const deleteButton = menu.querySelector("[data-watchlist-context-delete]");
  if (addButton) addButton.hidden = watchlistContextTarget.inWatchlist;
  if (pinButton) {
    pinButton.hidden = !watchlistContextTarget.inWatchlist;
    pinButton.textContent = watchlistContextTarget.pinned ? "取消置顶" : "置顶";
  }
  if (alertButton) alertButton.hidden = !watchlistContextTarget.inWatchlist;
  if (deleteButton) deleteButton.hidden = !watchlistContextTarget.inWatchlist;
  menu.hidden = false;
  const width = menu.offsetWidth || 150;
  const height = menu.offsetHeight || 44;
  menu.style.left = `${Math.max(8, Math.min(clientX, window.innerWidth - width - 8))}px`;
  menu.style.top = `${Math.max(8, Math.min(clientY, window.innerHeight - height - 8))}px`;
  menu.querySelector("button:not([hidden])")?.focus();
}

document.addEventListener("contextmenu", (event) => {
  const target = event.target.closest("[data-watchlist-symbol]");
  const canAdd = ["short", "chan", "long", "cbAllotment"].includes(state.activePage);
  const canManage = state.activePage === "similar" && Boolean(target?.closest("#similarWatchlist"));
  if (!target || (!canAdd && !canManage)) return;
  event.preventDefault();
  openWatchlistContextMenu(target, event.clientX, event.clientY);
});

document.addEventListener("keydown", (event) => {
  const target = event.target.closest?.("[data-watchlist-symbol]");
  if (target && (event.key === "ContextMenu" || (event.shiftKey && event.key === "F10"))) {
    event.preventDefault();
    const rect = target.getBoundingClientRect();
    openWatchlistContextMenu(target, rect.left + 24, rect.top + 24);
    return;
  }
  if (event.key === "Escape") hideWatchlistContextMenu();
});

document.querySelector("[data-watchlist-context-add]")?.addEventListener("click", async () => {
  const target = watchlistContextTarget;
  if (!target) return;
  const button = document.querySelector("[data-watchlist-context-add]");
  button.disabled = true;
  try {
    await addSimilarWatchSymbol(target.symbol, { note: target.note });
    showWatchlistToast(`${target.name} 已加入自选池${target.note ? "并记录来源" : ""}，评分与分析正在后台更新`);
  } catch (error) {
    showWatchlistToast(error.message || "加入自选池失败", "error");
  } finally {
    button.disabled = false;
    hideWatchlistContextMenu();
  }
});

document.querySelector("[data-watchlist-context-pin]")?.addEventListener("click", async () => {
  const target = watchlistContextTarget;
  if (!target?.inWatchlist) return;
  const button = document.querySelector("[data-watchlist-context-pin]");
  button.disabled = true;
  try {
    await setSimilarWatchPinned(target.symbol, !target.pinned);
    showWatchlistToast(`${target.name} 已${target.pinned ? "取消置顶" : "置顶"}`);
  } catch (error) {
    showWatchlistToast(error.message || "置顶状态保存失败", "error");
  } finally {
    button.disabled = false;
    hideWatchlistContextMenu();
  }
});

document.querySelector("[data-watchlist-context-delete]")?.addEventListener("click", async () => {
  const target = watchlistContextTarget;
  if (!target?.inWatchlist) return;
  const button = document.querySelector("[data-watchlist-context-delete]");
  button.disabled = true;
  button.textContent = "删除中";
  try {
    await removeSimilarWatchSymbol(target.symbol);
  } catch (error) {
    showWatchlistToast(error.message || "删除自选失败", "error");
  } finally {
    button.disabled = false;
    button.textContent = "删除自选";
    hideWatchlistContextMenu();
  }
});

function nextWatchlistAlertId(kind) {
  watchlistAlertRuleSequence += 1;
  return `${kind}-${Date.now().toString(36)}-${watchlistAlertRuleSequence}`;
}

function watchlistAlertOperatorOptions(selected) {
  return `
    <option value="gt" ${selected === "gt" ? "selected" : ""}>大于 ＞</option>
    <option value="eq" ${selected === "eq" ? "selected" : ""}>等于 ＝</option>
    <option value="lt" ${selected === "lt" ? "selected" : ""}>小于 ＜</option>
  `;
}

function watchlistAlertConjunctionOptions(selected) {
  return `
    <option value="and" ${selected === "and" ? "selected" : ""}>AND · 并且</option>
    <option value="or" ${selected === "or" ? "selected" : ""}>OR · 或者</option>
  `;
}

function watchlistAlertIndicatorOptions(selected) {
  return Object.entries(WATCHLIST_ALERT_INDICATORS).map(([key, definition]) => `
    <option value="${key}" ${selected === key ? "selected" : ""}>${definition.label}</option>
  `).join("");
}

function formatWatchlistAlertCurrent(value, kind, indicator = "") {
  const numeric = watchlistAlertNumber(value);
  if (!Number.isFinite(numeric)) return "当前值：等待分析数据";
  if (kind === "price") return `当前值：${fmtPrice(numeric)}`;
  const definition = WATCHLIST_ALERT_INDICATORS[indicator] || {};
  const digits = indicator === "vol_ratio20" ? 2 : 1;
  return `当前值：${numeric.toFixed(digits)}${definition.unit || ""}`;
}

function watchlistAlertConditionPresentation(condition, alertEnabled) {
  if (!condition.available) return { tone: "pending", label: "等待数据" };
  if (alertEnabled && condition.matched) return { tone: "hit", label: "命中" };
  if (condition.triggered) return { tone: "true", label: "条件成立" };
  return { tone: "miss", label: "未命中" };
}

function syncWatchlistAlertDraftFromForm() {
  if (!watchlistAlertDraft) return;
  watchlistAlertDraft.enabled = Boolean(document.querySelector("#watchlistAlertEnabled")?.checked);
  watchlistAlertDraft.reminders = [...document.querySelectorAll("[data-watchlist-alert-reminder]")].map((card) => ({
    id: card.dataset.alertReminderId,
    note: card.querySelector("[data-alert-reminder-note]")?.value ?? "",
    conditions: [...card.querySelectorAll("[data-watchlist-alert-condition]")].map((row, index) => ({
      id: row.dataset.alertConditionId,
      conjunction: index === 0
        ? "and"
        : (row.querySelector("[data-alert-condition-conjunction]")?.value === "or" ? "or" : "and"),
      kind: row.querySelector("[data-alert-condition-kind]")?.value === "indicator" ? "indicator" : "price",
      indicator: row.querySelector("[data-alert-condition-indicator]")?.value || "ret_20d",
      operator: row.querySelector("[data-alert-condition-operator]")?.value || "gt",
      value: row.querySelector("[data-alert-condition-value]")?.value ?? "",
    })),
  }));
}

function defaultWatchlistAlertCondition() {
  return {
    id: nextWatchlistAlertId("condition"),
    conjunction: "and",
    kind: "price",
    indicator: "ret_20d",
    operator: "gt",
    value: "",
  };
}

function renderWatchlistAlertCondition(condition, index, alertEnabled) {
  const currentLabel = formatWatchlistAlertCurrent(
    condition.currentValue,
    condition.kind,
    condition.indicator,
  );
  const presentation = watchlistAlertConditionPresentation(condition, alertEnabled);
  return `
    <div
      class="watchlist-alert-condition is-${presentation.tone}"
      data-watchlist-alert-condition
      data-alert-condition-id="${escapeHtml(condition.id)}"
      data-alert-condition-status="${presentation.tone}"
    >
      <div class="watchlist-alert-condition-lead">
        <div class="watchlist-alert-line-status is-${presentation.tone}">
          <span>第 ${index + 1} 行</span>
          <strong>${presentation.label}</strong>
        </div>
        ${index === 0 ? `
          <div class="watchlist-alert-join-first">当</div>
        ` : `
          <label class="watchlist-alert-join">
            <span>关系</span>
            <select data-alert-condition-conjunction>${watchlistAlertConjunctionOptions(condition.conjunction)}</select>
          </label>
        `}
      </div>
      <label class="watchlist-alert-condition-type">
        <span>类型</span>
        <select data-alert-condition-kind>
          <option value="price" ${condition.kind === "price" ? "selected" : ""}>价格</option>
          <option value="indicator" ${condition.kind === "indicator" ? "selected" : ""}>指标</option>
        </select>
        <small>${currentLabel}</small>
      </label>
      <label class="watchlist-alert-indicator-select" ${condition.kind === "indicator" ? "" : "hidden"}>
        <span>指标</span>
        <select data-alert-condition-indicator>${watchlistAlertIndicatorOptions(condition.indicator)}</select>
      </label>
      <label>
        <span>比较</span>
        <select data-alert-condition-operator>${watchlistAlertOperatorOptions(condition.operator)}</select>
      </label>
      <label>
        <span>数值</span>
        <input
          data-alert-condition-value
          type="number"
          ${condition.kind === "price" ? 'min="0.001"' : ""}
          step="0.001"
          required
          value="${escapeHtml(condition.value)}"
          placeholder="请输入数值"
        />
      </label>
      <div class="watchlist-alert-condition-actions">
        <button type="button" data-alert-condition-add aria-label="在下方新增条件">＋</button>
        <button type="button" data-alert-condition-remove aria-label="删除当前条件">−</button>
      </div>
    </div>
  `;
}

function renderWatchlistAlertDraft() {
  if (!watchlistAlertDraft) return;
  const item = similarWatchItem(watchlistAlertDraft.symbol);
  const result = similarResultForSymbol(watchlistAlertDraft.symbol);
  const reminders = document.querySelector("#watchlistAlertReminders");
  const enabled = document.querySelector("#watchlistAlertEnabled");
  if (!reminders || !enabled) return;
  enabled.checked = watchlistAlertDraft.enabled;
  const evaluatedReminders = watchlistAlertDraft.reminders.map((reminder, reminderIndex) => ({
    ...evaluateWatchlistReminder(item, result, reminder),
    reminderIndex,
  }));
  reminders.innerHTML = evaluatedReminders.map((reminder, reminderIndex) => {
    return `
    <section class="watchlist-alert-reminder" data-watchlist-alert-reminder data-alert-reminder-id="${escapeHtml(reminder.id)}">
      <div class="watchlist-alert-reminder-head">
        <div>
          <h4>提醒 ${reminderIndex + 1}</h4>
          <span class="watchlist-alert-condition-count">${reminder.conditions.length} 条条件</span>
        </div>
        <button type="button" data-alert-reminder-remove>删除提醒</button>
      </div>
      <label class="watchlist-alert-reminder-note">
        <span>提醒备注</span>
        <input
          type="text"
          maxlength="1000"
          data-alert-reminder-note
          value="${escapeHtml(reminder.note)}"
          placeholder="例如：突破前高后关注量能"
        />
      </label>
      <div class="watchlist-alert-conditions">
        ${reminder.conditions.map((condition, index) => renderWatchlistAlertCondition(condition, index, watchlistAlertDraft.enabled)).join("")}
      </div>
    </section>
  `;
  }).join("") || `
    <div class="watchlist-alert-empty">
      <strong>还没有提醒</strong>
      <span>点击“添加提醒”创建提醒 1，并设置价格或指标条件。</span>
    </div>
  `;
}

function openWatchlistAlertDialog(symbol) {
  const item = similarWatchItem(symbol);
  const dialog = document.querySelector("#watchlistAlertDialog");
  if (!item || !dialog) return;
  const alerts = watchlistAlertConfig(item);
  const alertState = evaluateWatchlistAlert(item);
  watchlistAlertDraft = {
    symbol,
    name: item.name || symbol,
    enabled: alertState.configured ? alerts.enabled : true,
    reminders: alerts.reminders.map((reminder) => ({
      ...reminder,
      conditions: reminder.conditions.map((condition) => ({ ...condition })),
    })),
  };
  document.querySelector("#watchlistAlertTitle").textContent = `${watchlistAlertDraft.name} · 提醒设置`;
  document.querySelector("#watchlistAlertMeta").textContent = `${symbol} · 命中条件行会用橙色高亮，可直接核对或修改`;
  renderWatchlistAlertDraft();
  dialog.showModal();
  const focusSelector = watchlistAlertDraft.reminders.length
    ? "[data-alert-reminder-note]"
    : "[data-watchlist-alert-add-reminder]";
  window.setTimeout(() => document.querySelector(focusSelector)?.focus(), 0);
}

function closeWatchlistAlertDialog() {
  const dialog = document.querySelector("#watchlistAlertDialog");
  if (dialog?.open) dialog.close();
  watchlistAlertDraft = null;
}

document.querySelector("[data-watchlist-context-alert]")?.addEventListener("click", () => {
  const target = watchlistContextTarget;
  if (!target?.inWatchlist) return;
  hideWatchlistContextMenu();
  openWatchlistAlertDialog(target.symbol);
});

document.querySelector("[data-watchlist-alert-add-reminder]")?.addEventListener("click", () => {
  if (!watchlistAlertDraft) return;
  syncWatchlistAlertDraftFromForm();
  if (watchlistAlertDraft.reminders.length >= 20) {
    showWatchlistToast("每只股票最多设置 20 个提醒", "error");
    return;
  }
  const reminder = {
    id: nextWatchlistAlertId("reminder"),
    note: "",
    conditions: [defaultWatchlistAlertCondition()],
  };
  watchlistAlertDraft.reminders.push(reminder);
  renderWatchlistAlertDraft();
  window.setTimeout(() => {
    document.querySelector(`[data-alert-reminder-id="${reminder.id}"] [data-alert-reminder-note]`)?.focus();
  }, 0);
});

document.querySelector("#watchlistAlertDialog")?.addEventListener("click", (event) => {
  if (!watchlistAlertDraft) {
    if (event.target === event.currentTarget) closeWatchlistAlertDialog();
    return;
  }
  const reminderCard = event.target.closest("[data-watchlist-alert-reminder]");
  const reminderId = reminderCard?.dataset.alertReminderId;
  if (event.target.closest("[data-alert-reminder-remove]") && reminderId) {
    syncWatchlistAlertDraftFromForm();
    watchlistAlertDraft.reminders = watchlistAlertDraft.reminders.filter((reminder) => reminder.id !== reminderId);
    renderWatchlistAlertDraft();
    return;
  }
  const conditionRow = event.target.closest("[data-watchlist-alert-condition]");
  const conditionId = conditionRow?.dataset.alertConditionId;
  if (event.target.closest("[data-alert-condition-add]") && reminderId && conditionId) {
    syncWatchlistAlertDraftFromForm();
    const reminder = watchlistAlertDraft.reminders.find((item) => item.id === reminderId);
    if (!reminder) return;
    if (reminder.conditions.length >= 20) {
      showWatchlistToast("每个提醒最多设置 20 条条件", "error");
      return;
    }
    const index = reminder.conditions.findIndex((condition) => condition.id === conditionId);
    const condition = defaultWatchlistAlertCondition();
    reminder.conditions.splice(index + 1, 0, condition);
    renderWatchlistAlertDraft();
    window.setTimeout(() => {
      document.querySelector(`[data-alert-condition-id="${condition.id}"] [data-alert-condition-conjunction]`)?.focus();
    }, 0);
    return;
  }
  if (event.target.closest("[data-alert-condition-remove]") && reminderId && conditionId) {
    syncWatchlistAlertDraftFromForm();
    const reminder = watchlistAlertDraft.reminders.find((item) => item.id === reminderId);
    if (!reminder) return;
    if (reminder.conditions.length === 1) {
      showWatchlistToast("每个提醒至少保留一条条件", "error");
      return;
    }
    reminder.conditions = reminder.conditions.filter((condition) => condition.id !== conditionId);
    renderWatchlistAlertDraft();
    return;
  }
  if (event.target === event.currentTarget) closeWatchlistAlertDialog();
});

document.querySelector("#watchlistAlertReminders")?.addEventListener("change", (event) => {
  if (!event.target.matches([
    "[data-alert-condition-kind]",
    "[data-alert-condition-indicator]",
    "[data-alert-condition-conjunction]",
    "[data-alert-condition-operator]",
    "[data-alert-condition-value]",
  ].join(", "))) return;
  syncWatchlistAlertDraftFromForm();
  renderWatchlistAlertDraft();
});

document.querySelector("#watchlistAlertEnabled")?.addEventListener("change", () => {
  syncWatchlistAlertDraftFromForm();
  renderWatchlistAlertDraft();
});

document.querySelector("#watchlistAlertClose")?.addEventListener("click", closeWatchlistAlertDialog);
document.querySelector("#watchlistAlertCancel")?.addEventListener("click", closeWatchlistAlertDialog);
document.querySelector("#watchlistAlertDialog")?.addEventListener("cancel", () => {
  watchlistAlertDraft = null;
});

document.querySelector("#watchlistAlertForm")?.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!watchlistAlertDraft) return;
  syncWatchlistAlertDraftFromForm();
  const reminders = watchlistAlertDraft.reminders.map((reminder) => ({
    ...reminder,
    note: reminder.note.trim(),
    conditions: reminder.conditions.map((condition, index) => ({
      ...condition,
      conjunction: index === 0 ? "and" : condition.conjunction,
      value: Number(condition.value),
      ...(condition.kind === "price" ? { indicator: undefined } : {}),
    })),
  }));
  const invalidCondition = reminders.flatMap((reminder) => reminder.conditions).find((condition) => (
    !Number.isFinite(condition.value) || (condition.kind === "price" && condition.value <= 0)
  ));
  if (invalidCondition) {
    showWatchlistToast("请填写有效的提醒阈值", "error");
    return;
  }
  const symbol = watchlistAlertDraft.symbol;
  const count = reminders.length;
  const conditionCount = reminders.reduce((total, reminder) => total + reminder.conditions.length, 0);
  const button = document.querySelector("#watchlistAlertSave");
  button.disabled = true;
  button.textContent = "保存中";
  try {
    await saveSimilarWatchAlerts(symbol, {
      enabled: watchlistAlertDraft.enabled && count > 0,
      reminders,
    });
    closeWatchlistAlertDialog();
    showWatchlistToast(count ? `已保存 ${count} 个提醒、${conditionCount} 条条件` : "提醒设置已清空");
  } catch (error) {
    showWatchlistToast(error.message || "提醒保存失败", "error");
  } finally {
    button.disabled = false;
    button.textContent = "保存提醒";
  }
});

document.addEventListener("click", (event) => {
  if (!event.target.closest("#watchlistContextMenu")) hideWatchlistContextMenu();
});
window.addEventListener("resize", hideWatchlistContextMenu);
window.addEventListener("scroll", hideWatchlistContextMenu, true);

document.querySelector("#similarAddForm")?.addEventListener("submit", async (event) => {
  event.preventDefault();
  const input = document.querySelector("#similarSymbolInput");
  const symbol = input?.value?.trim();
  if (!symbol) return;
  const button = event.submitter;
  if (button) button.disabled = true;
  try {
    await addSimilarWatchSymbol(symbol);
    if (input) input.value = "";
    showWatchlistToast(`${symbol} 已加入自选池，评分与分析正在后台更新`);
  } catch (error) {
    showError(error);
  } finally {
    if (button) button.disabled = false;
  }
});

function openSimilarNoteDialog(symbol) {
  const item = (state.similarPayload?.watchlist || []).find((row) => row.symbol === symbol);
  const dialog = document.querySelector("#similarNoteDialog");
  const form = document.querySelector("#similarNoteForm");
  const textarea = document.querySelector("#similarNoteInput");
  if (!item || !dialog || !form || !textarea) return;
  form.dataset.similarNoteSymbol = symbol;
  document.querySelector("#similarNoteTitle").textContent = `${item.name || symbol} · 笔记与操作计划`;
  document.querySelector("#similarNoteMeta").textContent = item.note_updated_at
    ? `${symbol} · 上次保存 ${item.note_updated_at}`
    : `${symbol} · 尚未保存笔记`;
  textarea.value = item.note || "";
  dialog.showModal();
  window.setTimeout(() => textarea.focus(), 0);
}

function closeSimilarNoteDialog() {
  const dialog = document.querySelector("#similarNoteDialog");
  if (dialog?.open) dialog.close();
  const form = document.querySelector("#similarNoteForm");
  if (form) delete form.dataset.similarNoteSymbol;
}

document.querySelector("#similarTriggeredAlertsOnly")?.addEventListener("change", (event) => {
  state.similarTriggeredAlertsOnly = event.currentTarget.checked;
  renderSimilarPatternsPage();
});

document.querySelector("#similarNoteCancel")?.addEventListener("click", closeSimilarNoteDialog);
document.querySelector("#similarNoteCancelBottom")?.addEventListener("click", closeSimilarNoteDialog);
document.querySelector("#similarNoteDialog")?.addEventListener("click", (event) => {
  if (event.target === event.currentTarget) closeSimilarNoteDialog();
});
document.querySelector("#similarNoteForm")?.addEventListener("submit", async (event) => {
  event.preventDefault();
  const symbol = event.currentTarget.dataset.similarNoteSymbol;
  if (!symbol) return;
  const button = document.querySelector("#similarNoteSave");
  const content = document.querySelector("#similarNoteInput")?.value || "";
  button.disabled = true;
  button.textContent = "保存中";
  try {
    await saveSimilarWatchNote(symbol, content);
    closeSimilarNoteDialog();
    showWatchlistToast(content.trim() ? "笔记已保存" : "笔记已清空");
  } catch (error) {
    showWatchlistToast(error.message || "笔记保存失败", "error");
  } finally {
    button.disabled = false;
    button.textContent = "保存笔记";
  }
});

document.querySelector("#similarPage")?.addEventListener("click", (event) => {
  if (event.target.closest("[data-similar-xueqiu]")) return;
  const alertBell = event.target.closest("[data-watchlist-alert-bell]");
  if (alertBell) {
    openWatchlistAlertDialog(alertBell.dataset.watchlistAlertBell);
    return;
  }
  const retryButton = event.target.closest("[data-similar-retry]");
  if (retryButton) {
    loadSimilarPatterns().catch(showError);
    return;
  }
  const removeButton = event.target.closest("[data-similar-remove]");
  if (removeButton) {
    removeSimilarWatchSymbol(removeButton.dataset.similarRemove).catch(showError);
    return;
  }
  const noteButton = event.target.closest("[data-similar-note]");
  if (noteButton) {
    openSimilarNoteDialog(noteButton.dataset.similarNote);
    return;
  }
  const card = event.target.closest("[data-similar-symbol]");
  if (!card) return;
  if (suppressSimilarWatchRowClick) {
    suppressSimilarWatchRowClick = false;
    return;
  }
  state.similarSelectedSymbol = card.dataset.similarSymbol;
  renderSimilarPatternsPage();
});

function clearSimilarWatchDropTargets() {
  document.querySelectorAll(".similar-watch-row.watch-drop-before, .similar-watch-row.watch-drop-after").forEach((row) => {
    row.classList.remove("watch-drop-before", "watch-drop-after");
  });
}

function reorderSimilarWatchRows(sourceSymbol, targetSymbol, placeAfter = false) {
  if (state.similarOrderSaving) {
    showWatchlistToast("自选池顺序正在保存，请稍候");
    return false;
  }
  const watch = state.similarPayload?.watchlist || [];
  const source = watch.find((item) => item.symbol === sourceSymbol);
  const target = watch.find((item) => item.symbol === targetSymbol);
  if (!source || !target || sourceSymbol === targetSymbol) return false;
  if (Boolean(source.pinned) !== Boolean(target.pinned)) {
    showWatchlistToast("置顶股票和普通股票请在各自区域内排序", "error");
    return false;
  }
  const order = watch.map((item) => item.symbol).filter((symbol) => symbol !== sourceSymbol);
  const targetIndex = order.indexOf(targetSymbol);
  order.splice(targetIndex + (placeAfter ? 1 : 0), 0, sourceSymbol);
  suppressSimilarWatchRowClick = true;
  state.similarOrderSaving = true;
  saveSimilarWatchOrder(order)
    .then(() => showWatchlistToast("自选池顺序已保存"))
    .catch((error) => showWatchlistToast(error.message || "自选池排序保存失败", "error"))
    .finally(() => {
      state.similarOrderSaving = false;
    });
  window.setTimeout(() => { suppressSimilarWatchRowClick = false; }, 300);
  return true;
}

document.querySelector("#similarWatchlist")?.addEventListener("dragstart", (event) => {
  const row = event.target.closest(".similar-watch-row");
  if (!row) return;
  similarWatchDragSymbol = row.dataset.similarSymbol || "";
  row.classList.add("dragging");
  if (event.dataTransfer) {
    event.dataTransfer.effectAllowed = "move";
    event.dataTransfer.setData("text/plain", similarWatchDragSymbol);
  }
});

document.querySelector("#similarWatchlist")?.addEventListener("dragover", (event) => {
  const row = event.target.closest(".similar-watch-row");
  if (!row || !similarWatchDragSymbol || row.dataset.similarSymbol === similarWatchDragSymbol) return;
  event.preventDefault();
  if (event.dataTransfer) event.dataTransfer.dropEffect = "move";
  clearSimilarWatchDropTargets();
  const placeAfter = event.clientY >= row.getBoundingClientRect().top + row.getBoundingClientRect().height / 2;
  row.classList.add(placeAfter ? "watch-drop-after" : "watch-drop-before");
});

document.querySelector("#similarWatchlist")?.addEventListener("drop", (event) => {
  const row = event.target.closest(".similar-watch-row");
  if (!row || !similarWatchDragSymbol) return;
  event.preventDefault();
  const placeAfter = event.clientY >= row.getBoundingClientRect().top + row.getBoundingClientRect().height / 2;
  reorderSimilarWatchRows(similarWatchDragSymbol, row.dataset.similarSymbol || "", placeAfter);
  clearSimilarWatchDropTargets();
});

document.querySelector("#similarWatchlist")?.addEventListener("dragend", () => {
  document.querySelectorAll(".similar-watch-row.dragging").forEach((row) => row.classList.remove("dragging"));
  clearSimilarWatchDropTargets();
  similarWatchDragSymbol = "";
});

document.querySelector("#similarWatchlist")?.addEventListener("keydown", (event) => {
  const row = event.target.closest(".similar-watch-row");
  if (!row || !event.altKey || !["ArrowUp", "ArrowDown"].includes(event.key)) return;
  const rows = [...document.querySelectorAll("#similarWatchlist .similar-watch-row")];
  const currentIndex = rows.indexOf(row);
  const nextIndex = currentIndex + (event.key === "ArrowUp" ? -1 : 1);
  const target = rows[nextIndex];
  if (!target) return;
  event.preventDefault();
  const moved = reorderSimilarWatchRows(
    row.dataset.similarSymbol || "",
    target.dataset.similarSymbol || "",
    event.key === "ArrowDown",
  );
  if (moved) window.setTimeout(() => document.querySelector(`#similarWatchlist [data-similar-symbol="${row.dataset.similarSymbol}"]`)?.focus(), 0);
});

document.querySelector("#similarPage")?.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" && event.key !== " ") return;
  const row = event.target.closest("[data-similar-symbol]");
  if (!row || event.target.closest("button, input, a")) return;
  event.preventDefault();
  state.similarSelectedSymbol = row.dataset.similarSymbol;
  renderSimilarPatternsPage();
});

document.querySelector("#similarPage")?.addEventListener("mouseover", (event) => {
  const row = event.target.closest("[data-similar-symbol]");
  if (!row || row.contains(event.relatedTarget)) return;
  showSimilarNoteTooltip(row, event.clientX, event.clientY);
});

document.querySelector("#similarPage")?.addEventListener("mousemove", (event) => {
  if (!event.target.closest("[data-similar-symbol]")) return;
  positionSimilarNoteTooltip(event.clientX, event.clientY);
});

document.querySelector("#similarPage")?.addEventListener("mouseout", (event) => {
  const row = event.target.closest("[data-similar-symbol]");
  if (!row || row.contains(event.relatedTarget)) return;
  hideSimilarNoteTooltip(row);
});

document.querySelector("#similarPage")?.addEventListener("focusin", (event) => {
  const row = event.target.closest("[data-similar-symbol]");
  if (!row) return;
  const rect = row.getBoundingClientRect();
  showSimilarNoteTooltip(row, rect.left + Math.min(rect.width / 2, 280), rect.top + 24);
});

document.querySelector("#similarPage")?.addEventListener("focusout", (event) => {
  const row = event.target.closest("[data-similar-symbol]");
  if (!row || row.contains(event.relatedTarget)) return;
  hideSimilarNoteTooltip(row);
});

document.querySelector("#chanPage")?.addEventListener("click", (event) => {
  if (event.target.closest("[data-chan-xueqiu]")) return;
  const row = event.target.closest("[data-chan-symbol]");
  if (!row) return;
  state.chanSelectedSymbol = row.dataset.chanSymbol;
  renderChanModelPage();
});

document.querySelector("#plansPage")?.addEventListener("click", async (event) => {
  if (event.target.closest("[data-operation-plan-edit], [data-operation-plan-delete]")
      && document.querySelector("#operationPlanSave").disabled) return;
  const checklistToggle = event.target.closest("[data-operation-plan-checklist-toggle]");
  if (checklistToggle) {
    const item = state.operationPlans.find(
      (plan) => plan.id === checklistToggle.dataset.operationPlanChecklistToggle,
    );
    const checklistItemId = checklistToggle.dataset.operationPlanChecklistItemId;
    const checklistItem = item?.checklist?.find((entry) => entry.id === checklistItemId);
    if (!item || !checklistItem) return;
    const previousCompleted = Boolean(checklistItem.completed);
    const checklist = item.checklist.map((entry) => (
      entry.id === checklistItemId
        ? { ...entry, completed: checklistToggle.checked }
        : entry
    ));
    checklistToggle.disabled = true;
    try {
      const payload = await fetchJson(`/operation-plans/${encodeURIComponent(item.id)}`, {
        method: "PUT",
        body: JSON.stringify(operationPlanRequestPayload(item, { checklist })),
      });
      state.operationPlans = payload.plans || [];
      renderOperationPlans();
    } catch (error) {
      checklistToggle.checked = previousCompleted;
      checklistToggle.disabled = false;
      showError(error);
    }
    return;
  }
  const filterButton = event.target.closest("[data-plan-filter]");
  if (filterButton) {
    state.operationPlanFilter = filterButton.dataset.planFilter || "active";
    renderOperationPlans();
    return;
  }
  const editButton = event.target.closest("[data-operation-plan-edit]");
  if (editButton) {
    editOperationPlan(editButton.dataset.operationPlanEdit);
    return;
  }
  const completeButton = event.target.closest("[data-operation-plan-complete]");
  if (completeButton) {
    const item = state.operationPlans.find((plan) => plan.id === completeButton.dataset.operationPlanComplete);
    if (!item) return;
    completeButton.disabled = true;
    try {
      const payload = await fetchJson(`/operation-plans/${encodeURIComponent(item.id)}`, {
        method: "PUT",
        body: JSON.stringify(operationPlanRequestPayload(item, { status: "done" })),
      });
      state.operationPlans = payload.plans || [];
      renderOperationPlans();
    } catch (error) {
      showError(error);
      completeButton.disabled = false;
    }
    return;
  }
  const deleteButton = event.target.closest("[data-operation-plan-delete]");
  if (!deleteButton) return;
  const item = state.operationPlans.find((plan) => plan.id === deleteButton.dataset.operationPlanDelete);
  if (!item || !window.confirm(`确认删除“${item.title}”？`)) return;
  deleteButton.disabled = true;
  try {
    const payload = await fetchJson(`/operation-plans/${encodeURIComponent(item.id)}`, { method: "DELETE" });
    state.operationPlans = payload.plans || [];
    if (document.querySelector("#operationPlanId").value === item.id) resetOperationPlanForm();
    renderOperationPlans();
  } catch (error) {
    showError(error);
    deleteButton.disabled = false;
  }
});

document.querySelector("#operationPlanReset")?.addEventListener("click", resetOperationPlanForm);
document.querySelector("#operationPlanChecklistAdd")?.addEventListener("click", () => {
  const items = operationPlanChecklistItemsFromForm();
  items.push({ id: operationPlanChecklistId(), text: "", completed: false });
  renderOperationPlanChecklistEditor(items);
  saveOperationPlanDraft();
  document.querySelector("[data-operation-plan-checklist-item]:last-child [data-operation-plan-checklist-text]")?.focus();
});
document.querySelector("#operationPlanChecklist")?.addEventListener("click", (event) => {
  const removeButton = event.target.closest("[data-operation-plan-checklist-remove]");
  if (!removeButton) return;
  removeButton.closest("[data-operation-plan-checklist-item]")?.remove();
  if (!document.querySelector("[data-operation-plan-checklist-item]")) {
    renderOperationPlanChecklistEditor();
  }
  saveOperationPlanDraft();
});
document.querySelector("#operationPlanChecklist")?.addEventListener("change", (event) => {
  if (!event.target.matches("[data-operation-plan-checklist-completed]")) return;
  event.target.closest("[data-operation-plan-checklist-item]")
    ?.classList.toggle("is-completed", event.target.checked);
});
document.querySelector("#operationPlanDate")?.addEventListener("input", (event) => {
  event.currentTarget.dataset.defaulted = "false";
});
document.querySelector("#operationPlanHorizon")?.addEventListener("change", (event) => {
  if (!document.querySelector("#operationPlanId").value) {
    const dateInput = document.querySelector("#operationPlanDate");
    if (event.currentTarget.value === "tomorrow") {
      if (!dateInput.value) setDefaultOperationPlanDate();
    } else if (dateInput.dataset.defaulted === "true") {
      dateInput.value = "";
      dateInput.dataset.defaulted = "false";
    }
  }
  saveOperationPlanDraft();
});
document.querySelector("#operationPlanForm")?.addEventListener("input", (event) => {
  if (event.target.id !== "operationPlanHorizon") saveOperationPlanDraft();
});
document.querySelector("#operationPlanForm")?.addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = document.querySelector("#operationPlanSave");
  if (button.disabled) return;
  const draft = readOperationPlanForm();
  const { id } = draft;
  const request = operationPlanRequestPayload(draft, {
    title: draft.title.trim(),
    symbol: draft.symbol.trim(),
    content: draft.content.trim(),
    checklist: draft.checklist
      .map((item) => ({ ...item, text: item.text.trim() }))
      .filter((item) => item.text),
  });
  const controls = [...event.currentTarget.elements];
  controls.forEach((control) => { control.disabled = true; });
  button.textContent = "保存中";
  showOperationPlanSaveStatus("");
  try {
    const payload = await fetchJson(id ? `/operation-plans/${encodeURIComponent(id)}` : "/operation-plans", {
      method: id ? "PUT" : "POST",
      body: JSON.stringify(request),
    });
    state.operationPlans = payload.plans || [];
    resetOperationPlanForm();
    showOperationPlanSaveStatus(id ? "计划已更新" : "计划已保存");
    renderOperationPlans();
  } catch (error) {
    showOperationPlanSaveStatus(error.message || "保存失败", true);
  } finally {
    controls.forEach((control) => { control.disabled = false; });
    button.textContent = document.querySelector("#operationPlanId").value ? "更新计划" : "保存计划";
  }
});

const initialDateInput = document.querySelector("#signalDateInput");
if (initialDateInput) initialDateInput.value = "";
state.signalDate = "";
restoreOperationPlanDraft();

renderPageShell();
renderLongStrategies();
renderLongStockPool();
restoreLatestRefreshStatus().catch(showError);
loadCalendar().catch(showError);
loadActivePageData();

setInterval(() => { if (state.activePage === "byd" && state.bydPayload && !state.bydPayload.expired) { expireTransitionPlan(); if (state.bydPayload.expired) renderTransitionPage(); } }, 60000);

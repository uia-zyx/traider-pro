import { createRouter, createWebHistory } from "vue-router"

const router = createRouter({
  history: createWebHistory(),
  routes: [
    {
      path: "/",
      name: "home",
      component: () => import("@/views/HomeView.vue"),
      meta: { title: "Обзор" },
    },
    {
      path: "/trade",
      name: "trade",
      component: () => import("@/views/TradeView.vue"),
      meta: { title: "Торговля", subtitle: "Терминал и авто" },
    },
    {
      path: "/lab",
      name: "lab",
      alias: "/pipeline",
      component: () => import("@/views/LabView.vue"),
      meta: {
        title: "Лаборатория",
        subtitle: "Отбор акций, обучение и отложенные тесты",
      },
    },
    {
      path: "/universe",
      name: "universe",
      component: () => import("@/views/UniverseView.vue"),
      meta: { title: "Акции", subtitle: "Списки для терминала и авто" },
    },
    {
      path: "/settings",
      name: "settings",
      component: () => import("@/views/SettingsView.vue"),
      meta: { title: "Настройки", subtitle: "Токен БКС и данные" },
    },
    { path: "/platform", redirect: "/universe" },
    { path: "/stocks", redirect: "/universe" },
    { path: "/live", redirect: "/trade" },
    { path: "/auto-live", redirect: "/trade" },
    { path: "/alpha", redirect: "/lab" },
    { path: "/backtest", redirect: "/lab" },
    { path: "/train", redirect: "/lab" },
    {
      path: "/sim",
      name: "simulations",
      component: () => import("@/views/SimView.vue"),
      meta: { title: "Симуляции", subtitle: "Сохранённые прогоны, капитал и сделки" },
    },
    {
      path: "/rl",
      name: "rl",
      component: () => import("@/views/RlView.vue"),
      meta: { title: "Обучение RL", subtitle: "Сравнение агентов и отложенный тест" },
    },
    {
      path: "/training/algorithms",
      name: "training-algorithms",
      component: () => import("@/views/TrainingAlgorithmsView.vue"),
      meta: { title: "Алгоритмы обучения" },
    },
    {
      path: "/compare",
      name: "compare",
      component: () => import("@/views/CompareView.vue"),
      meta: { title: "Сравнение стратегий", subtitle: "Базовые и обучаемые модели на одинаковых датах" },
    },
    {
      path: "/models",
      name: "models",
      component: () => import("@/views/ModelsView.vue"),
      meta: { title: "Модели", subtitle: "Сохранённые модели и метрики" },
    },
    {
      path: "/markets",
      name: "markets",
      component: () => import("@/views/MarketsView.vue"),
      meta: { title: "Рынки", subtitle: "Цены и поставщики рыночных данных" },
    },
    {
      path: "/data",
      name: "data",
      component: () => import("@/views/DataView.vue"),
      meta: { title: "Свечи MOEX", subtitle: "История тикеров и локальный кэш" },
    },
    { path: "/admin", redirect: "/settings" },
    { path: "/:pathMatch(.*)*", redirect: "/" },
  ],
})

export default router

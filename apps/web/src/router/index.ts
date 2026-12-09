import { createRouter, createWebHistory } from "vue-router"

const router = createRouter({
  history: createWebHistory(),
  routes: [
    {
      path: "/",
      name: "home",
      component: () => import("@/views/HomeView.vue"),
      meta: { title: "Стол", subtitle: "Обзор и обучение" },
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
      component: () => import("@/views/LabView.vue"),
      meta: {
        title: "Лаборатория",
        subtitle: "Скрининг MOEX → обучение → торговля",
      },
    },
    { path: "/pipeline", redirect: "/lab" },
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
    { path: "/sim", redirect: "/lab" },
    { path: "/rl", redirect: "/lab" },
    { path: "/models", redirect: "/lab" },
    { path: "/data", redirect: "/settings" },
    { path: "/admin", redirect: "/settings" },
    { path: "/:pathMatch(.*)*", redirect: "/" },
  ],
})

export default router

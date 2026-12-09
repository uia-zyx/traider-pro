import type { Job, JobType } from "@/lib/api"

export const jobTypeLabel: Record<JobType, string> = {
  train_alpha: "Обучение Alpha",
  train_alpha_rank: "Обучение LightGBM",
  nested_wf_rank: "Walk-forward",
  policy_benchmark: "Сравнение стратегий",
  backtest_alpha: "Симуляция Alpha",
  build_features: "Подготовка признаков",
  screen_universe: "Отбор акций",
  screen_speculate: "Скрининг",
  train_rl: "Обучение RL",
  train_rl_sweep: "Обучение RL",
  backtest_rl: "Симуляция RL",
  train_note_torch: "Обучение NoteTorch",
  train_sdk: "Обучение SDK",
}

export const jobStatusLabel: Record<Job["status"], string> = {
  queued: "в очереди",
  running: "выполняется",
  completed: "завершено",
  failed: "ошибка",
  stopped: "остановлено",
}

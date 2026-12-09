import { describe, expect, it } from "vitest"
import { fmtDate, periodHint } from "./format"

describe("periodHint", () => {
  it("formats date range and days", () => {
    const t0 = Date.UTC(2026, 5, 25) / 1000
    const t1 = Date.UTC(2026, 6, 24) / 1000
    const hint = periodHint({ times: [t0, t1], nDays: 29, annRet: 2.03 })
    expect(hint).toContain("25.06.26")
    expect(hint).toContain("24.07.26")
    expect(hint).toContain("29 дн")
    expect(hint).toContain("год")
  })

  it("falls back to holdout months", () => {
    expect(periodHint({ holdoutMonths: 6 })).toBe("holdout 6м")
  })

  it("fmtDate pads day/month", () => {
    expect(fmtDate(Date.UTC(2026, 0, 5) / 1000)).toBe("05.01.26")
  })
})

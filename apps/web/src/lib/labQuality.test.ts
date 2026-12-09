import { describe, expect, it } from "vitest"
import { formatIc, formatSharpe, readinessTone } from "./labQuality"

describe("labQuality helpers", () => {
  it("formats metrics", () => {
    expect(formatIc(0.0527)).toBe("0.053")
    expect(formatSharpe(0.945)).toBe("0.94")
    expect(formatSharpe(1.62)).toBe("1.62")
    expect(formatIc(null)).toBe("—")
  })

  it("tones readiness", () => {
    expect(readinessTone(80)).toBe("buy")
    expect(readinessTone(60)).toBe("muted")
    expect(readinessTone(20)).toBe("sell")
  })
})

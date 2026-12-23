import { useEffect, useRef, useState } from 'react'

/** Animates a number from its previous value to `value` (ease-out), or shows a dash while unknown. */
export function CountUp({ value, ms = 900 }: { value: number | null | undefined; ms?: number }) {
  const [shown, setShown] = useState(0)
  const from = useRef(0)

  useEffect(() => {
    if (value == null) return
    const start = performance.now()
    const begin = from.current
    let raf = 0
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / ms)
      const eased = 1 - Math.pow(1 - t, 3)
      const v = Math.round(begin + (value - begin) * eased)
      from.current = v
      setShown(v)
      if (t < 1) raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [value, ms])

  return <>{value == null ? '—' : shown.toLocaleString()}</>
}

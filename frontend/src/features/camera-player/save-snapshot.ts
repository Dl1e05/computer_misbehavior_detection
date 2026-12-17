function pad(value: number) {
  return String(value).padStart(2, '0')
}

function fileStamp(date: Date) {
  const day = `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}`
  const time = `${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}`
  return `${day}-${time}`
}

export function saveSnapshot(video: HTMLVideoElement, code: string) {
  const { videoWidth: width, videoHeight: height } = video
  if (!width || !height) return

  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  canvas.getContext('2d')?.drawImage(video, 0, 0, width, height)

  canvas.toBlob((blob) => {
    if (!blob) return
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `${code}-${fileStamp(new Date())}.png`
    link.click()
    setTimeout(() => URL.revokeObjectURL(url))
  }, 'image/png')
}
